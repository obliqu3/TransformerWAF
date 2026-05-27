"""
waf_engine/streaming.py
------------------------
WebSocket streaming API for real-time WAF decision feed.

Clients connect to ws://localhost:8000/ws/feed and receive a
JSON event for every request the WAF inspects — zero polling latency.

Also provides a Server-Sent Events (SSE) endpoint for browser clients
that can't use WebSockets.

Architecture
------------
                    ┌─────────────────┐
    /inspect ───►   │  EventBus       │ ───► ws://…/ws/feed  (WS clients)
                    │  (asyncio Queue │ ───► GET /events     (SSE clients)
                    │   per client)   │ ───► GET /events/summary (aggregated)
                    └─────────────────┘

Usage (Python client)
---------------------
    import asyncio, websockets, json

    async def watch():
        async with websockets.connect("ws://localhost:8000/ws/feed") as ws:
            async for msg in ws:
                event = json.loads(msg)
                print(event["decision"], event["label"], event["confidence"])

    asyncio.run(watch())

Usage (browser)
---------------
    const es = new EventSource("http://localhost:8000/events");
    es.onmessage = e => console.log(JSON.parse(e.data));
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Deque, Dict, Optional, Set

from fastapi import WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

import structlog

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Event schema
# ---------------------------------------------------------------------------

@dataclass
class WafEvent:
    """A single WAF decision event broadcast to connected clients."""
    event_id:      str
    ts:            float
    decision:      str           # ALLOWED | BLOCKED | SHADOW_BLOCK | RATE_LIMITED
    label:         str           # BENIGN | SQLI | XSS | LFI | CMDI | ANOMALY
    confidence:    float
    is_malicious:  bool
    source:        str           # fast_filter | ai_engine | rate_limiter | threat_intel
    client_ip:     str
    method:        str
    path:          str
    inference_ms:  float
    payload_hash:  str
    reason:        Optional[str] = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)

    @classmethod
    def from_inspect_response(
        cls,
        response,          # InspectResponse pydantic model
        client_ip: str,
        method: str,
        path: str,
    ) -> "WafEvent":
        return cls(
            event_id=str(uuid.uuid4())[:8],
            ts=time.time(),
            decision=response.decision,
            label=response.label,
            confidence=response.confidence,
            is_malicious=response.is_malicious,
            source=response.source,
            client_ip=client_ip,
            method=method,
            path=path,
            inference_ms=response.inference_ms,
            payload_hash=response.payload_hash,
            reason=response.reason,
        )


# ---------------------------------------------------------------------------
# Rolling stats window
# ---------------------------------------------------------------------------

@dataclass
class RollingStats:
    """Aggregated statistics over the last N events."""
    window_size:   int
    total:         int = 0
    blocked:       int = 0
    by_label:      Dict[str, int] = field(default_factory=dict)
    avg_confidence: float = 0.0
    avg_latency_ms: float = 0.0
    _confidences:  Deque[float] = field(default_factory=lambda: deque(maxlen=200))
    _latencies:    Deque[float] = field(default_factory=lambda: deque(maxlen=200))

    def update(self, event: WafEvent) -> None:
        self.total += 1
        if event.decision != "ALLOWED":
            self.blocked += 1
        self.by_label[event.label] = self.by_label.get(event.label, 0) + 1
        self._confidences.append(event.confidence)
        self._latencies.append(event.inference_ms)
        if self._confidences:
            self.avg_confidence = sum(self._confidences) / len(self._confidences)
        if self._latencies:
            self.avg_latency_ms = sum(self._latencies) / len(self._latencies)

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "blocked": self.blocked,
            "block_rate": round(self.blocked / max(self.total, 1), 4),
            "by_label": dict(self.by_label),
            "avg_confidence": round(self.avg_confidence, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
        }


# ---------------------------------------------------------------------------
# Event bus
# ---------------------------------------------------------------------------

class EventBus:
    """
    Pub/sub event bus for broadcasting WAF decisions to streaming clients.

    Each connected WebSocket / SSE client gets its own asyncio Queue.
    Events are published by the WAF inspection pipeline and consumed
    by the streaming endpoint handlers.
    """

    MAX_QUEUE_SIZE  = 500   # per-client backpressure limit
    RECENT_HISTORY  = 100   # events to replay on new connection

    def __init__(self):
        self._ws_clients:  Dict[str, asyncio.Queue] = {}
        self._sse_clients: Dict[str, asyncio.Queue] = {}
        self._history:     Deque[WafEvent] = deque(maxlen=self.RECENT_HISTORY)
        self._stats        = RollingStats(window_size=200)
        self._lock         = asyncio.Lock()

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    async def publish(self, event: WafEvent) -> None:
        """Publish an event to all connected clients and update stats."""
        self._history.append(event)
        self._stats.update(event)

        # Fan-out to all queues (non-blocking — drop if full)
        dead_ws  = set()
        dead_sse = set()

        for client_id, q in list(self._ws_clients.items()):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                dead_ws.add(client_id)

        for client_id, q in list(self._sse_clients.items()):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                dead_sse.add(client_id)

        # Prune overflowed clients
        for cid in dead_ws:
            self._ws_clients.pop(cid, None)
        for cid in dead_sse:
            self._sse_clients.pop(cid, None)

    def publish_sync(self, event: WafEvent) -> None:
        """
        Synchronous publish — creates a new event loop task.
        Use this from sync code (e.g. the non-async _inspect function).
        """
        self._history.append(event)
        self._stats.update(event)

        for q in list(self._ws_clients.values()):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass

        for q in list(self._sse_clients.values()):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass

    # ------------------------------------------------------------------
    # Client registration
    # ------------------------------------------------------------------

    def register_ws(self, client_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self.MAX_QUEUE_SIZE)
        self._ws_clients[client_id] = q
        log.info("streaming.ws_connected", client_id=client_id,
                 total=len(self._ws_clients))
        return q

    def unregister_ws(self, client_id: str) -> None:
        self._ws_clients.pop(client_id, None)
        log.info("streaming.ws_disconnected", client_id=client_id,
                 total=len(self._ws_clients))

    def register_sse(self, client_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self.MAX_QUEUE_SIZE)
        self._sse_clients[client_id] = q
        log.info("streaming.sse_connected", client_id=client_id,
                 total=len(self._sse_clients))
        return q

    def unregister_sse(self, client_id: str) -> None:
        self._sse_clients.pop(client_id, None)
        log.info("streaming.sse_disconnected", client_id=client_id)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def stats(self) -> dict:
        return {
            **self._stats.to_dict(),
            "ws_clients":  len(self._ws_clients),
            "sse_clients": len(self._sse_clients),
            "history_size": len(self._history),
        }

    @property
    def recent_events(self) -> list:
        return [asdict(e) for e in self._history]

    @property
    def connected_clients(self) -> int:
        return len(self._ws_clients) + len(self._sse_clients)


# ---------------------------------------------------------------------------
# Singleton instance (imported by main.py)
# ---------------------------------------------------------------------------

event_bus = EventBus()


# ---------------------------------------------------------------------------
# WebSocket handler
# ---------------------------------------------------------------------------

async def ws_feed_handler(websocket: WebSocket) -> None:
    """
    Handle a WebSocket connection for the real-time event feed.

    On connect:
      - Sends the last 20 historical events immediately
      - Then streams new events as they arrive

    Message format: JSON WafEvent object
    """
    await websocket.accept()
    client_id = str(uuid.uuid4())[:8]
    q = event_bus.register_ws(client_id)

    # Replay recent history
    for event in list(event_bus._history)[-20:]:
        try:
            await websocket.send_text(event.to_json())
        except Exception:
            break

    # Send initial stats snapshot
    try:
        await websocket.send_text(json.dumps({
            "type": "stats_snapshot",
            "data": event_bus.stats,
        }))
    except Exception:
        pass

    try:
        while True:
            try:
                event = await asyncio.wait_for(q.get(), timeout=30.0)
                await websocket.send_text(event.to_json())
            except asyncio.TimeoutError:
                # Send a heartbeat ping every 30s to keep connection alive
                try:
                    await websocket.send_text(json.dumps({
                        "type": "heartbeat",
                        "ts": time.time(),
                        "stats": event_bus.stats,
                    }))
                except Exception:
                    break
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.warning("streaming.ws_error", client_id=client_id, error=str(e))
    finally:
        event_bus.unregister_ws(client_id)


# ---------------------------------------------------------------------------
# SSE handler
# ---------------------------------------------------------------------------

async def sse_feed_handler() -> StreamingResponse:
    """
    Server-Sent Events endpoint for browser clients.

    Returns a streaming HTTP response where each event is formatted
    as an SSE message: `data: <json>\n\n`
    """
    client_id = str(uuid.uuid4())[:8]
    q = event_bus.register_sse(client_id)

    async def generate():
        # Yield recent history first
        for event in list(event_bus._history)[-10:]:
            yield f"data: {event.to_json()}\n\n"

        # Stream live events
        try:
            while True:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=25.0)
                    yield f"data: {event.to_json()}\n\n"
                except asyncio.TimeoutError:
                    # SSE keep-alive comment
                    yield f": heartbeat {time.time()}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            event_bus.unregister_sse(client_id)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":               "no-cache",
            "X-Accel-Buffering":           "no",
            "Access-Control-Allow-Origin": "*",
        },
    )

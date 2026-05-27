"""
waf_engine/client.py
---------------------
Python client SDK for the TransformerWAF engine API.

Provides both synchronous and async clients, with retry logic,
connection pooling, and a convenient CLI-friendly interface.

Usage
-----
    from waf_engine.client import WafClient

    client = WafClient("http://localhost:8000")

    # Single payload
    result = client.inspect("' OR 1=1--", client_ip="1.2.3.4")
    print(result.decision, result.label, result.confidence)

    # Batch
    results = client.inspect_batch([
        {"payload": "GET /index.html", "method": "GET", "path": "/"},
        {"payload": "' UNION SELECT * FROM users--", "method": "POST", "path": "/login"},
    ])

    # Context manager (auto-closes session)
    with WafClient("http://localhost:8000") as client:
        result = client.inspect("<script>alert(1)</script>")
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx


# ---------------------------------------------------------------------------
# Response models (dataclasses — no Pydantic dependency for SDK consumers)
# ---------------------------------------------------------------------------

@dataclass
class InspectResult:
    """Result returned by the WAF engine for a single payload."""
    decision: str                       # ALLOWED | BLOCKED | SHADOW_BLOCK
    label: str                          # BENIGN | SQLI | XSS | LFI | CMDI | ANOMALY
    confidence: float
    is_malicious: bool
    scores: Dict[str, float]
    source: str                         # fast_filter | ai_engine
    inference_ms: float
    payload_hash: str
    reason: Optional[str] = None

    @property
    def blocked(self) -> bool:
        return self.decision in ("BLOCKED", "SHADOW_BLOCK")

    @property
    def threat_level(self) -> str:
        if self.confidence >= 0.95:
            return "CRITICAL"
        elif self.confidence >= 0.85:
            return "HIGH"
        elif self.confidence >= 0.70:
            return "MEDIUM"
        else:
            return "LOW"

    def __str__(self) -> str:
        icon = "🚫" if self.blocked else "✅"
        return (
            f"{icon} [{self.decision}] label={self.label} "
            f"confidence={self.confidence:.1%} ({self.inference_ms:.0f}ms)"
        )


@dataclass
class EngineStatus:
    """Runtime status of the WAF engine."""
    status: str
    mode: str
    model_path: str
    base_model: str
    block_threshold: float
    uptime_seconds: float
    model_loaded: bool
    fast_filter_enabled: bool

    @property
    def uptime_human(self) -> str:
        s = int(self.uptime_seconds)
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{sec:02d}"


# ---------------------------------------------------------------------------
# Synchronous client
# ---------------------------------------------------------------------------

class WafClient:
    """
    Synchronous HTTP client for the TransformerWAF engine.

    Parameters
    ----------
    base_url : str
        Engine base URL, e.g. "http://localhost:8000"
    timeout : float
        Request timeout in seconds (default 5.0)
    max_retries : int
        Number of retries on transient errors (default 2)
    retry_delay : float
        Seconds to wait between retries (default 0.2)
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 5.0,
        max_retries: int = 2,
        retry_delay: float = 0.2,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._client: Optional[httpx.Client] = None

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "WafClient":
        self._client = httpx.Client(timeout=self.timeout)
        return self

    def __exit__(self, *_) -> None:
        if self._client:
            self._client.close()
            self._client = None

    # ------------------------------------------------------------------
    # Core API methods
    # ------------------------------------------------------------------

    def inspect(
        self,
        payload: str,
        client_ip: str = "",
        method: str = "GET",
        path: str = "/",
    ) -> InspectResult:
        """
        Classify a single HTTP payload.

        Parameters
        ----------
        payload : str
            Raw HTTP payload text (URL + query string + body + relevant headers)
        client_ip : str
            Client IP for blocklist/rate-limit checks
        method : str
            HTTP method (GET, POST, etc.)
        path : str
            Request path

        Returns
        -------
        InspectResult
        """
        data = self._post("/inspect", {
            "payload": payload,
            "client_ip": client_ip,
            "method": method,
            "path": path,
        })
        return self._parse_result(data)

    def inspect_batch(
        self,
        requests: List[Dict[str, str]],
    ) -> List[InspectResult]:
        """
        Classify multiple payloads in a single API call (max 100).

        Each dict in `requests` should have: payload, and optionally
        client_ip, method, path.

        Returns a list of InspectResult in the same order.
        """
        if len(requests) > 100:
            raise ValueError("inspect_batch supports at most 100 requests per call")

        normalized = [
            {
                "payload":   r.get("payload", ""),
                "client_ip": r.get("client_ip", ""),
                "method":    r.get("method", "GET"),
                "path":      r.get("path", "/"),
            }
            for r in requests
        ]
        data = self._post("/inspect/batch", {"requests": normalized})
        return [self._parse_result(item) for item in data]

    def health(self) -> Dict[str, Any]:
        """Return engine health status."""
        return self._get("/health")

    def status(self) -> EngineStatus:
        """Return detailed engine runtime status."""
        data = self._get("/status")
        return EngineStatus(
            status=data.get("status", "unknown"),
            mode=data.get("mode", "unknown"),
            model_path=data.get("model_path", ""),
            base_model=data.get("base_model", ""),
            block_threshold=data.get("block_threshold", 0.85),
            uptime_seconds=data.get("uptime_seconds", 0.0),
            model_loaded=data.get("model_loaded", False),
            fast_filter_enabled=data.get("fast_filter_enabled", True),
        )

    def set_mode(self, mode: str) -> Dict[str, Any]:
        """Switch engine mode: 'shadow' or 'active'."""
        if mode not in ("shadow", "active"):
            raise ValueError(f"mode must be 'shadow' or 'active', got {mode!r}")
        return self._put("/config/mode", {"mode": mode})

    def add_ip_to_blocklist(self, cidr: str) -> Dict[str, Any]:
        """Add an IP address or CIDR range to the runtime blocklist."""
        return self._post("/blocklist/ip", {"cidr": cidr})

    def remove_ip_from_blocklist(self, cidr: str) -> Dict[str, Any]:
        """Remove an IP/CIDR from the runtime blocklist."""
        return self._delete("/blocklist/ip", {"cidr": cidr})

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def is_malicious(self, payload: str, **kwargs) -> bool:
        """Quick boolean check — True if the payload would be blocked."""
        return self.inspect(payload, **kwargs).blocked

    def scan_payloads(self, payloads: List[str]) -> List[InspectResult]:
        """
        Scan a flat list of payload strings (auto-batches in groups of 100).
        """
        results = []
        for i in range(0, len(payloads), 100):
            chunk = [{"payload": p} for p in payloads[i:i+100]]
            results.extend(self.inspect_batch(chunk))
        return results

    def wait_until_ready(self, timeout: float = 30.0, poll_interval: float = 1.0) -> bool:
        """
        Block until the engine is healthy or `timeout` seconds elapse.
        Returns True if the engine became ready, False on timeout.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                h = self.health()
                if h.get("status") == "ok" and h.get("model_loaded"):
                    return True
            except Exception:
                pass
            time.sleep(poll_interval)
        return False

    # ------------------------------------------------------------------
    # Internal HTTP helpers
    # ------------------------------------------------------------------

    def _get_client(self) -> httpx.Client:
        if self._client:
            return self._client
        return httpx.Client(timeout=self.timeout)

    def _request(self, method: str, path: str, body: Optional[dict] = None) -> Any:
        url = self.base_url + path
        last_exc = None
        for attempt in range(self.max_retries + 1):
            try:
                client = self._get_client()
                if method == "GET":
                    resp = client.get(url)
                elif method == "POST":
                    resp = client.post(url, json=body)
                elif method == "PUT":
                    resp = client.put(url, json=body)
                elif method == "DELETE":
                    resp = client.request("DELETE", url, json=body)
                else:
                    raise ValueError(f"Unknown method: {method}")
                resp.raise_for_status()
                return resp.json()
            except (httpx.ConnectError, httpx.TimeoutException) as e:
                last_exc = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * (2 ** attempt))
            except httpx.HTTPStatusError as e:
                raise WafClientError(
                    f"Engine returned {e.response.status_code}: {e.response.text}"
                ) from e
        raise WafClientError(f"Engine unreachable after {self.max_retries+1} attempts: {last_exc}")

    def _get(self, path: str) -> Any:
        return self._request("GET", path)

    def _post(self, path: str, body: dict) -> Any:
        return self._request("POST", path, body)

    def _put(self, path: str, body: dict) -> Any:
        return self._request("PUT", path, body)

    def _delete(self, path: str, body: dict) -> Any:
        return self._request("DELETE", path, body)

    @staticmethod
    def _parse_result(data: dict) -> InspectResult:
        return InspectResult(
            decision=data.get("decision", "UNKNOWN"),
            label=data.get("label", "UNKNOWN"),
            confidence=data.get("confidence", 0.0),
            is_malicious=data.get("is_malicious", False),
            scores=data.get("scores", {}),
            source=data.get("source", "unknown"),
            inference_ms=data.get("inference_ms", 0.0),
            payload_hash=data.get("payload_hash", ""),
            reason=data.get("reason"),
        )


# ---------------------------------------------------------------------------
# Async client
# ---------------------------------------------------------------------------

class AsyncWafClient:
    """
    Async HTTP client for the TransformerWAF engine.
    Use inside async code / FastAPI / aiohttp applications.

    Example
    -------
        async with AsyncWafClient("http://localhost:8000") as client:
            result = await client.inspect("' OR 1=1--")
            print(result)
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 5.0,
        max_retries: int = 2,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "AsyncWafClient":
        self._client = httpx.AsyncClient(timeout=self.timeout)
        return self

    async def __aexit__(self, *_) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client:
            return self._client
        return httpx.AsyncClient(timeout=self.timeout)

    async def _post(self, path: str, body: dict) -> Any:
        url = self.base_url + path
        client = self._get_client()
        for attempt in range(self.max_retries + 1):
            try:
                resp = await client.post(url, json=body)
                resp.raise_for_status()
                return resp.json()
            except (httpx.ConnectError, httpx.TimeoutException) as e:
                if attempt < self.max_retries:
                    await asyncio.sleep(0.2 * (2 ** attempt))
                else:
                    raise WafClientError(f"Engine unreachable: {e}") from e

    async def inspect(
        self,
        payload: str,
        client_ip: str = "",
        method: str = "GET",
        path: str = "/",
    ) -> InspectResult:
        data = await self._post("/inspect", {
            "payload": payload,
            "client_ip": client_ip,
            "method": method,
            "path": path,
        })
        return WafClient._parse_result(data)

    async def inspect_batch(self, requests: List[Dict[str, str]]) -> List[InspectResult]:
        data = await self._post("/inspect/batch", {"requests": requests})
        return [WafClient._parse_result(item) for item in data]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class WafClientError(Exception):
    """Raised when the WAF client cannot communicate with the engine."""
    pass


# ---------------------------------------------------------------------------
# Import guard for async
# ---------------------------------------------------------------------------

try:
    import asyncio
except ImportError:
    pass

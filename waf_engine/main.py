"""
waf_engine/main.py
-------------------
FastAPI application that serves the WAF AI inference engine.

Endpoints
---------
POST /inspect          — Primary endpoint: classify a payload
POST /inspect/batch    — Batch classify multiple payloads
GET  /health           — Health check
GET  /metrics          — Prometheus metrics
GET  /status           — Runtime status (mode, model version, uptime)
PUT  /config/mode      — Switch shadow/active mode at runtime
POST /blocklist/ip     — Add IP to fast-filter blocklist
DELETE /blocklist/ip   — Remove IP from blocklist
"""

from __future__ import annotations

import time
import os
from contextlib import asynccontextmanager
from typing import List, Optional

import yaml
import structlog
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field

from waf_engine.model import WafModel, WafPrediction
from waf_engine.fast_filter import FastFilter, FilterDecision
from waf_engine.logger import ThreatLogger
from waf_engine.rate_limiter import RateLimiter
from waf_engine.threat_intel import ThreatIntelManager

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

structlog.configure(
    processors=[
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ]
)
log = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Global state (populated during lifespan)
# ---------------------------------------------------------------------------

_config: dict = {}
_model: WafModel | None = None
_fast_filter: FastFilter | None = None
_threat_logger: ThreatLogger | None = None
_startup_time: float = 0.0
_rate_limiter: RateLimiter | None = None
_threat_intel: ThreatIntelManager | None = None


def _load_config(path: str = "./config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _config, _model, _fast_filter, _threat_logger, _startup_time, _rate_limiter, _threat_intel

    log.info("waf_engine.starting")
    _startup_time = time.time()

    cfg_path = os.environ.get("WAF_CONFIG", "./config.yaml")
    _config = _load_config(cfg_path)

    # Initialize components
    _model = WafModel.from_config(_config)
    _fast_filter = FastFilter.from_config(_config)
    _rate_limiter = RateLimiter.from_config(_config)
    _threat_intel = ThreatIntelManager.from_config(_config)
    _threat_logger = ThreatLogger(
        log_file=_config.get("logging", {}).get("log_file", "./logs/waf.jsonl"),
        console=_config.get("logging", {}).get("console", True),
        alert_threshold=_config.get("logging", {}).get("alert_threshold", 0.95),
        mode=_config.get("waf", {}).get("mode", "shadow"),
    )

    # Start threat intel
    await _threat_intel.start()

    # Load model weights
    _model.load()
    _model.warmup()

    log.info("waf_engine.ready", mode=_config.get("waf", {}).get("mode"))
    yield

    await _threat_intel.stop()
    log.info("waf_engine.shutdown")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="TransformerWAF Engine",
    description="DistilBERT-powered HTTP payload classification API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class InspectRequest(BaseModel):
    payload: str = Field(..., description="Raw HTTP payload to classify", min_length=1)
    client_ip: str = Field(default="", description="Client IP address for blocklist/rate-limit checks")
    method: str = Field(default="GET", description="HTTP method")
    path: str = Field(default="/", description="Request path")


class InspectResponse(BaseModel):
    decision: str                       # ALLOWED | BLOCKED | SHADOW_BLOCK
    label: str                          # BENIGN | SQLI | XSS | LFI | CMDI | ANOMALY
    confidence: float
    is_malicious: bool
    scores: dict[str, float]
    source: str                         # fast_filter | ai_engine
    inference_ms: float
    payload_hash: str
    reason: Optional[str] = None


class BatchInspectRequest(BaseModel):
    requests: List[InspectRequest]


class ModeUpdate(BaseModel):
    mode: str = Field(..., pattern="^(shadow|active)$")


class IpRequest(BaseModel):
    cidr: str


# ---------------------------------------------------------------------------
# Core inspection logic
# ---------------------------------------------------------------------------

def _inspect(req: InspectRequest) -> InspectResponse:
    """Run the full WAF pipeline on a single request."""
    block_threshold = _config.get("waf", {}).get("block_threshold", 0.85)
    mode = _config.get("waf", {}).get("mode", "shadow")

    # --- Stage 0: Rate limiter ---
    if _rate_limiter and req.client_ip:
        rl = _rate_limiter.check(req.client_ip)
        if rl.limited:
            decision = "SHADOW_BLOCK" if mode == "shadow" else "BLOCKED"
            return InspectResponse(
                decision=decision,
                label="RATE_LIMITED",
                confidence=1.0,
                is_malicious=True,
                scores={},
                source="rate_limiter",
                inference_ms=0.0,
                payload_hash="",
                reason=rl.reason,
            )

    # --- Stage 0b: Threat intel IOC check ---
    if _threat_intel and req.client_ip:
        ioc = _threat_intel.check_ip(req.client_ip)
        if ioc.is_malicious:
            decision = "SHADOW_BLOCK" if mode == "shadow" else "BLOCKED"
            return InspectResponse(
                decision=decision,
                label="THREAT_INTEL",
                confidence=ioc.max_confidence,
                is_malicious=True,
                scores={},
                source="threat_intel",
                inference_ms=ioc.lookup_ms,
                payload_hash="",
                reason=f"IP in threat feed: {', '.join(ioc.feeds)}",
            )

    # --- Stage 1: Fast-path filter ---
    fast_decision: FilterDecision = _fast_filter.check(req.payload, req.client_ip)

    if fast_decision.blocked:
        _threat_logger.log_fast_filter_block(
            client_ip=req.client_ip,
            method=req.method,
            path=req.path,
            payload_preview=req.payload[:120],
            matched_rule=fast_decision.matched_rule or "",
            reason=fast_decision.reason or "",
        )
        decision = "SHADOW_BLOCK" if mode == "shadow" else "BLOCKED"
        return InspectResponse(
            decision=decision,
            label="BLOCKED_RULE",
            confidence=1.0,
            is_malicious=True,
            scores={},
            source="fast_filter",
            inference_ms=0.0,
            payload_hash="",
            reason=fast_decision.reason,
        )

    # --- Stage 2: AI engine ---
    prediction: WafPrediction = _model.predict(req.payload)

    blocked = prediction.is_malicious and prediction.confidence >= block_threshold

    _threat_logger.log_ai_decision(
        client_ip=req.client_ip,
        method=req.method,
        path=req.path,
        prediction=prediction,
        blocked=blocked,
    )

    if blocked:
        decision = "SHADOW_BLOCK" if mode == "shadow" else "BLOCKED"
    else:
        decision = "ALLOWED"

    return InspectResponse(
        decision=decision,
        label=prediction.label,
        confidence=prediction.confidence,
        is_malicious=prediction.is_malicious,
        scores=prediction.scores,
        source="ai_engine",
        inference_ms=prediction.inference_ms,
        payload_hash=prediction.payload_hash,
        reason=None,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/inspect", response_model=InspectResponse, tags=["WAF"])
async def inspect_payload(req: InspectRequest) -> InspectResponse:
    """
    Classify a single HTTP payload through the full WAF pipeline.

    Returns a decision (ALLOWED / BLOCKED / SHADOW_BLOCK) and the
    model's label + confidence score.
    """
    try:
        return _inspect(req)
    except Exception as e:
        log.error("inspect.error", error=str(e))
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")


@app.post("/inspect/batch", tags=["WAF"])
async def inspect_batch(batch: BatchInspectRequest) -> List[InspectResponse]:
    """Classify multiple payloads in a single API call."""
    if len(batch.requests) > 100:
        raise HTTPException(status_code=400, detail="Max 100 requests per batch")
    try:
        return [_inspect(r) for r in batch.requests]
    except Exception as e:
        log.error("inspect_batch.error", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", tags=["Ops"])
async def health() -> dict:
    """Simple health check for load balancers."""
    return {
        "status": "ok",
        "model_loaded": _model.is_loaded if _model else False,
        "mode": _config.get("waf", {}).get("mode", "unknown"),
    }


@app.get("/status", tags=["Ops"])
async def status() -> dict:
    """Detailed runtime status."""
    return {
        "status": "running",
        "mode": _config.get("waf", {}).get("mode"),
        "model_path": _config.get("engine", {}).get("model_path"),
        "base_model": _config.get("engine", {}).get("base_model"),
        "block_threshold": _config.get("waf", {}).get("block_threshold"),
        "uptime_seconds": round(time.time() - _startup_time, 1),
        "model_loaded": _model.is_loaded if _model else False,
        "fast_filter_enabled": _config.get("fast_filter", {}).get("enabled", True),
    }


@app.get("/metrics", tags=["Ops"])
async def metrics() -> PlainTextResponse:
    """Prometheus metrics endpoint."""
    return PlainTextResponse(
        generate_latest().decode("utf-8"),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.put("/config/mode", tags=["Config"])
async def set_mode(update: ModeUpdate) -> dict:
    """
    Switch between 'shadow' (log-only) and 'active' (blocking) mode at runtime.
    No restart required.
    """
    _config.setdefault("waf", {})["mode"] = update.mode
    _threat_logger.mode = update.mode
    log.info("waf.mode_changed", mode=update.mode)
    return {"mode": update.mode, "status": "updated"}


@app.post("/blocklist/ip", tags=["Config"])
async def add_ip_to_blocklist(req: IpRequest) -> dict:
    """Dynamically add an IP address or CIDR range to the fast-filter blocklist."""
    _fast_filter.add_ip(req.cidr)
    log.info("blocklist.ip_added", cidr=req.cidr)
    return {"cidr": req.cidr, "status": "added"}


@app.delete("/blocklist/ip", tags=["Config"])
async def remove_ip_from_blocklist(req: IpRequest) -> dict:
    """Remove an IP/CIDR from the runtime blocklist."""
    removed = _fast_filter.remove_ip(req.cidr)
    return {"cidr": req.cidr, "status": "removed" if removed else "not_found"}


@app.get("/", tags=["Ops"])
async def root() -> dict:
    return {"service": "TransformerWAF Engine", "docs": "/docs"}


@app.get("/stats/rate-limiter", tags=["Stats"])
async def rate_limiter_stats() -> dict:
    """Return rate limiter statistics and top violators."""
    if not _rate_limiter:
        return {"enabled": False}
    return {
        "enabled": True,
        "stats": _rate_limiter.stats(),
        "top_violators": _rate_limiter.top_violators(n=10),
    }


@app.delete("/rate-limiter/reset/{ip}", tags=["Config"])
async def reset_rate_limit(ip: str) -> dict:
    """Reset rate limit state for a specific IP (e.g. after false positive)."""
    if _rate_limiter:
        _rate_limiter.reset(ip)
    return {"ip": ip, "status": "reset"}


@app.post("/rate-limiter/whitelist", tags=["Config"])
async def add_to_whitelist(req: IpRequest) -> dict:
    """Add an IP to the rate-limiter whitelist (never rate-limited)."""
    if _rate_limiter:
        _rate_limiter.whitelist_add(req.cidr)
    return {"cidr": req.cidr, "status": "whitelisted"}


@app.get("/stats/threat-intel", tags=["Stats"])
async def threat_intel_stats() -> dict:
    """Return threat intelligence feed statistics."""
    if not _threat_intel:
        return {"enabled": False}
    return {
        "enabled": True,
        "total_iocs": _threat_intel.total_iocs,
        "feed_stats": _threat_intel.feed_stats,
    }


@app.post("/threat-intel/check", tags=["Stats"])
async def check_ip_ioc(req: IpRequest) -> dict:
    """Check whether a specific IP appears in any threat intelligence feed."""
    if not _threat_intel:
        return {"enabled": False, "is_malicious": False}
    result = _threat_intel.check_ip(req.cidr)
    return {
        "ip": result.ip,
        "is_malicious": result.is_malicious,
        "feeds": result.feeds,
        "categories": result.categories,
        "max_confidence": result.max_confidence,
        "lookup_ms": result.lookup_ms,
    }

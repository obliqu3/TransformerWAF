"""
waf_engine/logger.py
---------------------
Structured JSON-lines threat logging + Prometheus metrics.

Every WAF decision is written to a .jsonl log file and exposed via
Prometheus counters/histograms so you can build Grafana dashboards.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import structlog
from prometheus_client import Counter, Histogram, Gauge

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

WAF_REQUESTS_TOTAL = Counter(
    "waf_requests_total",
    "Total HTTP requests inspected",
    ["decision", "label"],
)

WAF_INFERENCE_DURATION_MS = Histogram(
    "waf_inference_duration_ms",
    "DistilBERT inference time in milliseconds",
    buckets=[1, 5, 10, 25, 50, 100, 250, 500, 1000],
)

WAF_FAST_FILTER_BLOCKS = Counter(
    "waf_fast_filter_blocks_total",
    "Requests blocked by the fast-path filter",
    ["rule"],
)

WAF_AI_BLOCKS = Counter(
    "waf_ai_blocks_total",
    "Requests blocked by the AI engine",
    ["label"],
)

WAF_CONFIDENCE_GAUGE = Gauge(
    "waf_last_confidence",
    "Confidence score of the most recent AI decision",
)

WAF_ACTIVE_CONNECTIONS = Gauge(
    "waf_active_connections",
    "Currently active proxy connections",
)

# ---------------------------------------------------------------------------
# Threat logger
# ---------------------------------------------------------------------------

class ThreatLogger:
    """
    Writes structured JSONL log entries for every WAF decision.

    Log entry schema
    ----------------
    {
      "ts": "2024-01-01T00:00:00Z",
      "epoch": 1704067200.0,
      "client_ip": "1.2.3.4",
      "method": "POST",
      "path": "/login",
      "decision": "BLOCKED",           // ALLOWED | BLOCKED | SHADOW_BLOCK
      "source": "ai_engine",           // fast_filter | ai_engine
      "label": "SQLI",
      "confidence": 0.97,
      "inference_ms": 12.4,
      "matched_rule": null,
      "payload_hash": "sha256hex",
      "payload_preview": "SELECT * FROM..."
    }
    """

    def __init__(
        self,
        log_file: str = "./logs/waf.jsonl",
        console: bool = True,
        alert_threshold: float = 0.95,
        mode: str = "shadow",
    ):
        self.log_file = Path(log_file)
        self.console = console
        self.alert_threshold = alert_threshold
        self.mode = mode

        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._structlog = structlog.get_logger(__name__)

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def log_fast_filter_block(
        self,
        client_ip: str,
        method: str,
        path: str,
        payload_preview: str,
        matched_rule: str,
        reason: str,
    ) -> None:
        entry = self._build_entry(
            client_ip=client_ip,
            method=method,
            path=path,
            decision="SHADOW_BLOCK" if self.mode == "shadow" else "BLOCKED",
            source="fast_filter",
            label="BLOCKED_RULE",
            confidence=1.0,
            inference_ms=0.0,
            matched_rule=matched_rule,
            payload_hash="",
            payload_preview=payload_preview,
            reason=reason,
        )
        self._write(entry)
        WAF_FAST_FILTER_BLOCKS.labels(rule=matched_rule.split(":")[0]).inc()
        WAF_REQUESTS_TOTAL.labels(decision=entry["decision"], label="BLOCKED_RULE").inc()

    def log_ai_decision(
        self,
        client_ip: str,
        method: str,
        path: str,
        prediction,          # WafPrediction
        blocked: bool,
    ) -> None:
        decision = (
            ("SHADOW_BLOCK" if self.mode == "shadow" else "BLOCKED")
            if blocked
            else "ALLOWED"
        )
        entry = self._build_entry(
            client_ip=client_ip,
            method=method,
            path=path,
            decision=decision,
            source="ai_engine",
            label=prediction.label,
            confidence=prediction.confidence,
            inference_ms=prediction.inference_ms,
            matched_rule=None,
            payload_hash=prediction.payload_hash,
            payload_preview=prediction.raw_payload_preview,
            reason=None,
        )
        self._write(entry)

        WAF_INFERENCE_DURATION_MS.observe(prediction.inference_ms)
        WAF_CONFIDENCE_GAUGE.set(prediction.confidence)
        WAF_REQUESTS_TOTAL.labels(decision=decision, label=prediction.label).inc()

        if blocked:
            WAF_AI_BLOCKS.labels(label=prediction.label).inc()

        # Alert for very high-confidence detections
        if prediction.confidence >= self.alert_threshold and prediction.is_malicious:
            self._alert(entry)

    def log_allowed(
        self,
        client_ip: str,
        method: str,
        path: str,
        inference_ms: float = 0.0,
    ) -> None:
        """Log a benign pass-through (lightweight)."""
        WAF_REQUESTS_TOTAL.labels(decision="ALLOWED", label="BENIGN").inc()
        if inference_ms:
            WAF_INFERENCE_DURATION_MS.observe(inference_ms)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_entry(self, **kwargs) -> dict:
        now = datetime.now(timezone.utc)
        return {
            "ts": now.isoformat(),
            "epoch": now.timestamp(),
            **kwargs,
        }

    def _write(self, entry: dict) -> None:
        line = json.dumps(entry, default=str)
        try:
            with self.log_file.open("a") as f:
                f.write(line + "\n")
        except OSError as e:
            self._structlog.error("logger.write_failed", error=str(e))

        if self.console:
            level = "warning" if entry.get("decision") in ("BLOCKED", "SHADOW_BLOCK") else "info"
            getattr(self._structlog, level)(
                "waf.decision",
                decision=entry.get("decision"),
                label=entry.get("label"),
                ip=entry.get("client_ip"),
                path=entry.get("path"),
                confidence=entry.get("confidence"),
            )

    def _alert(self, entry: dict) -> None:
        """Placeholder for alert integrations (PagerDuty, Slack webhook, etc.)."""
        self._structlog.critical(
            "waf.HIGH_CONFIDENCE_ATTACK",
            label=entry.get("label"),
            confidence=entry.get("confidence"),
            ip=entry.get("client_ip"),
            path=entry.get("path"),
        )

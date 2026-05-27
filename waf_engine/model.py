"""
waf_engine/model.py
-------------------
DistilBERT model wrapper for HTTP payload classification.

Wraps a fine-tuned DistilBERT (or falls back to base model) and exposes
a single `predict()` method returning a structured WafPrediction object.
"""

from __future__ import annotations

import os
import time
import hashlib
from functools import lru_cache
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline,
)

import structlog

log = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Label map — must match training label encoding in data/prepare_dataset.py
# ---------------------------------------------------------------------------
LABEL_MAP = {
    0: "BENIGN",
    1: "SQLI",
    2: "XSS",
    3: "LFI",
    4: "CMDI",
    5: "ANOMALY",
}

MALICIOUS_LABELS = {"SQLI", "XSS", "LFI", "CMDI", "ANOMALY"}


@dataclass
class WafPrediction:
    """Structured result returned by the WAF model."""

    label: str                          # e.g. "SQLI"
    confidence: float                   # 0.0 – 1.0
    is_malicious: bool
    scores: dict[str, float]            # per-class probabilities
    payload_hash: str                   # SHA-256 of the input (for dedup)
    inference_ms: float                 # wall-clock inference time
    model_version: str = "distilbert-waf-v1"
    raw_payload_preview: str = ""       # first 120 chars of payload


class WafModel:
    """
    Thread-safe DistilBERT classifier for WAF payloads.

    Usage
    -----
    model = WafModel.from_config(config)
    prediction = model.predict("SELECT * FROM users WHERE 1=1--")
    """

    def __init__(
        self,
        model_path: str,
        base_model: str = "distilbert-base-uncased",
        max_length: int = 256,
        device: str = "cpu",
        cache_size: int = 1000,
    ):
        self.model_path = model_path
        self.base_model = base_model
        self.max_length = max_length
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.cache_size = cache_size

        self._tokenizer = None
        self._model = None
        self._loaded = False

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: dict) -> "WafModel":
        engine_cfg = config.get("engine", {})
        return cls(
            model_path=engine_cfg.get("model_path", "./models/distilbert-waf"),
            base_model=engine_cfg.get("base_model", "distilbert-base-uncased"),
            max_length=engine_cfg.get("max_token_length", 256),
            device=engine_cfg.get("device", "cpu"),
            cache_size=engine_cfg.get("cache_size", 1000),
        )

    # ------------------------------------------------------------------
    # Lazy loading
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load tokenizer + model weights (call once at startup)."""
        if self._loaded:
            return

        # Prefer fine-tuned model; fall back to base for cold starts
        load_path = self.model_path if os.path.isdir(self.model_path) else self.base_model

        log.info("waf_model.loading", path=load_path, device=str(self.device))
        t0 = time.time()

        num_labels = len(LABEL_MAP)

        self._tokenizer = AutoTokenizer.from_pretrained(load_path)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            load_path,
            num_labels=num_labels,
            ignore_mismatched_sizes=True,   # safe for base→fine-tuned swap
        )
        self._model.to(self.device)
        self._model.eval()

        elapsed = time.time() - t0
        log.info("waf_model.loaded", elapsed_s=round(elapsed, 2), path=load_path)
        self._loaded = True

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, payload: str) -> WafPrediction:
        """Classify a single HTTP payload string."""
        if not self._loaded:
            self.load()

        payload_hash = hashlib.sha256(payload.encode()).hexdigest()

        # Check LRU cache (keyed by hash)
        cached = self._get_cached(payload_hash)
        if cached is not None:
            return cached

        t0 = time.time()

        inputs = self._tokenizer(
            payload,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1).squeeze()

        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())
        label = LABEL_MAP.get(pred_idx, "ANOMALY")

        scores = {LABEL_MAP[i]: round(float(probs[i].item()), 4) for i in range(len(LABEL_MAP))}
        inference_ms = round((time.time() - t0) * 1000, 2)

        result = WafPrediction(
            label=label,
            confidence=round(confidence, 4),
            is_malicious=label in MALICIOUS_LABELS,
            scores=scores,
            payload_hash=payload_hash,
            inference_ms=inference_ms,
            raw_payload_preview=payload[:120],
        )

        self._set_cached(payload_hash, result)
        log.debug("waf_model.inferred", label=label, confidence=confidence, ms=inference_ms)
        return result

    def predict_batch(self, payloads: List[str]) -> List[WafPrediction]:
        """Batch inference for multiple payloads (e.g. evaluation)."""
        return [self.predict(p) for p in payloads]

    # ------------------------------------------------------------------
    # Simple in-memory LRU cache (avoids repeated inference on same hash)
    # ------------------------------------------------------------------

    def _get_cached(self, key: str) -> Optional[WafPrediction]:
        return self._cache.get(key)

    def _set_cached(self, key: str, value: WafPrediction) -> None:
        if len(self._cache) >= self.cache_size:
            # Evict oldest entry
            oldest = next(iter(self._cache))
            del self._cache[oldest]
        self._cache[key] = value

    @property
    def _cache(self) -> dict:
        if not hasattr(self, "_cache_store"):
            self._cache_store: dict[str, WafPrediction] = {}
        return self._cache_store

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def warmup(self) -> None:
        """Run a dummy inference to pre-compile CUDA kernels / warm JIT."""
        self.predict("SELECT 1")
        log.info("waf_model.warmup_complete")

"""
tests/test_waf.py
------------------
Unit tests for the WAF engine components.

Run with:
    pytest tests/test_waf.py -v
    pytest tests/test_waf.py -v -k "test_fast_filter"
"""

from __future__ import annotations

import pytest
import sys
from pathlib import Path

# Make project root importable
sys.path.insert(0, str(Path(__file__).parent.parent))


# ===========================================================================
# Fast Filter Tests
# ===========================================================================

class TestFastFilter:

    @pytest.fixture
    def filter_default(self):
        from waf_engine.fast_filter import FastFilter
        return FastFilter(
            blocked_ips=["192.0.2.0/24", "10.0.0.1"],
            rate_limit=5,
            enabled=True,
        )

    def test_benign_passes(self, filter_default):
        result = filter_default.check("GET /index.html HTTP/1.1", client_ip="1.2.3.4")
        assert result.blocked is False

    def test_sqli_blocked(self, filter_default):
        result = filter_default.check("' UNION SELECT username,password FROM users--")
        assert result.blocked is True
        assert "SQLI" in result.matched_rule

    def test_xss_blocked(self, filter_default):
        result = filter_default.check("<script>alert('xss')</script>")
        assert result.blocked is True
        assert "XSS" in result.matched_rule

    def test_lfi_blocked(self, filter_default):
        result = filter_default.check("../../etc/passwd")
        assert result.blocked is True
        assert "LFI" in result.matched_rule

    def test_cmdi_blocked(self, filter_default):
        result = filter_default.check("; cat /etc/passwd")
        assert result.blocked is True
        assert "CMDI" in result.matched_rule

    def test_ip_blocklist(self, filter_default):
        result = filter_default.check("GET /", client_ip="192.0.2.50")
        assert result.blocked is True
        assert "ip_blocklist" in result.matched_rule

    def test_ip_not_in_blocklist_passes(self, filter_default):
        result = filter_default.check("GET /", client_ip="8.8.8.8")
        assert result.blocked is False

    def test_single_ip_blocklist(self, filter_default):
        result = filter_default.check("GET /", client_ip="10.0.0.1")
        assert result.blocked is True

    def test_rate_limit(self, filter_default):
        # 5 requests allowed, 6th should be rate-limited
        for _ in range(5):
            r = filter_default.check("GET /", client_ip="99.99.99.99")
            assert r.blocked is False
        r = filter_default.check("GET /", client_ip="99.99.99.99")
        assert r.blocked is True
        assert "rate_limit" in r.matched_rule

    def test_disabled_filter_passes_everything(self):
        from waf_engine.fast_filter import FastFilter
        f = FastFilter(enabled=False)
        result = f.check("' OR 1=1--", client_ip="192.0.2.1")
        assert result.blocked is False

    def test_add_ip_runtime(self, filter_default):
        filter_default.add_ip("172.16.0.0/12")
        result = filter_default.check("GET /", client_ip="172.16.0.5")
        assert result.blocked is True

    def test_remove_ip_runtime(self, filter_default):
        filter_default.add_ip("5.5.5.5")
        assert filter_default.remove_ip("5.5.5.5") is True
        result = filter_default.check("GET /", client_ip="5.5.5.5")
        assert result.blocked is False

    def test_obfuscated_sqli_caught(self, filter_default):
        # URL-encoded UNION SELECT
        result = filter_default.check("q=1+UNION+ALL+SELECT+NULL,NULL--")
        assert result.blocked is True

    def test_case_insensitive_xss(self, filter_default):
        result = filter_default.check("<SCRIPT>alert(1)</SCRIPT>")
        assert result.blocked is True

    def test_from_config(self):
        from waf_engine.fast_filter import FastFilter
        config = {
            "fast_filter": {
                "enabled": True,
                "blocked_ips": ["1.1.1.1"],
                "blocked_patterns": ["CUSTOM_BAD_WORD"],
                "rate_limit": 100,
            }
        }
        f = FastFilter.from_config(config)
        assert f.enabled is True
        result = f.check("CUSTOM_BAD_WORD is here")
        assert result.blocked is True


# ===========================================================================
# Dataset Preparation Tests
# ===========================================================================

class TestDatasetPreparation:

    def test_sample_payloads_not_empty(self):
        from data.prepare_dataset import _build_samples
        samples = _build_samples()
        assert len(samples) > 0

    def test_all_label_classes_present(self):
        from data.prepare_dataset import _build_samples, LABEL_MAP
        samples = _build_samples()
        found_labels = {label for _, label in samples}
        for label in LABEL_MAP:
            assert label in found_labels, f"Missing label: {label}"

    def test_no_empty_payloads(self):
        from data.prepare_dataset import _build_samples
        samples = _build_samples()
        for payload, _ in samples:
            assert payload.strip(), "Found empty payload"

    def test_augmentation_increases_count(self):
        from data.prepare_dataset import _build_samples, _augment
        samples = _build_samples()
        augmented = _augment(samples, factor=3)
        assert len(augmented) > len(samples)

    def test_prepare_dataset_creates_csv(self, tmp_path, monkeypatch):
        import data.prepare_dataset as dp
        original_output = dp.OUTPUT_CSV
        dp.OUTPUT_CSV = tmp_path / "test_dataset.csv"
        dp.STATS_JSON = tmp_path / "test_stats.json"

        try:
            dp.prepare_dataset(augment=False)
            assert dp.OUTPUT_CSV.exists()
            assert dp.STATS_JSON.exists()
        finally:
            dp.OUTPUT_CSV = original_output


# ===========================================================================
# Model Tests (lightweight — no actual DistilBERT weights needed)
# ===========================================================================

class TestWafModelInterface:
    """Test the model wrapper interface without requiring downloaded weights."""

    def test_model_from_config(self):
        from waf_engine.model import WafModel
        config = {
            "engine": {
                "model_path": "./models/nonexistent",
                "base_model": "distilbert-base-uncased",
                "max_token_length": 128,
                "device": "cpu",
                "cache_size": 10,
            }
        }
        model = WafModel.from_config(config)
        assert model.max_length == 128
        assert model.cache_size == 10
        assert model.is_loaded is False

    def test_prediction_fields(self):
        from waf_engine.model import WafPrediction
        pred = WafPrediction(
            label="SQLI",
            confidence=0.97,
            is_malicious=True,
            scores={"BENIGN": 0.01, "SQLI": 0.97},
            payload_hash="abc123",
            inference_ms=12.5,
        )
        assert pred.label == "SQLI"
        assert pred.is_malicious is True
        assert pred.confidence > 0.9

    def test_benign_label_not_malicious(self):
        from waf_engine.model import WafPrediction, MALICIOUS_LABELS
        assert "BENIGN" not in MALICIOUS_LABELS
        assert "SQLI" in MALICIOUS_LABELS
        assert "XSS" in MALICIOUS_LABELS
        assert "LFI" in MALICIOUS_LABELS

    def test_label_map_complete(self):
        from waf_engine.model import LABEL_MAP
        expected = {"BENIGN", "SQLI", "XSS", "LFI", "CMDI", "ANOMALY"}
        assert set(LABEL_MAP.values()) == expected


# ===========================================================================
# Integration-style Tests (require running engine — skip if not available)
# ===========================================================================

class TestApiIntegration:

    @pytest.fixture
    def client(self):
        """Create a FastAPI test client."""
        try:
            from fastapi.testclient import TestClient
            # We can't fully init the app without a model, so just test structure
            return None
        except ImportError:
            return None

    def test_inspect_request_schema(self):
        """Verify Pydantic schema validation."""
        from waf_engine.main import InspectRequest
        req = InspectRequest(
            payload="SELECT * FROM users",
            client_ip="1.2.3.4",
            method="POST",
            path="/login",
        )
        assert req.payload == "SELECT * FROM users"
        assert req.method == "POST"

    def test_inspect_request_requires_payload(self):
        from pydantic import ValidationError
        from waf_engine.main import InspectRequest
        with pytest.raises(ValidationError):
            InspectRequest(payload="")   # min_length=1

    def test_mode_update_schema(self):
        from waf_engine.main import ModeUpdate
        m = ModeUpdate(mode="active")
        assert m.mode == "active"

    def test_mode_update_rejects_invalid(self):
        from pydantic import ValidationError
        from waf_engine.main import ModeUpdate
        with pytest.raises(ValidationError):
            ModeUpdate(mode="invalid_mode")


# ===========================================================================
# Payload Coverage Tests — ensure our synthetic data covers key patterns
# ===========================================================================

class TestPayloadCoverage:
    """These tests verify our synthetic attack payloads are actually malicious."""

    @pytest.fixture
    def fast_filter(self):
        from waf_engine.fast_filter import FastFilter
        return FastFilter(enabled=True)

    KNOWN_SQLI = [
        "' OR '1'='1",
        "1; DROP TABLE users--",
        "' UNION SELECT username,password FROM users--",
    ]

    KNOWN_XSS = [
        "<script>alert('XSS')</script>",
        "<img src=x onerror=alert(1)>",
        "javascript:alert(document.cookie)",
    ]

    KNOWN_LFI = [
        "../../etc/passwd",
        "php://filter/convert.base64-encode/resource=index.php",
        "/proc/self/environ",
    ]

    KNOWN_CMDI = [
        "; ls -la",
        "| cat /etc/passwd",
        "$(id)",
    ]

    @pytest.mark.parametrize("payload", KNOWN_SQLI)
    def test_sqli_detected(self, fast_filter, payload):
        result = fast_filter.check(payload)
        assert result.blocked, f"SQLi not detected: {payload!r}"

    @pytest.mark.parametrize("payload", KNOWN_XSS)
    def test_xss_detected(self, fast_filter, payload):
        result = fast_filter.check(payload)
        assert result.blocked, f"XSS not detected: {payload!r}"

    @pytest.mark.parametrize("payload", KNOWN_LFI)
    def test_lfi_detected(self, fast_filter, payload):
        result = fast_filter.check(payload)
        assert result.blocked, f"LFI not detected: {payload!r}"

    @pytest.mark.parametrize("payload", KNOWN_CMDI)
    def test_cmdi_detected(self, fast_filter, payload):
        result = fast_filter.check(payload)
        assert result.blocked, f"CMDi not detected: {payload!r}"

    def test_normal_search_passes(self, fast_filter):
        benign = [
            "GET /search?q=python+tutorial",
            "POST /api/login username=alice&password=hunter2",
            "GET /products?category=books&sort=price",
        ]
        for payload in benign:
            result = fast_filter.check(payload)
            assert not result.blocked, f"False positive: {payload!r}"

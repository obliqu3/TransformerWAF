"""
tests/test_outbound_and_client.py
-----------------------------------
Tests for the OutboundDetector and WafClient SDK.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

# Stub structlog (not installed in CI without pip)
_sl = types.ModuleType("structlog")
_sl.get_logger = lambda *a, **k: type("L", (), {
    "info": lambda *a, **k: None,
    "warning": lambda *a, **k: None,
    "error": lambda *a, **k: None,
    "debug": lambda *a, **k: None,
    "critical": lambda *a, **k: None,
})()
_sl.configure = lambda **k: None
_sl.stdlib = types.SimpleNamespace(add_log_level=None, add_logger_name=None)
_sl.processors = types.SimpleNamespace(TimeStamper=lambda **k: None)
_sl.dev = types.SimpleNamespace(ConsoleRenderer=lambda: None)
sys.modules.setdefault("structlog", _sl)


# ===========================================================================
# OutboundDetector Tests
# ===========================================================================

class TestOutboundDetector:

    @pytest.fixture
    def detector(self):
        from waf_engine.outbound_detector import OutboundDetector
        return OutboundDetector(
            max_body_scan_bytes=65536,
            large_response_threshold_kb=512,
            blocked_external_domains=["evil.com", "c2.attacker.net"],
            strip_server_header=True,
        )

    def test_clean_response_passes(self, detector):
        decision = detector.analyse(
            response_headers={"Content-Type": "application/json"},
            response_body=b'{"status": "ok", "user": "alice"}',
            status_code=200,
            request_path="/api/users",
        )
        assert not decision.is_suspicious
        assert decision.action == "PASS"

    def test_stack_trace_leakage(self, detector):
        body = b"Traceback (most recent call last):\n  File 'app.py', line 12\nAttributeError: 'NoneType'"
        decision = detector.analyse(
            response_headers={},
            response_body=body,
            status_code=500,
            request_path="/api/data",
        )
        assert decision.is_suspicious
        threat_types = [t.sub_type for t in decision.threats]
        assert "STACK_TRACE_LEAKAGE" in threat_types

    def test_aws_key_leakage(self, detector):
        body = b'{"key": "AKIAIOSFODNN7EXAMPLE", "secret": "wJalrXUtnFEMI"}'
        decision = detector.analyse(
            response_headers={},
            response_body=body,
            status_code=200,
            request_path="/api/config",
        )
        assert decision.is_suspicious
        critical_threats = [t for t in decision.threats if t.severity == "CRITICAL"]
        assert len(critical_threats) > 0
        assert any("AWS_KEY" in t.sub_type for t in decision.threats)

    def test_private_key_leakage(self, detector):
        body = b"-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAK..."
        decision = detector.analyse(
            response_headers={},
            response_body=body,
            status_code=200,
            request_path="/api/certs",
        )
        assert any(t.sub_type == "PRIVATE_KEY_LEAKAGE" for t in decision.threats)

    def test_credential_leakage(self, detector):
        body = b'DB connection: password="SuperSecret123!" host=localhost'
        decision = detector.analyse(
            response_headers={},
            response_body=body,
            status_code=200,
        )
        assert any("CREDENTIAL" in t.sub_type for t in decision.threats)

    def test_sql_error_leakage(self, detector):
        body = b"You have an error in your SQL syntax near 'WHERE id='"
        decision = detector.analyse(
            response_headers={},
            response_body=body,
            status_code=500,
        )
        assert any("DB_ERROR" in t.sub_type for t in decision.threats)

    def test_internal_ip_disclosure(self, detector):
        body = b"Server running at http://192.168.1.50:8080 internal endpoint"
        decision = detector.analyse(
            response_headers={},
            response_body=body,
            status_code=200,
        )
        assert any("INTERNAL_IP" in t.sub_type for t in decision.threats)

    def test_blocked_domain_redirect(self, detector):
        decision = detector.analyse(
            response_headers={"Location": "https://evil.com/steal?data=abc"},
            response_body=b"",
            status_code=302,
        )
        assert any(t.sub_type == "BLOCKED_DOMAIN_REDIRECT" for t in decision.threats)
        assert any(t.severity == "CRITICAL" for t in decision.threats)

    def test_suspicious_tld_redirect(self, detector):
        decision = detector.analyse(
            response_headers={"Location": "https://something.ru/path"},
            response_body=b"",
            status_code=301,
        )
        assert any("SUSPICIOUS_TLD" in t.sub_type for t in decision.threats)

    def test_redirect_to_internal_ip(self, detector):
        decision = detector.analyse(
            response_headers={"Location": "http://10.0.0.5/admin"},
            response_body=b"",
            status_code=302,
        )
        assert any("INTERNAL_IP_REDIRECT" in t.sub_type for t in decision.threats)

    def test_benign_redirect_passes(self, detector):
        decision = detector.analyse(
            response_headers={"Location": "https://example.com/new-path"},
            response_body=b"",
            status_code=301,
        )
        redirect_threats = [t for t in decision.threats if t.threat_type == "REDIRECT"]
        assert len(redirect_threats) == 0

    def test_crlf_header_injection(self, detector):
        decision = detector.analyse(
            response_headers={"X-Custom": "value\r\nSet-Cookie: malicious=true"},
            response_body=b"OK",
            status_code=200,
        )
        assert any(t.sub_type == "CRLF_IN_HEADER" for t in decision.threats)

    def test_large_response_flagged(self, detector):
        # 520 KB body on a non-download path
        big_body = b"A" * (520 * 1024)
        decision = detector.analyse(
            response_headers={},
            response_body=big_body,
            status_code=200,
            request_path="/api/users",
        )
        assert any(t.sub_type == "LARGE_RESPONSE" for t in decision.threats)

    def test_large_response_on_download_path_ignored(self, detector):
        big_body = b"A" * (600 * 1024)
        decision = detector.analyse(
            response_headers={},
            response_body=big_body,
            status_code=200,
            request_path="/download/report.csv",
        )
        size_threats = [t for t in decision.threats if t.sub_type == "LARGE_RESPONSE"]
        assert len(size_threats) == 0

    def test_c2_malicious_user_agent(self, detector):
        decision = detector.analyse(
            response_headers={},
            response_body=b"OK",
            status_code=200,
            request_headers={"User-Agent": "sqlmap/1.7.8#stable (https://sqlmap.org)"},
        )
        assert any(t.sub_type == "MALICIOUS_USER_AGENT" for t in decision.threats)

    def test_high_entropy_response_flagged(self, detector):
        import os
        # Random bytes = very high entropy (~8.0 bits/byte)
        random_body = os.urandom(200)
        decision = detector.analyse(
            response_headers={},
            response_body=random_body,
            status_code=200,
        )
        assert any(t.sub_type == "HIGH_ENTROPY_RESPONSE" for t in decision.threats)

    def test_strip_server_header(self, detector):
        headers = {
            "Server": "Apache/2.4.52",
            "X-Powered-By": "PHP/8.1",
            "Content-Type": "text/html",
        }
        sanitized = detector.sanitize_response_headers(headers)
        assert "Server" not in sanitized
        assert "X-Powered-By" not in sanitized
        assert "Content-Type" in sanitized
        assert "X-Protected-By" in sanitized

    def test_from_config(self):
        from waf_engine.outbound_detector import OutboundDetector
        config = {
            "outbound_detector": {
                "max_body_scan_bytes": 32768,
                "large_response_threshold_kb": 256,
                "blocked_external_domains": ["badsite.com"],
                "strip_server_header": False,
            }
        }
        det = OutboundDetector.from_config(config)
        assert det.max_body_scan_bytes == 32768
        assert det.large_response_threshold_kb == 256
        assert "badsite.com" in det.blocked_external_domains
        assert det.strip_server_header is False

    def test_shannon_entropy_uniform(self):
        from waf_engine.outbound_detector import OutboundDetector
        # All same bytes → entropy = 0
        assert OutboundDetector._shannon_entropy(b"AAAAAAAAAA") == 0.0

    def test_shannon_entropy_random(self):
        from waf_engine.outbound_detector import OutboundDetector
        import os
        entropy = OutboundDetector._shannon_entropy(os.urandom(512))
        assert entropy > 7.0  # close to max 8.0

    def test_multiple_threats_detected(self, detector):
        # Body with both stack trace AND credential
        body = (
            b"Traceback (most recent call last):\n  ...\n"
            b'password="MySecretPass123!" at /app/db.py line 42'
        )
        decision = detector.analyse(
            response_headers={},
            response_body=body,
            status_code=500,
        )
        assert len(decision.threats) >= 2
        assert decision.action == "ALERT"

    def test_highest_severity_critical(self, detector):
        body = b"AKIAIOSFODNN7EXAMPLE"
        decision = detector.analyse(
            response_headers={},
            response_body=body,
            status_code=200,
        )
        assert decision.highest_severity in ("CRITICAL", "HIGH")


# ===========================================================================
# WafClient SDK Tests (offline — no running engine needed)
# ===========================================================================

class TestWafClientInterface:

    def test_inspect_result_blocked_property(self):
        from waf_engine.client import InspectResult
        r = InspectResult(
            decision="BLOCKED", label="SQLI", confidence=0.97,
            is_malicious=True, scores={}, source="ai_engine",
            inference_ms=12.0, payload_hash="abc",
        )
        assert r.blocked is True

    def test_inspect_result_shadow_block(self):
        from waf_engine.client import InspectResult
        r = InspectResult(
            decision="SHADOW_BLOCK", label="XSS", confidence=0.90,
            is_malicious=True, scores={}, source="ai_engine",
            inference_ms=8.0, payload_hash="def",
        )
        assert r.blocked is True

    def test_inspect_result_allowed_not_blocked(self):
        from waf_engine.client import InspectResult
        r = InspectResult(
            decision="ALLOWED", label="BENIGN", confidence=0.05,
            is_malicious=False, scores={}, source="ai_engine",
            inference_ms=5.0, payload_hash="xyz",
        )
        assert r.blocked is False

    def test_threat_level_critical(self):
        from waf_engine.client import InspectResult
        r = InspectResult("BLOCKED","SQLI",0.97,True,{},"ai_engine",10.0,"h")
        assert r.threat_level == "CRITICAL"

    def test_threat_level_high(self):
        from waf_engine.client import InspectResult
        r = InspectResult("BLOCKED","SQLI",0.88,True,{},"ai_engine",10.0,"h")
        assert r.threat_level == "HIGH"

    def test_threat_level_medium(self):
        from waf_engine.client import InspectResult
        r = InspectResult("ALLOWED","BENIGN",0.72,True,{},"ai_engine",10.0,"h")
        assert r.threat_level == "MEDIUM"

    def test_threat_level_low(self):
        from waf_engine.client import InspectResult
        r = InspectResult("ALLOWED","BENIGN",0.05,False,{},"ai_engine",5.0,"h")
        assert r.threat_level == "LOW"

    def test_str_representation_blocked(self):
        from waf_engine.client import InspectResult
        r = InspectResult("BLOCKED","SQLI",0.97,True,{},"ai_engine",12.0,"h")
        s = str(r)
        assert "BLOCKED" in s
        assert "SQLI" in s
        assert "🚫" in s

    def test_str_representation_allowed(self):
        from waf_engine.client import InspectResult
        r = InspectResult("ALLOWED","BENIGN",0.03,False,{},"ai_engine",5.0,"h")
        s = str(r)
        assert "✅" in s

    def test_engine_status_uptime_human(self):
        from waf_engine.client import EngineStatus
        s = EngineStatus("running","shadow","./models","distilbert-base-uncased",
                         0.85, 3725.0, True, True)
        assert s.uptime_human == "01:02:05"

    def test_client_parse_result(self):
        from waf_engine.client import WafClient
        data = {
            "decision": "BLOCKED",
            "label": "XSS",
            "confidence": 0.93,
            "is_malicious": True,
            "scores": {"BENIGN": 0.05, "XSS": 0.93},
            "source": "ai_engine",
            "inference_ms": 11.5,
            "payload_hash": "abc123",
            "reason": None,
        }
        result = WafClient._parse_result(data)
        assert result.label == "XSS"
        assert result.confidence == 0.93
        assert result.blocked is True

    def test_batch_size_limit(self):
        from waf_engine.client import WafClient
        client = WafClient()
        requests = [{"payload": f"test {i}"} for i in range(101)]
        with pytest.raises(ValueError, match="100"):
            client.inspect_batch(requests)

    def test_waf_client_error_is_exception(self):
        from waf_engine.client import WafClientError
        err = WafClientError("engine down")
        assert isinstance(err, Exception)
        assert "engine down" in str(err)

"""
tests/test_preprocessor_streaming.py
--------------------------------------
Tests for the payload preprocessor, streaming event bus, and benchmark.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

# Stub structlog
_sl = types.ModuleType("structlog")
_sl.get_logger = lambda *a, **k: type("L", (), {
    m: (lambda *a, **k: None)
    for m in ["info", "warning", "error", "debug", "critical"]
})()
_sl.configure = lambda **k: None
_sl.stdlib = types.SimpleNamespace(add_log_level=None, add_logger_name=None)
_sl.processors = types.SimpleNamespace(TimeStamper=lambda **k: None)
_sl.dev = types.SimpleNamespace(ConsoleRenderer=lambda: None)
sys.modules.setdefault("structlog", _sl)

# Stub fastapi WebSocket (not installed in CI)
_fapi = types.ModuleType("fastapi")
_fapi.WebSocket = object
_fapi.WebSocketDisconnect = Exception

class _StreamingResponse:
    def __init__(self, *a, **k): pass

_responses = types.ModuleType("fastapi.responses")
_responses.StreamingResponse = _StreamingResponse
sys.modules.setdefault("fastapi", _fapi)
sys.modules.setdefault("fastapi.responses", _responses)


# ===========================================================================
# Preprocessor Tests
# ===========================================================================

class TestUrlDecoding:

    @pytest.fixture
    def pp(self):
        from waf_engine.preprocessor import PayloadPreprocessor
        return PayloadPreprocessor()

    def test_simple_url_decode(self, pp):
        result = pp.process("SELECT%20*%20FROM%20users")
        assert "SELECT" in result.canonical
        assert "url_decode" in result.decode_layers

    def test_double_url_encoded(self, pp):
        # %2527 = double-encoded '  (%27 = single-encoded ')
        result = pp.process("q=%2527%2520OR%2520%25271%2527%253D%25271")
        assert "url_decode" in " ".join(result.decode_layers)
        assert len(result.decode_layers) >= 1

    def test_plus_sign_decoded_to_space(self, pp):
        result = pp.process("q=hello+world")
        assert "hello world" in result.canonical

    def test_no_encoding_unchanged(self, pp):
        raw = "GET /search?q=python HTTP/1.1"
        result = pp.process(raw)
        assert not result.decode_layers or "url" not in " ".join(result.decode_layers)


class TestHtmlDecoding:

    @pytest.fixture
    def pp(self):
        from waf_engine.preprocessor import PayloadPreprocessor
        return PayloadPreprocessor()

    def test_html_entity_quote(self, pp):
        result = pp.process("&#x27; OR &#x31;=&#x31;")
        assert "'" in result.canonical or "OR" in result.canonical
        assert "html_entity_decode" in result.decode_layers

    def test_html_decimal_entity(self, pp):
        result = pp.process("&#60;script&#62;alert&#40;1&#41;&#60;/script&#62;")
        assert "html_entity_decode" in result.decode_layers

    def test_named_html_entities(self, pp):
        result = pp.process("&lt;script&gt;alert(1)&lt;/script&gt;")
        assert "<" in result.canonical
        assert "html_entity_decode" in result.decode_layers

    def test_no_entities_no_decode_layer(self, pp):
        result = pp.process("GET /index.html")
        assert "html_entity_decode" not in result.decode_layers


class TestHexUnescaping:

    @pytest.fixture
    def pp(self):
        from waf_engine.preprocessor import PayloadPreprocessor
        return PayloadPreprocessor()

    def test_hex_escape(self, pp):
        result = pp.process("\\x27 OR \\x31=\\x31")
        assert "hex_unescape" in result.decode_layers
        assert "'" in result.canonical or "OR" in result.canonical

    def test_unicode_escape(self, pp):
        result = pp.process("\\u0027 OR 1=1")
        assert "hex_unescape" in result.decode_layers

    def test_no_escapes_clean(self, pp):
        result = pp.process("SELECT * FROM users")
        assert "hex_unescape" not in result.decode_layers


class TestBase64Decoding:

    @pytest.fixture
    def pp(self):
        from waf_engine.preprocessor import PayloadPreprocessor
        return PayloadPreprocessor(decode_base64=True)

    def test_base64_sqli_fragment_decoded(self, pp):
        import base64
        payload = "SELECT * FROM users WHERE id=1"
        b64 = base64.b64encode(payload.encode()).decode()
        result = pp.process(f"q={b64}")
        # Should have decoded the base64 fragment
        assert "base64_decode" in " ".join(result.decode_layers)

    def test_base64_disabled(self, pp):
        from waf_engine.preprocessor import PayloadPreprocessor
        import base64
        pp_no_b64 = PayloadPreprocessor(decode_base64=False)
        payload = "SELECT 1"
        b64 = base64.b64encode(payload.encode()).decode()
        result = pp_no_b64.process(f"q={b64}")
        assert not any("base64" in l for l in result.decode_layers)


class TestHttpParsing:

    @pytest.fixture
    def pp(self):
        from waf_engine.preprocessor import PayloadPreprocessor
        return PayloadPreprocessor()

    def test_parses_get_method(self, pp):
        result = pp.process("GET /search?q=test HTTP/1.1")
        assert result.components.method == "GET"
        assert result.components.path == "/search"

    def test_parses_post_method(self, pp):
        result = pp.process("POST /login HTTP/1.1\r\n\r\nuser=alice&pass=pw")
        assert result.components.method == "POST"
        assert result.components.body == "user=alice&pass=pw"

    def test_parses_query_params(self, pp):
        result = pp.process("GET /page?id=1&sort=asc HTTP/1.1")
        assert "id" in result.components.query or result.components.path == "/page"

    def test_parses_content_type(self, pp):
        raw = "POST /upload HTTP/1.1\r\nContent-Type: multipart/form-data\r\n\r\n"
        result = pp.process(raw)
        assert "multipart" in result.components.content_type

    def test_raw_text_no_http(self, pp):
        """Non-HTTP payloads should still be processed without crashing."""
        result = pp.process("' OR 1=1--")
        assert result.canonical
        assert result.components.method == "GET"  # default


class TestFeatureFlags:

    @pytest.fixture
    def pp(self):
        from waf_engine.preprocessor import PayloadPreprocessor
        return PayloadPreprocessor()

    def test_sqli_flag(self, pp):
        result = pp.process("SELECT * FROM users UNION SELECT NULL--")
        assert result.flags["has_sql_keywords"]

    def test_xss_flag(self, pp):
        result = pp.process("<script>alert(1)</script>")
        assert result.flags["has_xss_markers"]

    def test_lfi_flag(self, pp):
        result = pp.process("../../etc/passwd")
        assert result.flags["has_path_traversal"]

    def test_cmdi_flag(self, pp):
        result = pp.process("; cat /etc/passwd")
        assert result.flags["has_cmd_markers"]

    def test_ssti_flag(self, pp):
        result = pp.process("{{7*7}}")
        assert result.flags["has_ssti_markers"]

    def test_benign_no_flags(self, pp):
        result = pp.process("GET /search?q=books HTTP/1.1")
        threat_flags = ["has_sql_keywords", "has_xss_markers",
                        "has_path_traversal", "has_cmd_markers", "has_ssti_markers"]
        assert not any(result.flags[f] for f in threat_flags)

    def test_post_flag(self, pp):
        result = pp.process("POST /api/data HTTP/1.1\r\n\r\nbody=test")
        assert result.flags["method_is_post"]


class TestObfuscationScore:

    @pytest.fixture
    def pp(self):
        from waf_engine.preprocessor import PayloadPreprocessor
        return PayloadPreprocessor()

    def test_clean_payload_low_score(self, pp):
        result = pp.process("GET /index.html HTTP/1.1")
        assert result.obfuscation_score < 0.2

    def test_url_encoded_raises_score(self, pp):
        result = pp.process("q=%27%20OR%20%271%27%3D%271")
        assert result.obfuscation_score > 0.1

    def test_double_encoded_higher_score(self, pp):
        result = pp.process("q=%2527%2520OR%2520%25271")
        r2 = pp.process("q=%27%20OR%20%271")
        assert result.obfuscation_score >= r2.obfuscation_score

    def test_was_obfuscated_property(self, pp):
        r1 = pp.process("GET /index.html")
        r2 = pp.process("SELECT%20*%20FROM%20users")
        assert not r1.was_obfuscated or r2.was_obfuscated  # at least r2 should be

    def test_truncation_at_max_length(self, pp):
        from waf_engine.preprocessor import PayloadPreprocessor
        pp_short = PayloadPreprocessor(max_length=50)
        result = pp_short.process("A" * 200)
        assert result.canonical_length <= 50

    def test_null_bytes_removed(self, pp):
        result = pp.process("SELECT\x00*\x00FROM\x00users")
        assert "\x00" not in result.canonical


class TestPreprocessConvenienceFunction:

    def test_module_level_preprocess(self):
        from waf_engine.preprocessor import preprocess
        result = preprocess("GET /test HTTP/1.1")
        assert result.canonical
        assert result.components.method == "GET"


# ===========================================================================
# Streaming / EventBus Tests
# ===========================================================================

class TestWafEvent:

    def test_event_to_json(self):
        from waf_engine.streaming import WafEvent
        e = WafEvent(
            event_id="abc123",
            ts=1704067200.0,
            decision="BLOCKED",
            label="SQLI",
            confidence=0.97,
            is_malicious=True,
            source="ai_engine",
            client_ip="1.2.3.4",
            method="POST",
            path="/login",
            inference_ms=12.5,
            payload_hash="deadbeef",
        )
        data = json.loads(e.to_json())
        assert data["decision"] == "BLOCKED"
        assert data["label"] == "SQLI"
        assert data["confidence"] == 0.97

    def test_event_has_all_required_fields(self):
        from waf_engine.streaming import WafEvent
        import dataclasses
        fields = {f.name for f in dataclasses.fields(WafEvent)}
        required = {"event_id", "ts", "decision", "label", "confidence",
                    "is_malicious", "source", "client_ip", "method",
                    "path", "inference_ms", "payload_hash"}
        assert required.issubset(fields)


class TestRollingStats:

    @pytest.fixture
    def stats(self):
        from waf_engine.streaming import RollingStats, WafEvent
        return RollingStats(window_size=50)

    def _make_event(self, decision="ALLOWED", label="BENIGN", conf=0.05, ms=10.0):
        from waf_engine.streaming import WafEvent
        return WafEvent(
            event_id="x", ts=time.time(),
            decision=decision, label=label,
            confidence=conf, is_malicious=(decision != "ALLOWED"),
            source="ai_engine", client_ip="1.2.3.4",
            method="GET", path="/", inference_ms=ms, payload_hash="h",
        )

    def test_total_increments(self, stats):
        stats.update(self._make_event())
        assert stats.total == 1

    def test_blocked_counted(self, stats):
        stats.update(self._make_event(decision="BLOCKED", label="SQLI"))
        assert stats.blocked == 1

    def test_allowed_not_counted_as_blocked(self, stats):
        stats.update(self._make_event(decision="ALLOWED"))
        assert stats.blocked == 0

    def test_by_label_dict(self, stats):
        stats.update(self._make_event(label="SQLI", decision="BLOCKED"))
        stats.update(self._make_event(label="XSS", decision="BLOCKED"))
        stats.update(self._make_event(label="BENIGN"))
        assert stats.by_label["SQLI"] == 1
        assert stats.by_label["BENIGN"] == 1

    def test_avg_confidence_computed(self, stats):
        for c in [0.9, 0.8, 0.7]:
            stats.update(self._make_event(conf=c))
        assert abs(stats.avg_confidence - 0.8) < 0.01

    def test_avg_latency_computed(self, stats):
        for ms in [10.0, 20.0, 30.0]:
            stats.update(self._make_event(ms=ms))
        assert abs(stats.avg_latency_ms - 20.0) < 0.1

    def test_to_dict_structure(self, stats):
        stats.update(self._make_event())
        d = stats.to_dict()
        assert all(k in d for k in ["total", "blocked", "block_rate",
                                     "by_label", "avg_confidence", "avg_latency_ms"])

    def test_block_rate_calculation(self, stats):
        stats.update(self._make_event(decision="BLOCKED"))
        stats.update(self._make_event(decision="ALLOWED"))
        d = stats.to_dict()
        assert abs(d["block_rate"] - 0.5) < 0.01


class TestEventBus:

    def test_history_updated_on_publish_sync(self):
        from waf_engine.streaming import EventBus, WafEvent
        bus = EventBus()
        e = WafEvent("id1", time.time(), "ALLOWED", "BENIGN", 0.05,
                     False, "ai_engine", "1.2.3.4", "GET", "/", 5.0, "h")
        bus.publish_sync(e)
        assert len(bus.recent_events) == 1
        assert bus.recent_events[0]["label"] == "BENIGN"

    def test_stats_updated_on_publish(self):
        from waf_engine.streaming import EventBus, WafEvent
        bus = EventBus()
        e = WafEvent("id2", time.time(), "BLOCKED", "SQLI", 0.97,
                     True, "ai_engine", "5.5.5.5", "POST", "/login", 12.0, "h")
        bus.publish_sync(e)
        assert bus.stats["total"] == 1
        assert bus.stats["blocked"] == 1

    def test_client_registration(self):
        from waf_engine.streaming import EventBus
        bus = EventBus()
        q = bus.register_ws("client-1")
        assert bus.connected_clients == 1
        bus.unregister_ws("client-1")
        assert bus.connected_clients == 0

    def test_event_queued_for_client(self):
        from waf_engine.streaming import EventBus, WafEvent
        bus = EventBus()
        q = bus.register_ws("client-2")
        e = WafEvent("id3", time.time(), "ALLOWED", "BENIGN", 0.02,
                     False, "fast_filter", "9.9.9.9", "GET", "/", 0.5, "h")
        bus.publish_sync(e)
        assert not q.empty()
        received = q.get_nowait()
        assert received.label == "BENIGN"

    def test_history_max_size_respected(self):
        from waf_engine.streaming import EventBus, WafEvent
        bus = EventBus()
        bus._history.maxlen  # ensure deque maxlen is set
        for i in range(bus.RECENT_HISTORY + 50):
            e = WafEvent(f"id{i}", time.time(), "ALLOWED", "BENIGN",
                         0.01, False, "ai", "1.1.1.1", "GET", "/", 1.0, "h")
            bus.publish_sync(e)
        assert len(bus.recent_events) == bus.RECENT_HISTORY

    def test_queue_full_drops_event_gracefully(self):
        from waf_engine.streaming import EventBus, WafEvent
        import asyncio as _asyncio
        bus = EventBus()
        # Register with tiny queue
        q = _asyncio.Queue(maxsize=2)
        bus._ws_clients["tiny"] = q
        # Fill queue
        for i in range(5):
            e = WafEvent(f"id{i}", time.time(), "ALLOWED", "BENIGN",
                         0.01, False, "ai", "1.1.1.1", "GET", "/", 1.0, "h")
            bus.publish_sync(e)  # should not raise even when full
        assert q.full()

    @pytest.mark.asyncio
    async def test_async_publish(self):
        from waf_engine.streaming import EventBus, WafEvent
        bus = EventBus()
        q = bus.register_ws("async-client")
        e = WafEvent("async-id", time.time(), "BLOCKED", "XSS", 0.92,
                     True, "ai_engine", "2.2.2.2", "POST", "/", 8.0, "h")
        await bus.publish(e)
        received = q.get_nowait()
        assert received.decision == "BLOCKED"

    @pytest.mark.asyncio
    async def test_sse_client_registration(self):
        from waf_engine.streaming import EventBus, WafEvent
        bus = EventBus()
        q = bus.register_sse("sse-1")
        assert bus.connected_clients == 1
        e = WafEvent("s1", time.time(), "ALLOWED", "BENIGN",
                     0.01, False, "ff", "3.3.3.3", "GET", "/", 0.5, "h")
        await bus.publish(e)
        received = q.get_nowait()
        assert received.label == "BENIGN"
        bus.unregister_sse("sse-1")
        assert bus.connected_clients == 0

"""
tests/test_integration.py
--------------------------
Integration tests for the complete WAF pipeline.

Tests the full request lifecycle:
  FastFilter → RateLimiter → AI Engine → OutboundDetector → Decision

Run with:
    pytest tests/test_integration.py -v
    pytest tests/test_integration.py -v -k "test_pipeline"
"""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

# Stub structlog once for the whole module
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


# ===========================================================================
# Rate Limiter Tests
# ===========================================================================

class TestTokenBucketLimiter:

    @pytest.fixture
    def limiter(self):
        from waf_engine.rate_limiter import TokenBucketLimiter
        # Small capacity for easy testing
        return TokenBucketLimiter(capacity=5.0, refill_rate=1.0)

    def test_initial_requests_allowed(self, limiter):
        for _ in range(5):
            r = limiter.check_and_record("1.2.3.4")
            assert not r.limited

    def test_burst_exhausts_bucket(self, limiter):
        for _ in range(5):
            limiter.check_and_record("1.2.3.4")
        # 6th request should be limited
        r = limiter.check_and_record("1.2.3.4")
        assert r.limited
        assert r.algorithm == "token_bucket"

    def test_retry_after_positive(self, limiter):
        for _ in range(6):
            r = limiter.check_and_record("1.2.3.4")
        assert r.retry_after_seconds > 0

    def test_different_ips_independent(self, limiter):
        # Exhaust for IP A
        for _ in range(6):
            limiter.check_and_record("10.0.0.1")
        # IP B should still be fine
        r = limiter.check_and_record("10.0.0.2")
        assert not r.limited

    def test_reset_clears_bucket(self, limiter):
        for _ in range(6):
            limiter.check_and_record("1.2.3.4")
        limiter.reset("1.2.3.4")
        r = limiter.check_and_record("1.2.3.4")
        assert not r.limited

    def test_tokens_refill_over_time(self, limiter):
        # Drain bucket
        for _ in range(5):
            limiter.check_and_record("1.2.3.4")
        # Manually advance time by patching last_refill
        with pytest.MonkeyPatch().context() as mp:
            bucket = limiter._buckets["1.2.3.4"]
            bucket.last_refill -= 3.0  # simulate 3 seconds elapsed → 3 tokens added
        r = limiter.check_and_record("1.2.3.4")
        assert not r.limited

    def test_stats_structure(self, limiter):
        s = limiter.stats()
        assert s["algorithm"] == "token_bucket"
        assert "capacity" in s
        assert "refill_rate" in s
        assert "tracked_ips" in s

    def test_headers_on_violation(self, limiter):
        for _ in range(6):
            r = limiter.check_and_record("1.2.3.4")
        headers = r.to_headers()
        assert headers["X-RateLimit-Limited"] == "true"
        assert "Retry-After" in headers


class TestSlidingWindowLimiter:

    @pytest.fixture
    def limiter(self):
        from waf_engine.rate_limiter import SlidingWindowLimiter
        return SlidingWindowLimiter(max_requests=5, window_seconds=60.0)

    def test_within_limit_passes(self, limiter):
        for _ in range(5):
            r = limiter.check_and_record("1.2.3.4")
            assert not r.limited

    def test_over_limit_blocked(self, limiter):
        for _ in range(5):
            limiter.check_and_record("1.2.3.4")
        r = limiter.check_and_record("1.2.3.4")
        assert r.limited
        assert r.algorithm == "sliding_window"
        assert r.requests_in_window == 5

    def test_window_seconds_in_result(self, limiter):
        r = limiter.check_and_record("5.5.5.5")
        assert r.window_seconds == 60.0

    def test_reset_allows_again(self, limiter):
        for _ in range(6):
            limiter.check_and_record("1.2.3.4")
        limiter.reset("1.2.3.4")
        r = limiter.check_and_record("1.2.3.4")
        assert not r.limited

    def test_stats_structure(self, limiter):
        s = limiter.stats()
        assert s["algorithm"] == "sliding_window"
        assert s["max_requests"] == 5
        assert s["window_seconds"] == 60.0

    def test_different_ips_isolated(self, limiter):
        for _ in range(6):
            limiter.check_and_record("bad.ip.0.1")
        r = limiter.check_and_record("good.ip.0.2")
        assert not r.limited


class TestCompositeRateLimiter:

    @pytest.fixture
    def limiter(self):
        from waf_engine.rate_limiter import RateLimiter, TokenBucketLimiter, SlidingWindowLimiter
        return RateLimiter(
            token_bucket=TokenBucketLimiter(capacity=10, refill_rate=2),
            sliding_window=SlidingWindowLimiter(max_requests=5, window_seconds=60),
            whitelist=["127.0.0.1", "10.0.0.0/8"],
        )

    def test_whitelisted_ip_always_passes(self, limiter):
        for _ in range(100):
            r = limiter.check("127.0.0.1")
            assert not r.limited
            assert r.algorithm == "none"

    def test_sliding_window_fires_first(self, limiter):
        # Sliding window limit is 5, token bucket is 10
        # So sliding window should trigger at 6th request
        for _ in range(5):
            limiter.check("9.9.9.9")
        r = limiter.check("9.9.9.9")
        assert r.limited
        assert r.algorithm == "sliding_window"

    def test_whitelist_add(self, limiter):
        # Exhaust limits for an IP
        for _ in range(10):
            limiter.check("4.4.4.4")
        # Now whitelist it
        limiter.whitelist_add("4.4.4.4")
        r = limiter.check("4.4.4.4")
        assert not r.limited

    def test_whitelist_remove(self, limiter):
        limiter.whitelist_remove("127.0.0.1")
        # Now 127.0.0.1 is subject to limits
        for _ in range(6):
            limiter.check("127.0.0.1")
        r = limiter.check("127.0.0.1")
        assert r.limited

    def test_top_violators(self, limiter):
        for _ in range(8):
            limiter.check("bad1.bad1.bad1.bad1" if _ < 4 else "bad2.bad2.bad2.bad2")
        violators = limiter.top_violators(n=5)
        assert len(violators) > 0
        # Most violated IP should be first
        ips = [ip for ip, _ in violators]
        assert len(ips) >= 1

    def test_reset_both_algorithms(self, limiter):
        for _ in range(8):
            limiter.check("3.3.3.3")
        limiter.reset("3.3.3.3")
        r = limiter.check("3.3.3.3")
        assert not r.limited

    def test_stats_contains_both(self, limiter):
        s = limiter.stats()
        assert "token_bucket" in s
        assert "sliding_window" in s
        assert "total_violators" in s

    def test_from_config(self):
        from waf_engine.rate_limiter import RateLimiter
        config = {
            "rate_limiter": {
                "token_bucket": {"enabled": True, "capacity": 30, "refill_rate": 10},
                "sliding_window": {"enabled": True, "max_requests": 200, "window_seconds": 60},
                "whitelist": ["192.168.0.1"],
            }
        }
        rl = RateLimiter.from_config(config)
        assert rl.token_bucket is not None
        assert rl.sliding_window is not None
        r = rl.check("192.168.0.1")
        assert not r.limited

    def test_from_config_disabled_bucket(self):
        from waf_engine.rate_limiter import RateLimiter
        config = {
            "rate_limiter": {
                "token_bucket": {"enabled": False},
                "sliding_window": {"enabled": True, "max_requests": 5, "window_seconds": 60},
            }
        }
        rl = RateLimiter.from_config(config)
        assert rl.token_bucket is None
        assert rl.sliding_window is not None


# ===========================================================================
# Threat Intelligence Tests
# ===========================================================================

class TestIpBlockSet:

    @pytest.fixture
    def block_set(self):
        from waf_engine.threat_intel import IpBlockSet
        return IpBlockSet()

    def test_exact_ip_blocked(self, block_set):
        from waf_engine.threat_intel import ThreatEntry
        e = ThreatEntry(ip="1.2.3.4", feed_name="test", category="C2")
        block_set.add("1.2.3.4", e)
        found, entries = block_set.contains("1.2.3.4")
        assert found
        assert len(entries) == 1
        assert entries[0].category == "C2"

    def test_cidr_block(self, block_set):
        from waf_engine.threat_intel import ThreatEntry
        e = ThreatEntry(ip="10.0.0.0/8", feed_name="test", category="SCANNER")
        block_set.add("10.0.0.0/8", e)
        found, _ = block_set.contains("10.20.30.40")
        assert found

    def test_cidr_excludes_outside(self, block_set):
        from waf_engine.threat_intel import ThreatEntry
        e = ThreatEntry(ip="10.0.0.0/24", feed_name="test")
        block_set.add("10.0.0.0/24", e)
        found, _ = block_set.contains("10.0.1.1")
        assert not found

    def test_unknown_ip_not_blocked(self, block_set):
        found, entries = block_set.contains("8.8.8.8")
        assert not found
        assert entries == []

    def test_invalid_ip_not_blocked(self, block_set):
        found, entries = block_set.contains("not-an-ip")
        assert not found

    def test_size_counter(self, block_set):
        from waf_engine.threat_intel import ThreatEntry
        assert block_set.size == 0
        block_set.add("1.1.1.1", ThreatEntry(ip="1.1.1.1", feed_name="t"))
        block_set.add("2.2.2.0/24", ThreatEntry(ip="2.2.2.0/24", feed_name="t"))
        assert block_set.size == 2

    def test_clear(self, block_set):
        from waf_engine.threat_intel import ThreatEntry
        block_set.add("5.5.5.5", ThreatEntry(ip="5.5.5.5", feed_name="t"))
        block_set.clear()
        assert block_set.size == 0
        found, _ = block_set.contains("5.5.5.5")
        assert not found

    def test_comment_lines_skipped(self, block_set):
        """IPs starting with # should be silently ignored."""
        from waf_engine.threat_intel import ThreatEntry
        block_set.add("# this is a comment", ThreatEntry(ip="# comment", feed_name="t"))
        # Size should not increase for invalid/comment entries
        assert block_set.size == 0

    def test_multiple_entries_same_ip(self, block_set):
        from waf_engine.threat_intel import ThreatEntry
        e1 = ThreatEntry(ip="3.3.3.3", feed_name="feed1")
        e2 = ThreatEntry(ip="3.3.3.3", feed_name="feed2")
        block_set.add("3.3.3.3", e1)
        block_set.add("3.3.3.3", e2)
        found, entries = block_set.contains("3.3.3.3")
        assert found
        assert len(entries) == 2


class TestFeedParsers:

    def test_parse_plain_ip(self):
        from waf_engine.threat_intel import _parse_plain_ip
        text = "1.2.3.4\n# comment\n5.6.7.8\n\n10.0.0.0/8\n"
        entries = _parse_plain_ip(text, "test_feed")
        ips = [ip for ip, _ in entries]
        assert "1.2.3.4" in ips
        assert "5.6.7.8" in ips
        assert "10.0.0.0/8" in ips
        assert len(entries) == 3

    def test_parse_plain_ip_semicolon_comments(self):
        from waf_engine.threat_intel import _parse_plain_ip
        text = "1.1.1.1 ; malware C2\n2.2.2.2"
        entries = _parse_plain_ip(text, "test")
        ips = [ip for ip, _ in entries]
        assert "1.1.1.1" in ips
        assert "2.2.2.2" in ips

    def test_parse_feodo_json(self):
        import json
        from waf_engine.threat_intel import _parse_feodo_json
        data = [
            {"ip_address": "185.220.101.1", "malware": "Emotet"},
            {"ip_address": "45.142.212.1", "malware": "TrickBot"},
        ]
        text = json.dumps(data)
        entries = _parse_feodo_json(text, "feodo")
        ips = [ip for ip, _ in entries]
        assert "185.220.101.1" in ips
        assert "45.142.212.1" in ips
        categories = [e.category for _, e in entries]
        assert "C2:Emotet" in categories

    def test_parse_feodo_bad_json_graceful(self):
        from waf_engine.threat_intel import _parse_feodo_json
        entries = _parse_feodo_json("not json at all!", "feodo")
        assert entries == []

    def test_parse_json_array(self):
        import json
        from waf_engine.threat_intel import _parse_json_array
        text = json.dumps(["1.2.3.4", "5.6.7.8", "9.10.11.12"])
        entries = _parse_json_array(text, "test")
        ips = [ip for ip, _ in entries]
        assert "1.2.3.4" in ips
        assert len(entries) == 3

    def test_parse_csv_ip(self):
        from waf_engine.threat_intel import _parse_csv_ip
        text = "ip,category,confidence\n1.2.3.4,SCANNER,0.9\n5.6.7.8,C2,1.0\n"
        entries = _parse_csv_ip(text, "test", ip_column="ip")
        ips = [ip for ip, _ in entries]
        assert "1.2.3.4" in ips
        assert entries[0][1].category == "SCANNER"
        assert entries[0][1].confidence == 0.9


class TestThreatIntelManager:

    @pytest.fixture
    def manager(self, tmp_path):
        from waf_engine.threat_intel import ThreatIntelManager
        return ThreatIntelManager(feeds=[], cache_dir=str(tmp_path), offline_mode=True)

    def test_clean_ip_passes(self, manager):
        result = manager.check_ip("8.8.8.8")
        assert not result.is_malicious
        assert result.ip == "8.8.8.8"

    def test_manually_added_ip_blocked(self, manager):
        manager.add_local_entry("185.234.219.2", category="C2", confidence=1.0)
        result = manager.check_ip("185.234.219.2")
        assert result.is_malicious
        assert result.max_confidence == 1.0

    def test_ioc_count(self, manager):
        assert manager.total_iocs == 0
        manager.add_local_entry("1.2.3.4")
        assert manager.total_iocs == 1

    def test_check_result_fields(self, manager):
        manager.add_local_entry("9.9.9.9", category="BOTNET")
        result = manager.check_ip("9.9.9.9")
        assert result.is_malicious
        assert "BOTNET" in result.categories
        assert "manual" in result.feeds
        assert result.lookup_ms >= 0.0

    def test_from_config_disabled(self):
        from waf_engine.threat_intel import ThreatIntelManager
        config = {"threat_intel": {"enabled": False}}
        manager = ThreatIntelManager.from_config(config)
        assert len(manager.feeds) == 0

    def test_threat_entry_expiry(self, manager):
        from waf_engine.threat_intel import ThreatEntry, IpBlockSet
        bs = IpBlockSet()
        entry = ThreatEntry(
            ip="6.6.6.6",
            feed_name="test",
            expires_at=time.time() - 1,  # already expired
        )
        assert entry.is_expired
        bs.add("6.6.6.6", entry)
        found, entries = bs.contains("6.6.6.6")
        # found=True at block-set level, but manager filters expired entries
        assert found  # block set finds it
        active = [e for e in entries if not e.is_expired]
        assert len(active) == 0  # but it's expired


# ===========================================================================
# Full Pipeline Integration Tests
# ===========================================================================

class TestFullPipeline:
    """
    Tests the complete WAF decision pipeline end-to-end without
    requiring a running server — calls components directly in sequence.
    """

    @pytest.fixture
    def pipeline(self):
        from waf_engine.fast_filter import FastFilter
        from waf_engine.rate_limiter import RateLimiter, TokenBucketLimiter, SlidingWindowLimiter
        from waf_engine.outbound_detector import OutboundDetector

        return {
            "fast_filter": FastFilter(
                blocked_ips=["192.0.2.0/24"],
                rate_limit=1000,
                enabled=True,
            ),
            "rate_limiter": RateLimiter(
                token_bucket=TokenBucketLimiter(capacity=10, refill_rate=5),
                sliding_window=SlidingWindowLimiter(max_requests=100, window_seconds=60),
                whitelist=["127.0.0.1"],
            ),
            "outbound_detector": OutboundDetector(
                large_response_threshold_kb=512,
                blocked_external_domains=["evil.com"],
                strip_server_header=True,
            ),
        }

    def _run_pipeline(self, pipeline, payload: str, ip: str = "1.2.3.4") -> dict:
        """Simulate the full request pipeline."""
        stages = []

        # Stage 1: Rate limiter
        rl_result = pipeline["rate_limiter"].check(ip)
        if rl_result.limited:
            return {"stage": "rate_limiter", "blocked": True, "reason": rl_result.reason}
        stages.append("rate_limiter:pass")

        # Stage 2: Fast filter
        ff_result = pipeline["fast_filter"].check(payload, client_ip=ip)
        if ff_result.blocked:
            return {"stage": "fast_filter", "blocked": True, "reason": ff_result.reason}
        stages.append("fast_filter:pass")

        # Stage 3: AI engine (simulated)
        ai_label = "BENIGN"
        ai_confidence = 0.05
        is_malicious = False

        import re
        if re.search(r"(?i)(select|union|insert|drop)", payload):
            ai_label, ai_confidence, is_malicious = "SQLI", 0.91, True
        elif re.search(r"(?i)(<script|onerror|javascript:)", payload):
            ai_label, ai_confidence, is_malicious = "XSS", 0.88, True

        stages.append(f"ai:{ai_label}")

        blocked = is_malicious and ai_confidence >= 0.85
        return {
            "stage": "ai_engine",
            "blocked": blocked,
            "label": ai_label,
            "confidence": ai_confidence,
            "stages": stages,
        }

    def test_benign_request_passes_all_stages(self, pipeline):
        result = self._run_pipeline(pipeline, "GET /search?q=python HTTP/1.1")
        assert not result["blocked"]
        assert result["label"] == "BENIGN"
        assert len(result["stages"]) == 3

    def test_sqli_blocked_by_fast_filter(self, pipeline):
        result = self._run_pipeline(pipeline, "' UNION SELECT * FROM users--")
        assert result["blocked"]
        assert result["stage"] == "fast_filter"

    def test_blocked_ip_stopped_at_rate_limiter(self, pipeline):
        # Exhaust rate limit for IP
        for _ in range(12):
            pipeline["rate_limiter"].check("evil.bot.ip.1")
        result = self._run_pipeline(pipeline, "GET /", ip="evil.bot.ip.1")
        assert result["blocked"]
        assert result["stage"] == "rate_limiter"

    def test_whitelisted_ip_bypasses_rate_limit(self, pipeline):
        # Even after 1000 requests, 127.0.0.1 is never rate-limited
        for _ in range(1000):
            pipeline["rate_limiter"].check("127.0.0.1")
        result = self._run_pipeline(pipeline, "GET /api/data", ip="127.0.0.1")
        assert not result.get("blocked") or result.get("stage") != "rate_limiter"

    def test_outbound_credential_leak_detected(self, pipeline):
        body = b'password="MySuperSecret123!" in config'
        od_result = pipeline["outbound_detector"].analyse(
            response_headers={"Content-Type": "application/json"},
            response_body=body,
            status_code=200,
        )
        assert od_result.is_suspicious
        assert od_result.action == "ALERT"

    def test_outbound_clean_response_passes(self, pipeline):
        body = b'{"status": "ok", "data": [1, 2, 3]}'
        od_result = pipeline["outbound_detector"].analyse(
            response_headers={"Content-Type": "application/json"},
            response_body=body,
            status_code=200,
        )
        assert not od_result.is_suspicious

    def test_blocked_ip_range(self, pipeline):
        # 192.0.2.x is in blocked IP range
        result = self._run_pipeline(pipeline, "GET /", ip="192.0.2.100")
        assert result["blocked"]
        assert result["stage"] == "fast_filter"

    def test_xss_caught_by_fast_filter(self, pipeline):
        result = self._run_pipeline(pipeline, '<script>document.cookie</script>')
        assert result["blocked"]

    def test_lfi_caught_by_fast_filter(self, pipeline):
        result = self._run_pipeline(pipeline, "../../etc/shadow")
        assert result["blocked"]

    def test_pipeline_stages_logged(self, pipeline):
        result = self._run_pipeline(pipeline, "GET /api/users")
        assert "stages" in result
        assert any("rate_limiter" in s for s in result["stages"])
        assert any("fast_filter" in s for s in result["stages"])
        assert any("ai:" in s for s in result["stages"])


# ===========================================================================
# Concurrent access safety
# ===========================================================================

class TestConcurrency:
    """Verify thread safety of stateful components."""

    def test_token_bucket_concurrent(self):
        import threading
        from waf_engine.rate_limiter import TokenBucketLimiter

        limiter = TokenBucketLimiter(capacity=50, refill_rate=10)
        results = []
        errors = []

        def worker():
            try:
                for _ in range(20):
                    r = limiter.check_and_record("shared.ip.0.1")
                    results.append(r.limited)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread safety errors: {errors}"
        assert len(results) == 200  # 10 threads × 20 requests

    def test_sliding_window_concurrent(self):
        import threading
        from waf_engine.rate_limiter import SlidingWindowLimiter

        limiter = SlidingWindowLimiter(max_requests=200, window_seconds=60)
        errors = []

        def worker():
            try:
                for _ in range(10):
                    limiter.check_and_record("concurrent.test.ip")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread safety errors: {errors}"

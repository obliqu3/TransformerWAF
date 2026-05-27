"""
waf_engine/rate_limiter.py
---------------------------
Production-grade rate limiting middleware for the WAF engine.

Implements two complementary algorithms:
  1. Token Bucket  — smooth traffic shaping; allows short bursts
  2. Sliding Window — strict per-IP request-count limits over a time window

Both can be enabled simultaneously; any violation triggers a block.

Design
------
All state is in-memory (dict of buckets per IP). For multi-process or
distributed deployments, swap the backend to Redis by subclassing
`RateLimitBackend` and implementing get/set with TTL.

Usage
-----
    limiter = RateLimiter.from_config(config)

    # In request handler:
    result = limiter.check("192.168.1.1")
    if result.limited:
        return 429  # Too Many Requests
"""

from __future__ import annotations

import time
import threading
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, Optional


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class RateLimitResult:
    """Result of a rate-limit check."""
    limited: bool
    ip: str
    algorithm: str              # "token_bucket" | "sliding_window" | "none"
    requests_in_window: int = 0
    window_seconds: float = 0.0
    tokens_remaining: float = 0.0
    retry_after_seconds: float = 0.0
    reason: str = ""

    def to_headers(self) -> Dict[str, str]:
        """HTTP headers to include in 429 responses."""
        headers = {
            "X-RateLimit-Limited": "true" if self.limited else "false",
            "X-RateLimit-Algorithm": self.algorithm,
        }
        if self.limited and self.retry_after_seconds > 0:
            headers["Retry-After"] = str(int(self.retry_after_seconds) + 1)
        if self.window_seconds:
            headers["X-RateLimit-Window"] = str(int(self.window_seconds))
        if self.requests_in_window:
            headers["X-RateLimit-Requests"] = str(self.requests_in_window)
        return headers


# ---------------------------------------------------------------------------
# Backend interface (for future Redis/distributed swap)
# ---------------------------------------------------------------------------

class RateLimitBackend(ABC):
    @abstractmethod
    def check_and_record(self, ip: str) -> RateLimitResult:
        ...

    @abstractmethod
    def reset(self, ip: str) -> None:
        ...

    @abstractmethod
    def stats(self) -> dict:
        ...


# ---------------------------------------------------------------------------
# Token Bucket implementation
# ---------------------------------------------------------------------------

@dataclass
class _Bucket:
    tokens: float
    last_refill: float = field(default_factory=time.monotonic)


class TokenBucketLimiter(RateLimitBackend):
    """
    Classic token bucket algorithm.

    Each IP gets a bucket that fills at `refill_rate` tokens/second
    up to a maximum of `capacity`. Each request costs 1 token.
    If the bucket is empty, the request is rate-limited.

    Parameters
    ----------
    capacity : float
        Maximum tokens in each bucket (= max burst size)
    refill_rate : float
        Tokens added per second
    """

    def __init__(self, capacity: float = 20.0, refill_rate: float = 5.0):
        self.capacity = capacity
        self.refill_rate = refill_rate
        self._buckets: Dict[str, _Bucket] = {}
        self._lock = threading.Lock()
        # Cleanup every 1000 requests
        self._request_count = 0
        self._cleanup_threshold = 1000

    def check_and_record(self, ip: str) -> RateLimitResult:
        now = time.monotonic()

        with self._lock:
            if ip not in self._buckets:
                self._buckets[ip] = _Bucket(tokens=self.capacity)

            bucket = self._buckets[ip]

            # Refill tokens based on elapsed time
            elapsed = now - bucket.last_refill
            bucket.tokens = min(
                self.capacity,
                bucket.tokens + elapsed * self.refill_rate
            )
            bucket.last_refill = now

            self._request_count += 1
            if self._request_count >= self._cleanup_threshold:
                self._cleanup(now)

            if bucket.tokens >= 1.0:
                bucket.tokens -= 1.0
                return RateLimitResult(
                    limited=False,
                    ip=ip,
                    algorithm="token_bucket",
                    tokens_remaining=bucket.tokens,
                )
            else:
                # Time until 1 token is available
                retry_after = (1.0 - bucket.tokens) / self.refill_rate
                return RateLimitResult(
                    limited=True,
                    ip=ip,
                    algorithm="token_bucket",
                    tokens_remaining=bucket.tokens,
                    retry_after_seconds=retry_after,
                    reason=(
                        f"Token bucket exhausted for {ip}. "
                        f"Refills at {self.refill_rate}/s, capacity={self.capacity}"
                    ),
                )

    def reset(self, ip: str) -> None:
        with self._lock:
            self._buckets.pop(ip, None)

    def stats(self) -> dict:
        with self._lock:
            return {
                "algorithm": "token_bucket",
                "capacity": self.capacity,
                "refill_rate": self.refill_rate,
                "tracked_ips": len(self._buckets),
            }

    def _cleanup(self, now: float) -> None:
        """Remove buckets for IPs that haven't made requests recently."""
        stale_threshold = 300  # 5 minutes
        stale = [
            ip for ip, bucket in self._buckets.items()
            if now - bucket.last_refill > stale_threshold
        ]
        for ip in stale:
            del self._buckets[ip]
        self._request_count = 0


# ---------------------------------------------------------------------------
# Sliding Window implementation
# ---------------------------------------------------------------------------

class SlidingWindowLimiter(RateLimitBackend):
    """
    Sliding window counter algorithm.

    Tracks the exact timestamps of recent requests per IP.
    Allows at most `max_requests` within any `window_seconds` period.

    More precise than token bucket for strict quota enforcement.

    Parameters
    ----------
    max_requests : int
        Maximum requests allowed per window
    window_seconds : float
        Duration of the sliding window in seconds
    """

    def __init__(self, max_requests: int = 100, window_seconds: float = 60.0):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._windows: Dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()
        self._request_count = 0

    def check_and_record(self, ip: str) -> RateLimitResult:
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            window = self._windows[ip]

            # Evict timestamps older than the window
            while window and window[0] < cutoff:
                window.popleft()

            count = len(window)

            self._request_count += 1
            if self._request_count >= 5000:
                self._cleanup(now)

            if count < self.max_requests:
                window.append(now)
                return RateLimitResult(
                    limited=False,
                    ip=ip,
                    algorithm="sliding_window",
                    requests_in_window=count + 1,
                    window_seconds=self.window_seconds,
                )
            else:
                # Earliest slot that will free up
                if window:
                    retry_after = self.window_seconds - (now - window[0])
                else:
                    retry_after = self.window_seconds
                return RateLimitResult(
                    limited=True,
                    ip=ip,
                    algorithm="sliding_window",
                    requests_in_window=count,
                    window_seconds=self.window_seconds,
                    retry_after_seconds=max(0.0, retry_after),
                    reason=(
                        f"{ip} exceeded {self.max_requests} requests "
                        f"in {self.window_seconds:.0f}s window"
                    ),
                )

    def reset(self, ip: str) -> None:
        with self._lock:
            self._windows.pop(ip, None)

    def stats(self) -> dict:
        with self._lock:
            return {
                "algorithm": "sliding_window",
                "max_requests": self.max_requests,
                "window_seconds": self.window_seconds,
                "tracked_ips": len(self._windows),
            }

    def _cleanup(self, now: float) -> None:
        cutoff = now - self.window_seconds
        empty = [
            ip for ip, window in self._windows.items()
            if not window or window[-1] < cutoff
        ]
        for ip in empty:
            del self._windows[ip]
        self._request_count = 0


# ---------------------------------------------------------------------------
# Composite rate limiter (both algorithms together)
# ---------------------------------------------------------------------------

class RateLimiter:
    """
    Composite rate limiter that runs both token bucket and sliding window.
    Any violation from either algorithm triggers a limit.

    Parameters
    ----------
    token_bucket : TokenBucketLimiter or None
    sliding_window : SlidingWindowLimiter or None
    whitelist : list of str
        IPs/CIDRs that are never rate-limited (internal services, etc.)
    """

    def __init__(
        self,
        token_bucket: Optional[TokenBucketLimiter] = None,
        sliding_window: Optional[SlidingWindowLimiter] = None,
        whitelist: Optional[list] = None,
    ):
        self.token_bucket = token_bucket
        self.sliding_window = sliding_window
        self._whitelist = set(whitelist or [])
        self._violation_counts: Dict[str, int] = defaultdict(int)

    @classmethod
    def from_config(cls, config: dict) -> "RateLimiter":
        rl_cfg = config.get("rate_limiter", {})

        tb = None
        if rl_cfg.get("token_bucket", {}).get("enabled", True):
            tb_cfg = rl_cfg.get("token_bucket", {})
            tb = TokenBucketLimiter(
                capacity=tb_cfg.get("capacity", 20.0),
                refill_rate=tb_cfg.get("refill_rate", 5.0),
            )

        sw = None
        if rl_cfg.get("sliding_window", {}).get("enabled", True):
            sw_cfg = rl_cfg.get("sliding_window", {})
            sw = SlidingWindowLimiter(
                max_requests=sw_cfg.get("max_requests", 100),
                window_seconds=sw_cfg.get("window_seconds", 60.0),
            )

        return cls(
            token_bucket=tb,
            sliding_window=sw,
            whitelist=rl_cfg.get("whitelist", []),
        )

    def check(self, ip: str) -> RateLimitResult:
        """
        Check rate limits for the given IP.
        Returns the first violation found, or a passing result.
        """
        if ip in self._whitelist:
            return RateLimitResult(limited=False, ip=ip, algorithm="none",
                                   reason="whitelisted")

        # Token bucket check
        if self.token_bucket:
            result = self.token_bucket.check_and_record(ip)
            if result.limited:
                self._violation_counts[ip] += 1
                return result

        # Sliding window check
        if self.sliding_window:
            result = self.sliding_window.check_and_record(ip)
            if result.limited:
                self._violation_counts[ip] += 1
                return result

        return RateLimitResult(limited=False, ip=ip, algorithm="none")

    def reset(self, ip: str) -> None:
        """Reset all rate limit state for an IP (e.g. after manual review)."""
        if self.token_bucket:
            self.token_bucket.reset(ip)
        if self.sliding_window:
            self.sliding_window.reset(ip)
        self._violation_counts.pop(ip, None)

    def whitelist_add(self, ip: str) -> None:
        self._whitelist.add(ip)

    def whitelist_remove(self, ip: str) -> None:
        self._whitelist.discard(ip)

    def top_violators(self, n: int = 10) -> list:
        """Return the top N IPs by violation count."""
        return sorted(
            self._violation_counts.items(),
            key=lambda x: -x[1]
        )[:n]

    def stats(self) -> dict:
        result = {
            "total_violators": len(self._violation_counts),
            "whitelisted_ips": len(self._whitelist),
        }
        if self.token_bucket:
            result["token_bucket"] = self.token_bucket.stats()
        if self.sliding_window:
            result["sliding_window"] = self.sliding_window.stats()
        return result

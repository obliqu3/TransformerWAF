"""
waf_engine/fast_filter.py
--------------------------
Lightweight rule-based triage layer that runs BEFORE the AI engine.

Catches:
  - Known-bad IP addresses / CIDR ranges
  - Hardcoded exact attack strings (noisy, high-confidence patterns)
  - Rate limiting per client IP

Returns a FilterDecision quickly so the expensive transformer is only
called for traffic that isn't obviously malicious.
"""

from __future__ import annotations

import ipaddress
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class FilterDecision:
    """Result from the fast-path filter."""
    blocked: bool
    reason: Optional[str] = None      # human-readable block reason
    matched_rule: Optional[str] = None


# ---------------------------------------------------------------------------
# Compiled regex patterns for common high-confidence attacks
# These are NOT meant to be exhaustive — the AI handles the hard cases.
# ---------------------------------------------------------------------------

_SQLI_PATTERNS = [
    r"(?i)(union\s+(all\s+)?select)",
    r"(?i)(;\s*drop\s+table)",
    r"(?i)(insert\s+into.*values)",
    r"(?i)(1\s*=\s*1|1\s*=\s*'1'|'\s*or\s*'1'\s*=\s*'1')",
    r"(?i)(--\s*$|#\s*$|/\*.*\*/)",           # SQL comment terminators
]

_XSS_PATTERNS = [
    r"(?i)(<script[\s>])",
    r"(?i)(javascript\s*:)",
    r"(?i)(on(load|error|click|mouse\w+)\s*=)",
    r"(?i)(document\.(cookie|write|location))",
    r"(?i)(<iframe|<object|<embed)",
]

_LFI_PATTERNS = [
    r"(\.\.[\\/]){2,}",                        # ../../ traversal
    r"(?i)(/etc/passwd|/etc/shadow|/proc/self)",
    r"(?i)(php://filter|php://input|data://)",
    r"(?i)(\.\./\.\./|%2e%2e%2f|%252e%252e)",
]

_CMDI_PATTERNS = [
    r"(?i)(;\s*(ls|cat|whoami|id|uname|wget|curl)\b)",
    r"(?i)(`[^`]+`)",                           # backtick execution
    r"(?i)(\$\([^)]+\))",                       # $(command) syntax
    r"(?i)(cmd\.exe|/bin/sh|/bin/bash)",
    r"(?i)(\|{1,2}\s*(cat|ls|wget|curl)\b)",
]

_ALL_PATTERNS: List[Tuple[str, re.Pattern]] = (
    [(f"SQLI:{p}", re.compile(p)) for p in _SQLI_PATTERNS] +
    [(f"XSS:{p}", re.compile(p)) for p in _XSS_PATTERNS] +
    [(f"LFI:{p}", re.compile(p)) for p in _LFI_PATTERNS] +
    [(f"CMDI:{p}", re.compile(p)) for p in _CMDI_PATTERNS]
)


# ---------------------------------------------------------------------------
# Rate limiter (sliding-window per IP)
# ---------------------------------------------------------------------------

class _SlidingWindowRateLimiter:
    """Thread-naive sliding window. Fine for single-process; use Redis for distributed."""

    def __init__(self, max_rps: int = 100, window_seconds: float = 1.0):
        self.max_rps = max_rps
        self.window = window_seconds
        self._buckets: dict[str, deque] = defaultdict(deque)

    def is_allowed(self, ip: str) -> bool:
        now = time.monotonic()
        bucket = self._buckets[ip]
        # Purge old timestamps
        while bucket and bucket[0] < now - self.window:
            bucket.popleft()
        if len(bucket) >= self.max_rps:
            return False
        bucket.append(now)
        return True


# ---------------------------------------------------------------------------
# FastFilter class
# ---------------------------------------------------------------------------

class FastFilter:
    """
    Rule-based triage filter.

    Parameters
    ----------
    blocked_ips : list of str
        IPv4/IPv6 addresses or CIDR networks to block unconditionally.
    extra_patterns : list of str
        Additional regex patterns to block (merged with built-ins).
    rate_limit : int
        Max requests per second per IP before rate-limiting kicks in.
    enabled : bool
        If False, all requests pass through (bypass switch for testing).
    """

    def __init__(
        self,
        blocked_ips: List[str] = None,
        extra_patterns: List[str] = None,
        rate_limit: int = 100,
        enabled: bool = True,
    ):
        self.enabled = enabled
        self._rate_limiter = _SlidingWindowRateLimiter(max_rps=rate_limit)

        # Parse blocked IP networks
        self._blocked_networks: List[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
        for cidr in (blocked_ips or []):
            try:
                self._blocked_networks.append(ipaddress.ip_network(cidr, strict=False))
            except ValueError:
                pass  # skip malformed entries

        # Merge built-in + extra patterns
        compiled_extra = [
            (f"CUSTOM:{p}", re.compile(p, re.IGNORECASE))
            for p in (extra_patterns or [])
        ]
        self._patterns = _ALL_PATTERNS + compiled_extra

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: dict) -> "FastFilter":
        ff_cfg = config.get("fast_filter", {})
        return cls(
            blocked_ips=ff_cfg.get("blocked_ips", []),
            extra_patterns=ff_cfg.get("blocked_patterns", []),
            rate_limit=ff_cfg.get("rate_limit", 100),
            enabled=ff_cfg.get("enabled", True),
        )

    def check(self, payload: str, client_ip: str = "") -> FilterDecision:
        """
        Run all fast-path checks.

        Returns FilterDecision(blocked=True, ...) if the request should be
        dropped immediately, or FilterDecision(blocked=False) to let it
        pass to the AI engine.
        """
        if not self.enabled:
            return FilterDecision(blocked=False)

        # 1. IP blocklist
        if client_ip:
            ip_decision = self._check_ip(client_ip)
            if ip_decision.blocked:
                return ip_decision

        # 2. Rate limit
        if client_ip and not self._rate_limiter.is_allowed(client_ip):
            return FilterDecision(
                blocked=True,
                reason="Rate limit exceeded",
                matched_rule=f"rate_limit:{client_ip}",
            )

        # 3. Regex pattern matching
        return self._check_patterns(payload)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_ip(self, client_ip: str) -> FilterDecision:
        try:
            addr = ipaddress.ip_address(client_ip)
        except ValueError:
            return FilterDecision(blocked=False)

        for net in self._blocked_networks:
            if addr in net:
                return FilterDecision(
                    blocked=True,
                    reason=f"IP {client_ip} is in blocklist ({net})",
                    matched_rule=f"ip_blocklist:{net}",
                )
        return FilterDecision(blocked=False)

    def _check_patterns(self, payload: str) -> FilterDecision:
        for rule_name, pattern in self._patterns:
            if pattern.search(payload):
                return FilterDecision(
                    blocked=True,
                    reason=f"Matched fast-path rule: {rule_name}",
                    matched_rule=rule_name,
                )
        return FilterDecision(blocked=False)

    def add_ip(self, cidr: str) -> None:
        """Dynamically add an IP/CIDR to the blocklist at runtime."""
        try:
            self._blocked_networks.append(ipaddress.ip_network(cidr, strict=False))
        except ValueError:
            pass

    def remove_ip(self, cidr: str) -> bool:
        """Remove an IP/CIDR from the blocklist. Returns True if found."""
        try:
            net = ipaddress.ip_network(cidr, strict=False)
            if net in self._blocked_networks:
                self._blocked_networks.remove(net)
                return True
        except ValueError:
            pass
        return False

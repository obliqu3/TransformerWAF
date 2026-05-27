"""
waf_engine/outbound_detector.py
--------------------------------
Outbound Anomaly Detection — Phase 3 of the WAF pipeline.

Analyses SERVER RESPONSES (not just incoming requests) to detect:
  - C2 (Command & Control) beacon patterns in outgoing traffic
  - Data exfiltration: large unexpected outbound payloads
  - HTTP response splitting / header injection in server responses
  - Suspicious redirects to external domains
  - Internal error leakage (stack traces, DB errors, credentials in responses)

Architecture
------------
After the AI engine classifies the REQUEST, the response from the
internal server passes through this detector before being sent back
to the client. It catches the scenario where an internal machine has
ALREADY been compromised and is phoning home.

    Client ──► [WAF Proxy] ──► Internal Server
                   ▲                │
                   │   ◄── Response ┘
                   │
             [OutboundDetector]  ← analyses response
                   │
              [Decision: Pass / Alert / Strip]
"""

from __future__ import annotations

import hashlib
import ipaddress
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from urllib.parse import urlparse

import structlog

log = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Known C2 / malware indicators (minimal static list — augment via threat feeds)
# ---------------------------------------------------------------------------

# Beacon user-agents used by common RATs and implants
_C2_USER_AGENTS = [
    r"(?i)python-requests/[0-9]",          # common in simple C2 bots
    r"(?i)curl/[0-9]",                     # curl-based beacons
    r"(?i)Go-http-client",                 # Go-based implants
    r"(?i)Cobalt Strike",
    r"(?i)Metasploit",
    r"(?i)sqlmap",
    r"(?i)Nmap",
    r"(?i)masscan",
    r"(?i)zgrab",
]

# Patterns in response BODIES that suggest compromise / leakage
_LEAK_PATTERNS = [
    # Stack traces / error details
    (r"(?i)(traceback \(most recent call last\)|at \w+\.java:\d+|mysqli_connect\(\))",
     "STACK_TRACE_LEAKAGE"),
    # Database errors
    (r"(?i)(you have an error in your sql syntax|ORA-\d{5}|pg_query\(\)|mysql_fetch_array)",
     "DB_ERROR_LEAKAGE"),
    # Credential patterns
    (r"(?i)(password\s*[:=]\s*['\"]?[A-Za-z0-9!@#$%^&*]{6,}['\"]?)",
     "CREDENTIAL_LEAKAGE"),
    # AWS keys
    (r"AKIA[0-9A-Z]{16}",
     "AWS_KEY_LEAKAGE"),
    # Private keys
    (r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----",
     "PRIVATE_KEY_LEAKAGE"),
    # Internal IP disclosure
    (r"(?:10\.|172\.(?:1[6-9]|2\d|3[01])\.|192\.168\.)\d+\.\d+",
     "INTERNAL_IP_DISCLOSURE"),
    # WordPress / CMS version disclosure
    (r"(?i)(wp-content/plugins/|Joomla! [0-9]|Drupal [0-9])",
     "CMS_VERSION_DISCLOSURE"),
]

# Suspicious redirect destinations (internal → external)
_SUSPICIOUS_REDIRECT_TLDS = {".ru", ".cn", ".xyz", ".tk", ".ml", ".ga", ".cf"}

# Reserved / internal IP ranges
_INTERNAL_NETWORKS = [
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
]

# Compiled patterns
_COMPILED_LEAK_PATTERNS = [
    (re.compile(p), label) for p, label in _LEAK_PATTERNS
]
_COMPILED_C2_UA = [re.compile(p) for p in _C2_USER_AGENTS]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class OutboundThreat:
    """Describes a detected outbound anomaly."""
    threat_type: str                   # C2_BEACON | EXFILTRATION | LEAKAGE | REDIRECT
    sub_type: str                      # e.g. STACK_TRACE_LEAKAGE, AWS_KEY_LEAKAGE
    severity: str                      # CRITICAL | HIGH | MEDIUM | LOW
    description: str
    evidence: str                      # snippet of the evidence (truncated)
    timestamp: float = field(default_factory=time.time)


@dataclass
class OutboundDecision:
    """Result of outbound analysis."""
    action: str                        # PASS | ALERT | STRIP_HEADERS
    threats: List[OutboundThreat]
    response_size: int
    analysis_ms: float

    @property
    def is_suspicious(self) -> bool:
        return len(self.threats) > 0

    @property
    def highest_severity(self) -> Optional[str]:
        order = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
        for level in order:
            if any(t.severity == level for t in self.threats):
                return level
        return None


# ---------------------------------------------------------------------------
# OutboundDetector
# ---------------------------------------------------------------------------

class OutboundDetector:
    """
    Analyses HTTP server responses for signs of compromise, data leakage,
    and C2 communication.

    Parameters
    ----------
    max_body_scan_bytes : int
        Maximum bytes of response body to scan (default 64 KB).
        Larger responses are truncated for performance.
    large_response_threshold_kb : int
        Responses larger than this (KB) on unexpected endpoints trigger
        an exfiltration alert.
    blocked_external_domains : list
        Known-bad external domains to flag in redirects.
    strip_server_header : bool
        Automatically strip the Server: header from responses to prevent
        version fingerprinting.
    """

    def __init__(
        self,
        max_body_scan_bytes: int = 65536,
        large_response_threshold_kb: int = 1024,
        blocked_external_domains: Optional[List[str]] = None,
        strip_server_header: bool = True,
    ):
        self.max_body_scan_bytes = max_body_scan_bytes
        self.large_response_threshold_kb = large_response_threshold_kb
        self.blocked_external_domains = set(blocked_external_domains or [])
        self.strip_server_header = strip_server_header

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: dict) -> "OutboundDetector":
        outbound_cfg = config.get("outbound_detector", {})
        return cls(
            max_body_scan_bytes=outbound_cfg.get("max_body_scan_bytes", 65536),
            large_response_threshold_kb=outbound_cfg.get("large_response_threshold_kb", 1024),
            blocked_external_domains=outbound_cfg.get("blocked_external_domains", []),
            strip_server_header=outbound_cfg.get("strip_server_header", True),
        )

    def analyse(
        self,
        response_headers: Dict[str, str],
        response_body: bytes,
        status_code: int,
        request_path: str = "/",
        request_headers: Optional[Dict[str, str]] = None,
        client_ip: str = "",
    ) -> OutboundDecision:
        """
        Analyse a server response for outbound threats.

        Parameters
        ----------
        response_headers : dict
            HTTP response headers (header name → value)
        response_body : bytes
            Raw response body
        status_code : int
            HTTP status code
        request_path : str
            The path that was requested (for context)
        request_headers : dict
            Original request headers (for UA / referer analysis)
        client_ip : str
            Client IP address

        Returns
        -------
        OutboundDecision
        """
        t0 = time.time()
        threats: List[OutboundThreat] = []
        req_headers = request_headers or {}

        # 1. Response size check
        size_threat = self._check_response_size(response_body, request_path)
        if size_threat:
            threats.append(size_threat)

        # 2. Body content scanning (stack traces, credentials, keys)
        body_text = response_body[:self.max_body_scan_bytes].decode("utf-8", errors="replace")
        body_threats = self._scan_body(body_text)
        threats.extend(body_threats)

        # 3. Redirect analysis
        redirect_threat = self._check_redirect(response_headers, status_code)
        if redirect_threat:
            threats.append(redirect_threat)

        # 4. Header injection / response splitting
        header_threats = self._check_response_headers(response_headers)
        threats.extend(header_threats)

        # 5. C2 beacon indicators in request headers
        c2_threats = self._check_c2_indicators(req_headers, response_body)
        threats.extend(c2_threats)

        # 6. Determine action
        action = "PASS"
        if any(t.severity in ("CRITICAL", "HIGH") for t in threats):
            action = "ALERT"
        if self.strip_server_header and "server" in {k.lower() for k in response_headers}:
            action = "STRIP_HEADERS" if action == "PASS" else action

        analysis_ms = round((time.time() - t0) * 1000, 2)

        if threats:
            log.warning(
                "outbound.threats_detected",
                count=len(threats),
                types=[t.threat_type for t in threats],
                path=request_path,
                client_ip=client_ip,
            )

        return OutboundDecision(
            action=action,
            threats=threats,
            response_size=len(response_body),
            analysis_ms=analysis_ms,
        )

    # ------------------------------------------------------------------
    # Detection methods
    # ------------------------------------------------------------------

    def _check_response_size(self, body: bytes, path: str) -> Optional[OutboundThreat]:
        """Flag unexpectedly large responses on non-download endpoints."""
        size_kb = len(body) / 1024
        threshold_kb = self.large_response_threshold_kb

        # Allow large responses on obvious download paths
        download_paths = {"/download", "/export", "/backup", "/dump", "/assets", "/static"}
        if any(path.startswith(dp) for dp in download_paths):
            return None

        if size_kb > threshold_kb:
            return OutboundThreat(
                threat_type="EXFILTRATION",
                sub_type="LARGE_RESPONSE",
                severity="MEDIUM",
                description=(
                    f"Response of {size_kb:.0f} KB on {path!r} exceeds "
                    f"threshold of {threshold_kb} KB. Possible data exfiltration."
                ),
                evidence=f"Content-Length: {len(body)} bytes",
            )
        return None

    def _scan_body(self, body_text: str) -> List[OutboundThreat]:
        """Scan response body for sensitive data patterns."""
        threats = []
        for pattern, sub_type in _COMPILED_LEAK_PATTERNS:
            match = pattern.search(body_text)
            if match:
                severity = "CRITICAL" if "KEY" in sub_type or "CREDENTIAL" in sub_type else "HIGH"
                evidence = match.group(0)[:120]
                threats.append(OutboundThreat(
                    threat_type="LEAKAGE",
                    sub_type=sub_type,
                    severity=severity,
                    description=f"Sensitive data pattern detected in response body: {sub_type}",
                    evidence=evidence,
                ))
        return threats

    def _check_redirect(
        self,
        headers: Dict[str, str],
        status_code: int,
    ) -> Optional[OutboundThreat]:
        """Detect suspicious redirects to external / known-bad domains."""
        if status_code not in (301, 302, 303, 307, 308):
            return None

        location = next(
            (v for k, v in headers.items() if k.lower() == "location"),
            None
        )
        if not location:
            return None

        try:
            parsed = urlparse(location)
            hostname = parsed.hostname or ""

            # Check for redirect to known-bad domains
            if hostname in self.blocked_external_domains:
                return OutboundThreat(
                    threat_type="REDIRECT",
                    sub_type="BLOCKED_DOMAIN_REDIRECT",
                    severity="CRITICAL",
                    description=f"Response redirects to blocked domain: {hostname}",
                    evidence=location[:200],
                )

            # Suspicious TLD check
            for tld in _SUSPICIOUS_REDIRECT_TLDS:
                if hostname.endswith(tld):
                    return OutboundThreat(
                        threat_type="REDIRECT",
                        sub_type="SUSPICIOUS_TLD_REDIRECT",
                        severity="HIGH",
                        description=f"Redirect to suspicious TLD domain: {hostname}",
                        evidence=location[:200],
                    )

            # Redirect to private IP ranges (SSRF-style)
            try:
                ip = ipaddress.ip_address(hostname)
                for net in _INTERNAL_NETWORKS:
                    if ip in net:
                        return OutboundThreat(
                            threat_type="REDIRECT",
                            sub_type="INTERNAL_IP_REDIRECT",
                            severity="HIGH",
                            description=f"Redirect to internal IP: {hostname}",
                            evidence=location[:200],
                        )
            except ValueError:
                pass  # hostname is not an IP

        except Exception:
            pass

        return None

    def _check_response_headers(self, headers: Dict[str, str]) -> List[OutboundThreat]:
        """Detect HTTP response splitting and header injection."""
        threats = []
        for key, value in headers.items():
            # Response splitting: CRLF in header value
            if "\r" in value or "\n" in value:
                threats.append(OutboundThreat(
                    threat_type="HEADER_INJECTION",
                    sub_type="CRLF_IN_HEADER",
                    severity="HIGH",
                    description=f"CRLF characters found in response header {key!r}",
                    evidence=repr(value[:100]),
                ))

        return threats

    def _check_c2_indicators(
        self,
        request_headers: Dict[str, str],
        response_body: bytes,
    ) -> List[OutboundThreat]:
        """
        Detect C2 beacon patterns.

        Heuristics:
          - Request user-agent matches known RAT/implant patterns
          - Response body is short, regular-interval (timing-based — needs history)
          - Response contains base64-encoded commands (high entropy short strings)
        """
        threats = []
        ua = request_headers.get("User-Agent", request_headers.get("user-agent", ""))

        for pattern in _COMPILED_C2_UA:
            if pattern.search(ua):
                threats.append(OutboundThreat(
                    threat_type="C2_BEACON",
                    sub_type="MALICIOUS_USER_AGENT",
                    severity="HIGH",
                    description=f"Request user-agent matches known C2/scanner signature: {ua[:80]}",
                    evidence=ua[:120],
                ))
                break

        # High-entropy short response (typical C2 command delivery)
        if 10 < len(response_body) < 512:
            entropy = self._shannon_entropy(response_body)
            if entropy > 5.5:  # base64/encrypted payloads have entropy ~6.0
                threats.append(OutboundThreat(
                    threat_type="C2_BEACON",
                    sub_type="HIGH_ENTROPY_RESPONSE",
                    severity="MEDIUM",
                    description=(
                        f"Short response ({len(response_body)}B) with high Shannon entropy "
                        f"({entropy:.2f} bits/byte) — possible encrypted C2 command."
                    ),
                    evidence=response_body[:64].hex(),
                ))

        return threats

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def _shannon_entropy(data: bytes) -> float:
        """Calculate Shannon entropy in bits per byte."""
        if not data:
            return 0.0
        from collections import Counter
        import math
        counts = Counter(data)
        total = len(data)
        return -sum(
            (c / total) * math.log2(c / total)
            for c in counts.values()
            if c > 0
        )

    def sanitize_response_headers(self, headers: Dict[str, str]) -> Dict[str, str]:
        """
        Strip or sanitize response headers before forwarding to client.
        Removes version-disclosing headers and neutralises header injection.
        """
        suppress = {"server", "x-powered-by", "x-aspnet-version", "x-generator"}
        sanitized = {}
        for key, value in headers.items():
            if key.lower() in suppress and self.strip_server_header:
                continue
            # Remove CRLF from header values
            clean_value = value.replace("\r", "").replace("\n", "")
            sanitized[key] = clean_value
        # Add WAF identification
        sanitized["X-Protected-By"] = "TransformerWAF/1.0"
        return sanitized

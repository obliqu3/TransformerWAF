"""
waf_engine/preprocessor.py
---------------------------
HTTP Payload Tokenizer & Preprocessor.

Before feeding a raw HTTP payload to DistilBERT, this stage:

  1. Decodes obfuscation layers  (URL-encoding, HTML entities, Base64, hex)
  2. Normalises whitespace and casing
  3. Extracts structural components (method, path, query, body, headers)
  4. Builds a clean, canonical payload string for the AI engine
  5. Generates per-component feature flags for the fast-filter

Why this matters
----------------
Attackers routinely double-encode payloads to evade WAFs:
  %27%20OR%20%271%27%3D%271   →  ' OR '1'='1
  &#x27;&#x20;OR&#x20;&#x27;1&#x27;=&#x27;1&#x27;  →  same
  \x27 OR \x31=\x31            →  same

The preprocessor peels all these layers so the AI sees the canonical
attack string, and so the fast-filter regex can match it reliably.
"""

from __future__ import annotations

import base64
import html
import re
import urllib.parse
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Structured HTTP components
# ---------------------------------------------------------------------------

@dataclass
class HttpComponents:
    """Structured breakdown of an HTTP request."""
    method:      str = "GET"
    path:        str = "/"
    query:       Dict[str, List[str]] = field(default_factory=dict)
    body:        str = ""
    headers:     Dict[str, str] = field(default_factory=dict)
    content_type: str = ""
    raw:         str = ""


@dataclass
class PreprocessResult:
    """Result of payload preprocessing."""
    canonical:         str          # cleaned, decoded payload for AI
    components:        HttpComponents
    decode_layers:     List[str]    # which decode steps were applied
    flags:             Dict[str, bool]  # structural feature flags
    original_length:   int
    canonical_length:  int
    obfuscation_score: float        # 0.0–1.0 how heavily obfuscated

    @property
    def was_obfuscated(self) -> bool:
        return self.obfuscation_score > 0.1 or len(self.decode_layers) > 0


# ---------------------------------------------------------------------------
# Decode helpers
# ---------------------------------------------------------------------------

_HEX_ESCAPE    = re.compile(r'\\x([0-9a-fA-F]{2})')
_UNICODE_ESC   = re.compile(r'\\u([0-9a-fA-F]{4})')
_HTML_ENTITY   = re.compile(r'&#(?:x([0-9a-fA-F]+)|([0-9]+));')
_HTML_NAMED    = re.compile(r'&([a-z]+);')
_DOUBLE_SLASH  = re.compile(r'/{2,}')
_NULL_BYTES    = re.compile(r'\x00+')
_CTRL_CHARS    = re.compile(r'[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]')
_WHITESPACE    = re.compile(r'\s+')

# Known safe HTML entities (subset — expand as needed)
_NAMED_ENTITIES = {
    "amp": "&", "lt": "<", "gt": ">", "quot": '"',
    "apos": "'", "nbsp": " ", "copy": "©", "reg": "®",
}


def _url_decode(text: str, max_rounds: int = 4) -> Tuple[str, int]:
    """URL-decode repeatedly until stable (catches double-encoding). Returns (decoded, rounds)."""
    current = text
    rounds = 0
    for _ in range(max_rounds):
        decoded = urllib.parse.unquote_plus(current)
        if decoded == current:
            break
        current = decoded
        rounds += 1
    return current, rounds


def _html_decode(text: str) -> str:
    """Decode HTML entities including numeric (&#x41;, &#65;) and named (&amp;)."""
    def replace_entity(m: re.Match) -> str:
        hex_part, dec_part = m.group(1), m.group(2)
        try:
            code = int(hex_part, 16) if hex_part else int(dec_part)
            return chr(code)
        except (ValueError, OverflowError):
            return m.group(0)

    text = _HTML_ENTITY.sub(replace_entity, text)
    text = html.unescape(text)
    return text


def _hex_unescape(text: str) -> str:
    """Replace \\xNN and \\uNNNN escape sequences with their characters."""
    try:
        text = _HEX_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)
        text = _UNICODE_ESC.sub(lambda m: chr(int(m.group(1), 16)), text)
    except (ValueError, OverflowError):
        pass
    return text


def _base64_decode_fragments(text: str) -> Tuple[str, int]:
    """
    Find and decode base64 fragments embedded in the payload.
    Only decodes fragments that look like printable attack strings.
    Returns (text_with_decoded_fragments, count_decoded).
    """
    # Match base64-looking substrings (min 16 chars, valid alphabet)
    pattern = re.compile(r'[A-Za-z0-9+/]{16,}={0,2}')
    decoded_count = 0

    def try_decode(m: re.Match) -> str:
        nonlocal decoded_count
        candidate = m.group(0)
        # Must be valid base64 length (multiple of 4 with padding)
        padded = candidate + "=" * (4 - len(candidate) % 4) if len(candidate) % 4 else candidate
        try:
            decoded = base64.b64decode(padded, validate=True).decode("utf-8", errors="strict")
            # Only substitute if decoded result is printable ASCII (looks like attack)
            if decoded.isprintable() and len(decoded) >= 4:
                decoded_count += 1
                return f"[b64:{decoded}]"
        except Exception:
            pass
        return candidate

    result = pattern.sub(try_decode, text)
    return result, decoded_count


def _unicode_confusables(text: str) -> str:
    """
    Replace common Unicode confusable characters used to bypass filters.
    e.g. fullwidth ASCII, Cyrillic lookalikes, mathematical bold letters.
    """
    # Fullwidth ASCII: ！ (！=0xFF01) through ～ (～=0xFF5E) → normal ASCII
    def fw_to_ascii(c: str) -> str:
        cp = ord(c)
        if 0xFF01 <= cp <= 0xFF5E:
            return chr(cp - 0xFEE0)
        return c

    return "".join(fw_to_ascii(c) for c in text)


# ---------------------------------------------------------------------------
# HTTP parser
# ---------------------------------------------------------------------------

_REQUEST_LINE = re.compile(
    r'^(?P<method>GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS|TRACE|CONNECT)\s+'
    r'(?P<path>[^\s?]+)'
    r'(?:\?(?P<query>[^\s]*))?'
    r'(?:\s+HTTP/[\d.]+)?',
    re.IGNORECASE,
)

_HEADER_LINE = re.compile(r'^([A-Za-z0-9_-]+)\s*:\s*(.+)$')


def parse_http_request(raw: str) -> HttpComponents:
    """
    Loosely parse a raw HTTP request string into its components.
    Does not require a well-formed HTTP/1.1 message — handles partial
    payloads as seen in WAF inspection contexts.
    """
    comp = HttpComponents(raw=raw)
    lines = raw.replace('\r\n', '\n').split('\n')

    if not lines:
        return comp

    # Try to parse request line
    first_line = lines[0].strip()
    m = _REQUEST_LINE.match(first_line)
    if m:
        comp.method = m.group("method").upper()
        comp.path   = m.group("path") or "/"
        qs          = m.group("query") or ""
        if qs:
            comp.query = dict(urllib.parse.parse_qs(qs, keep_blank_values=True))

    # Parse headers and body
    in_body   = False
    body_lines: List[str] = []
    headers_raw: Dict[str, str] = {}

    for line in lines[1:]:
        if not in_body:
            if line.strip() == "":
                in_body = True
                continue
            hm = _HEADER_LINE.match(line)
            if hm:
                headers_raw[hm.group(1).lower()] = hm.group(2).strip()
        else:
            body_lines.append(line)

    comp.headers      = headers_raw
    comp.content_type = headers_raw.get("content-type", "")
    comp.body         = "\n".join(body_lines).strip()

    # Parse URL-encoded body params into query dict
    ct = comp.content_type.lower()
    if "application/x-www-form-urlencoded" in ct and comp.body:
        try:
            parsed = urllib.parse.parse_qs(comp.body, keep_blank_values=True)
            comp.query.update(parsed)
        except Exception:
            pass

    return comp


# ---------------------------------------------------------------------------
# Main preprocessor
# ---------------------------------------------------------------------------

class PayloadPreprocessor:
    """
    Cleans, decodes, and normalises HTTP payloads before AI classification.

    Parameters
    ----------
    max_length : int
        Maximum length of the canonical output (truncate beyond this).
    decode_base64 : bool
        Whether to attempt base64 fragment decoding (slightly slower).
    decode_unicode_confusables : bool
        Whether to map fullwidth / confusable Unicode to ASCII.
    normalize_case : bool
        Lowercase the canonical output for more consistent tokenisation.
    """

    def __init__(
        self,
        max_length:                  int  = 1024,
        decode_base64:               bool = True,
        decode_unicode_confusables:  bool = True,
        normalize_case:              bool = False,
    ):
        self.max_length                 = max_length
        self.decode_base64              = decode_base64
        self.decode_unicode_confusables = decode_unicode_confusables
        self.normalize_case             = normalize_case

    def process(self, raw: str) -> PreprocessResult:
        """
        Full preprocessing pipeline.

        1. Parse HTTP components
        2. URL-decode (multi-round)
        3. HTML-decode
        4. Hex / Unicode escape unescape
        5. Base64 fragment decode (optional)
        6. Unicode confusable normalisation (optional)
        7. Whitespace normalisation
        8. Build canonical string
        9. Compute feature flags + obfuscation score
        """
        original_length = len(raw)
        decode_layers: List[str] = []

        # ── Parse structure ──────────────────────────────────────
        components = parse_http_request(raw)

        # ── Work on the full raw text + body combined ────────────
        working = raw

        # ── Step 1: URL decode ───────────────────────────────────
        decoded_url, url_rounds = _url_decode(working)
        if url_rounds > 0:
            working = decoded_url
            label = f"url_decode×{url_rounds}" if url_rounds > 1 else "url_decode"
            decode_layers.append(label)

        # ── Step 2: HTML entities ────────────────────────────────
        decoded_html = _html_decode(working)
        if decoded_html != working:
            decode_layers.append("html_entity_decode")
            working = decoded_html

        # ── Step 3: Hex / unicode escapes ────────────────────────
        decoded_hex = _hex_unescape(working)
        if decoded_hex != working:
            decode_layers.append("hex_unescape")
            working = decoded_hex

        # ── Step 4: Base64 fragments ─────────────────────────────
        b64_count = 0
        if self.decode_base64:
            decoded_b64, b64_count = _base64_decode_fragments(working)
            if b64_count > 0:
                decode_layers.append(f"base64_decode×{b64_count}")
                working = decoded_b64

        # ── Step 5: Unicode confusables ──────────────────────────
        if self.decode_unicode_confusables:
            normalised = _unicode_confusables(working)
            if normalised != working:
                decode_layers.append("unicode_confusable_norm")
                working = normalised

        # ── Step 6: Remove null bytes / control chars ────────────
        cleaned = _NULL_BYTES.sub(" ", working)
        cleaned = _CTRL_CHARS.sub(" ", cleaned)

        # ── Step 7: Whitespace normalisation ────────────────────
        canonical = _WHITESPACE.sub(" ", cleaned).strip()

        # ── Step 8: Optional lowercase ───────────────────────────
        if self.normalize_case:
            canonical = canonical.lower()

        # ── Step 9: Truncate ─────────────────────────────────────
        if len(canonical) > self.max_length:
            canonical = canonical[:self.max_length]

        # ── Compute feature flags ────────────────────────────────
        flags = self._compute_flags(canonical, components)

        # ── Obfuscation score ─────────────────────────────────────
        obfuscation_score = self._obfuscation_score(
            raw, canonical, decode_layers, b64_count
        )

        return PreprocessResult(
            canonical=canonical,
            components=components,
            decode_layers=decode_layers,
            flags=flags,
            original_length=original_length,
            canonical_length=len(canonical),
            obfuscation_score=obfuscation_score,
        )

    # ------------------------------------------------------------------
    # Feature flags
    # ------------------------------------------------------------------

    _SQL_KEYWORDS = re.compile(
        r'(?i)\b(select|union|insert|update|delete|drop|create|alter|exec|execute|'
        r'information_schema|sys\.tables|xp_cmdshell|sp_executesql)\b'
    )
    _XSS_MARKERS  = re.compile(r'(?i)(<script|onerror|onload|javascript:|document\.cookie)')
    _PATH_TRAV    = re.compile(r'(\.\./|\.\.\\|%2e%2e)')
    _CMD_MARKERS  = re.compile(r'(?i)(;\s*(ls|cat|id|whoami|cmd|powershell|bash|sh)\b|`[^`]+`|\$\()')
    _SSTI_MARKERS = re.compile(r'(\{\{|\$\{|<%=|@\{)')

    def _compute_flags(self, canonical: str, comp: HttpComponents) -> Dict[str, bool]:
        return {
            "has_sql_keywords":   bool(self._SQL_KEYWORDS.search(canonical)),
            "has_xss_markers":    bool(self._XSS_MARKERS.search(canonical)),
            "has_path_traversal": bool(self._PATH_TRAV.search(canonical)),
            "has_cmd_markers":    bool(self._CMD_MARKERS.search(canonical)),
            "has_ssti_markers":   bool(self._SSTI_MARKERS.search(canonical)),
            "has_query_params":   bool(comp.query),
            "has_body":           bool(comp.body),
            "has_file_upload":    "multipart/form-data" in comp.content_type.lower(),
            "is_json_body":       "application/json" in comp.content_type.lower(),
            "method_is_post":     comp.method == "POST",
            "method_is_unusual":  comp.method not in ("GET", "POST", "PUT", "DELETE", "PATCH"),
        }

    # ------------------------------------------------------------------
    # Obfuscation score
    # ------------------------------------------------------------------

    def _obfuscation_score(
        self,
        original:      str,
        canonical:     str,
        decode_layers: List[str],
        b64_count:     int,
    ) -> float:
        score = 0.0

        # Each decode layer adds to the score
        score += len(decode_layers) * 0.15

        # Double-encoding bumps score more
        if any("×2" in l or "×3" in l or "×4" in l for l in decode_layers):
            score += 0.25

        # Base64 fragments
        score += b64_count * 0.2

        # Length reduction (heavy encoding → much longer original)
        if original and canonical:
            ratio = len(original) / max(len(canonical), 1)
            if ratio > 2:
                score += min((ratio - 2) * 0.1, 0.3)

        # Percent-encoding density in original
        pct_count = original.count("%")
        if len(original) > 0:
            pct_density = pct_count / len(original)
            score += min(pct_density * 2, 0.4)

        return round(min(score, 1.0), 3)


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------

_default_preprocessor = PayloadPreprocessor()


def preprocess(raw: str) -> PreprocessResult:
    """Preprocess a payload with default settings."""
    return _default_preprocessor.process(raw)

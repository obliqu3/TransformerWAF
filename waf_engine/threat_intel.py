"""
waf_engine/threat_intel.py
---------------------------
Threat Intelligence Feed Integrator.

Pulls Indicators of Compromise (IOCs) from public threat feeds and
integrates them with the WAF fast-filter blocklist.

Supported feed types:
  - Plain IP lists (one IP/CIDR per line)
  - CSV with configurable IP column
  - Emerging Threats / Feodo Tracker JSON
  - Local static feeds (files on disk)

The ThreatIntelManager runs as a background task, refreshing feeds
on a configurable schedule, and exposes a simple `is_malicious_ip()`
lookup backed by an efficient prefix trie / set.

Usage
-----
    manager = ThreatIntelManager.from_config(config)
    await manager.start()                       # begin background refresh
    result = manager.check_ip("185.234.219.2")  # IOC lookup
    await manager.stop()
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import structlog

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Feed types
# ---------------------------------------------------------------------------

class FeedFormat(str, Enum):
    PLAIN_IP    = "plain_ip"       # one IP / CIDR per line, # comments ok
    CSV         = "csv"            # CSV with a named IP column
    JSON_ARRAY  = "json_array"     # JSON array of IP strings
    FEODO       = "feodo"          # Feodo Tracker JSON (botnet C2s)
    LOCAL_FILE  = "local_file"     # local file on disk (any of the above)


@dataclass
class FeedConfig:
    name: str
    url: str
    format: FeedFormat
    refresh_interval_seconds: int = 3600
    ip_column: str = "ip"          # for CSV feeds
    enabled: bool = True
    description: str = ""


@dataclass
class ThreatEntry:
    ip: str
    feed_name: str
    category: str = "UNKNOWN"      # C2, SCANNER, BOTNET, TOR, etc.
    confidence: float = 1.0
    added_at: float = field(default_factory=time.time)
    expires_at: Optional[float] = None

    @property
    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return time.time() > self.expires_at


@dataclass
class IpCheckResult:
    is_malicious: bool
    ip: str
    entries: List[ThreatEntry]
    lookup_ms: float

    @property
    def feeds(self) -> List[str]:
        return list({e.feed_name for e in self.entries})

    @property
    def categories(self) -> List[str]:
        return list({e.category for e in self.entries})

    @property
    def max_confidence(self) -> float:
        if not self.entries:
            return 0.0
        return max(e.confidence for e in self.entries)


# ---------------------------------------------------------------------------
# Built-in sample feed configs (public, well-known threat lists)
# ---------------------------------------------------------------------------

DEFAULT_FEEDS: List[FeedConfig] = [
    FeedConfig(
        name="feodo_tracker",
        url="https://feodotracker.abuse.ch/downloads/ipblocklist.json",
        format=FeedFormat.FEODO,
        refresh_interval_seconds=3600,
        description="Feodo Tracker — active botnet C2 servers",
    ),
    FeedConfig(
        name="emerging_threats_compromised",
        url="https://rules.emergingthreats.net/blockrules/compromised-ips.txt",
        format=FeedFormat.PLAIN_IP,
        refresh_interval_seconds=7200,
        description="Emerging Threats — compromised hosts",
    ),
    FeedConfig(
        name="tor_exit_nodes",
        url="https://check.torproject.org/torbulkexitlist",
        format=FeedFormat.PLAIN_IP,
        refresh_interval_seconds=1800,
        description="Tor Project — exit node IP list",
    ),
]


# ---------------------------------------------------------------------------
# IP set with CIDR support (fast prefix lookup)
# ---------------------------------------------------------------------------

class IpBlockSet:
    """
    Efficient set for IP address lookups supporting both exact IPs and CIDRs.
    Internally splits into exact-match sets and network prefix lists per /8.
    """

    def __init__(self):
        # Exact IPs (strings for fast set lookup)
        self._exact_v4: Set[str] = set()
        self._exact_v6: Set[str] = set()
        # CIDR networks
        self._networks_v4: List[ipaddress.IPv4Network] = []
        self._networks_v6: List[ipaddress.IPv6Network] = []
        # Metadata per IP/CIDR
        self._metadata: Dict[str, List[ThreatEntry]] = {}

    def add(self, ip_or_cidr: str, entry: ThreatEntry) -> None:
        key = ip_or_cidr.strip()
        if not key or key.startswith("#"):
            return
        try:
            # Try as a network first
            if "/" in key:
                net = ipaddress.ip_network(key, strict=False)
                if isinstance(net, ipaddress.IPv4Network):
                    self._networks_v4.append(net)
                else:
                    self._networks_v6.append(net)
                self._metadata.setdefault(key, []).append(entry)
            else:
                addr = ipaddress.ip_address(key)
                if isinstance(addr, ipaddress.IPv4Address):
                    self._exact_v4.add(key)
                else:
                    self._exact_v6.add(key)
                self._metadata.setdefault(key, []).append(entry)
        except ValueError:
            pass

    def contains(self, ip_str: str) -> Tuple[bool, List[ThreatEntry]]:
        """Return (is_match, list_of_matching_entries)."""
        try:
            addr = ipaddress.ip_address(ip_str)
        except ValueError:
            return False, []

        # Exact match (O(1))
        if ip_str in (self._exact_v4 if isinstance(addr, ipaddress.IPv4Address) else self._exact_v6):
            return True, self._metadata.get(ip_str, [])

        # CIDR match (O(n) — optimise with trie for large lists)
        networks = self._networks_v4 if isinstance(addr, ipaddress.IPv4Address) else self._networks_v6
        for net in networks:
            if addr in net:
                entries = self._metadata.get(str(net), [])
                return True, entries

        return False, []

    @property
    def size(self) -> int:
        return (
            len(self._exact_v4) + len(self._exact_v6) +
            len(self._networks_v4) + len(self._networks_v6)
        )

    def clear(self) -> None:
        self._exact_v4.clear()
        self._exact_v6.clear()
        self._networks_v4.clear()
        self._networks_v6.clear()
        self._metadata.clear()


# ---------------------------------------------------------------------------
# Feed parsers
# ---------------------------------------------------------------------------

def _parse_plain_ip(text: str, feed_name: str, category: str = "UNKNOWN") -> List[Tuple[str, ThreatEntry]]:
    entries = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        # Strip inline comments
        ip = line.split("#")[0].split(";")[0].strip()
        if ip:
            entries.append((ip, ThreatEntry(ip=ip, feed_name=feed_name, category=category)))
    return entries


def _parse_feodo_json(text: str, feed_name: str) -> List[Tuple[str, ThreatEntry]]:
    """Feodo Tracker JSON format: list of objects with ip_address, malware fields."""
    entries = []
    try:
        data = json.loads(text)
        if isinstance(data, list):
            for item in data:
                ip = item.get("ip_address") or item.get("ip") or ""
                malware = item.get("malware", "BOTNET")
                if ip:
                    entries.append((ip, ThreatEntry(
                        ip=ip,
                        feed_name=feed_name,
                        category=f"C2:{malware}",
                        confidence=1.0,
                    )))
    except (json.JSONDecodeError, KeyError):
        pass
    return entries


def _parse_csv_ip(text: str, feed_name: str, ip_column: str = "ip") -> List[Tuple[str, ThreatEntry]]:
    """Parse CSV threat feeds with a named IP column."""
    import csv
    import io
    entries = []
    try:
        reader = csv.DictReader(io.StringIO(text))
        for row in reader:
            ip = row.get(ip_column, "").strip()
            if ip:
                category = row.get("category", row.get("type", "UNKNOWN"))
                confidence = float(row.get("confidence", row.get("score", 1.0)))
                entries.append((ip, ThreatEntry(
                    ip=ip, feed_name=feed_name,
                    category=category, confidence=confidence,
                )))
    except Exception:
        pass
    return entries


def _parse_json_array(text: str, feed_name: str) -> List[Tuple[str, ThreatEntry]]:
    """Parse a plain JSON array of IP strings."""
    entries = []
    try:
        data = json.loads(text)
        if isinstance(data, list):
            for ip in data:
                if isinstance(ip, str):
                    entries.append((ip, ThreatEntry(ip=ip, feed_name=feed_name)))
    except json.JSONDecodeError:
        pass
    return entries


# ---------------------------------------------------------------------------
# ThreatIntelManager
# ---------------------------------------------------------------------------

class ThreatIntelManager:
    """
    Manages multiple threat intelligence feeds, refreshes them on schedule,
    and provides fast IP lookup.

    Parameters
    ----------
    feeds : list of FeedConfig
        Feed definitions to poll.
    cache_dir : str
        Directory to cache feed data locally (survives restarts).
    offline_mode : bool
        If True, only load from cache/local files (no HTTP requests).
    """

    def __init__(
        self,
        feeds: Optional[List[FeedConfig]] = None,
        cache_dir: str = "./data/threat_intel_cache",
        offline_mode: bool = False,
    ):
        self.feeds = feeds or []
        self.cache_dir = Path(cache_dir)
        self.offline_mode = offline_mode

        self._block_set = IpBlockSet()
        self._feed_stats: Dict[str, dict] = {}
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._last_refresh: Dict[str, float] = {}

        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: dict) -> "ThreatIntelManager":
        ti_cfg = config.get("threat_intel", {})
        if not ti_cfg.get("enabled", False):
            return cls(feeds=[])

        feed_cfgs = []
        for f in ti_cfg.get("feeds", []):
            feed_cfgs.append(FeedConfig(
                name=f["name"],
                url=f["url"],
                format=FeedFormat(f.get("format", "plain_ip")),
                refresh_interval_seconds=f.get("refresh_interval_seconds", 3600),
                ip_column=f.get("ip_column", "ip"),
                enabled=f.get("enabled", True),
                description=f.get("description", ""),
            ))

        return cls(
            feeds=feed_cfgs,
            cache_dir=ti_cfg.get("cache_dir", "./data/threat_intel_cache"),
            offline_mode=ti_cfg.get("offline_mode", False),
        )

    def check_ip(self, ip: str) -> IpCheckResult:
        """Synchronous IOC lookup — call from request handler."""
        t0 = time.monotonic()
        found, entries = self._block_set.contains(ip)
        # Filter expired entries
        active = [e for e in entries if not e.is_expired]
        ms = (time.monotonic() - t0) * 1000
        return IpCheckResult(
            is_malicious=found and bool(active),
            ip=ip,
            entries=active,
            lookup_ms=round(ms, 3),
        )

    def add_local_entry(self, ip: str, category: str = "MANUAL", confidence: float = 1.0) -> None:
        """Manually add an IOC to the in-memory block set."""
        entry = ThreatEntry(ip=ip, feed_name="manual", category=category, confidence=confidence)
        self._block_set.add(ip, entry)

    @property
    def total_iocs(self) -> int:
        return self._block_set.size

    @property
    def feed_stats(self) -> Dict[str, dict]:
        return dict(self._feed_stats)

    # ------------------------------------------------------------------
    # Background refresh
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start background feed refresh loop."""
        if self._running:
            return
        self._running = True
        # Do an initial load from cache before going async
        await self._load_all_from_cache()
        self._task = asyncio.create_task(self._refresh_loop())
        log.info("threat_intel.started", feeds=len(self.feeds), iocs=self.total_iocs)

    async def stop(self) -> None:
        """Stop background refresh."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        log.info("threat_intel.stopped")

    async def refresh_all(self) -> None:
        """Force-refresh all feeds immediately."""
        for feed in self.feeds:
            if feed.enabled:
                await self._refresh_feed(feed)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _refresh_loop(self) -> None:
        while self._running:
            now = time.time()
            for feed in self.feeds:
                if not feed.enabled:
                    continue
                last = self._last_refresh.get(feed.name, 0)
                if now - last >= feed.refresh_interval_seconds:
                    await self._refresh_feed(feed)
            await asyncio.sleep(60)  # check every minute

    async def _refresh_feed(self, feed: FeedConfig) -> None:
        log.info("threat_intel.refreshing", feed=feed.name)
        t0 = time.time()

        try:
            text = await self._fetch_feed(feed)
            if text is None:
                return

            entries = self._parse_feed(feed, text)

            # Cache to disk
            cache_path = self.cache_dir / f"{feed.name}.cache"
            cache_path.write_text(text, encoding="utf-8", errors="replace")

            # Update block set (incremental add — don't wipe other feeds)
            added = 0
            for ip, entry in entries:
                self._block_set.add(ip, entry)
                added += 1

            self._last_refresh[feed.name] = time.time()
            elapsed = time.time() - t0
            self._feed_stats[feed.name] = {
                "last_refresh": self._last_refresh[feed.name],
                "iocs_loaded": added,
                "elapsed_s": round(elapsed, 2),
                "status": "ok",
            }
            log.info("threat_intel.feed_refreshed",
                     feed=feed.name, iocs=added, elapsed_s=round(elapsed, 2))

        except Exception as e:
            log.error("threat_intel.feed_error", feed=feed.name, error=str(e))
            self._feed_stats[feed.name] = {"status": "error", "error": str(e)}

    async def _fetch_feed(self, feed: FeedConfig) -> Optional[str]:
        """Fetch feed content from URL or local file."""
        if feed.format == FeedFormat.LOCAL_FILE:
            path = Path(feed.url)
            if path.exists():
                return path.read_text(encoding="utf-8", errors="replace")
            return None

        if self.offline_mode:
            return self._load_from_cache(feed)

        try:
            import httpx
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                resp = await client.get(feed.url)
                resp.raise_for_status()
                return resp.text
        except ImportError:
            # Fall back to stdlib urllib in environments without httpx
            import urllib.request
            try:
                with urllib.request.urlopen(feed.url, timeout=30) as r:
                    return r.read().decode("utf-8", errors="replace")
            except Exception:
                return self._load_from_cache(feed)
        except Exception as e:
            log.warning("threat_intel.fetch_failed", feed=feed.name, error=str(e))
            return self._load_from_cache(feed)

    def _load_from_cache(self, feed: FeedConfig) -> Optional[str]:
        cache_path = self.cache_dir / f"{feed.name}.cache"
        if cache_path.exists():
            log.info("threat_intel.using_cache", feed=feed.name)
            return cache_path.read_text(encoding="utf-8", errors="replace")
        return None

    async def _load_all_from_cache(self) -> None:
        for feed in self.feeds:
            if not feed.enabled:
                continue
            text = self._load_from_cache(feed)
            if text:
                entries = self._parse_feed(feed, text)
                for ip, entry in entries:
                    self._block_set.add(ip, entry)
        log.info("threat_intel.cache_loaded", iocs=self.total_iocs)

    def _parse_feed(self, feed: FeedConfig, text: str) -> List[Tuple[str, ThreatEntry]]:
        if feed.format == FeedFormat.PLAIN_IP:
            return _parse_plain_ip(text, feed.name)
        elif feed.format == FeedFormat.FEODO:
            return _parse_feodo_json(text, feed.name)
        elif feed.format == FeedFormat.CSV:
            return _parse_csv_ip(text, feed.name, feed.ip_column)
        elif feed.format == FeedFormat.JSON_ARRAY:
            return _parse_json_array(text, feed.name)
        elif feed.format == FeedFormat.LOCAL_FILE:
            # Auto-detect format for local files
            if text.strip().startswith("{") or text.strip().startswith("["):
                try:
                    data = json.loads(text)
                    if isinstance(data, list) and data and isinstance(data[0], dict):
                        return _parse_feodo_json(text, feed.name)
                    return _parse_json_array(text, feed.name)
                except json.JSONDecodeError:
                    pass
            return _parse_plain_ip(text, feed.name)
        return []

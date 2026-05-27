"""
proxy/proxy_server.py
----------------------
mitmproxy addon that intercepts HTTPS traffic, extracts payloads,
sends them to the WAF engine for classification, and blocks
malicious requests in active mode.

Usage (requires mitmproxy installed)
-------------------------------------
# Start as reverse proxy
mitmdump -s proxy/proxy_server.py \
  --mode reverse:http://localhost:3000 \
  --listen-port 8443 \
  --ssl-insecure

# Or run our built-in HTTP proxy wrapper
python proxy/proxy_server.py --target http://localhost:3000 --port 8443
"""

from __future__ import annotations

import asyncio
import json
import urllib.parse
from typing import Optional

import httpx
import yaml

# mitmproxy imports (available when running inside mitmdump/mitmproxy)
try:
    from mitmproxy import http as mhttp
    from mitmproxy.http import HTTPFlow
    MITMPROXY_AVAILABLE = True
except ImportError:
    MITMPROXY_AVAILABLE = False


# ---------------------------------------------------------------------------
# Configuration loader
# ---------------------------------------------------------------------------

def _load_config(path: str = "./config.yaml") -> dict:
    try:
        with open(path) as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        return {}


_CFG = _load_config()
_ENGINE_URL = _CFG.get("proxy", {}).get("engine_url", "http://localhost:8000")
_MODE = _CFG.get("waf", {}).get("mode", "shadow")
_THRESHOLD = _CFG.get("waf", {}).get("block_threshold", 0.85)


# ---------------------------------------------------------------------------
# Payload extraction
# ---------------------------------------------------------------------------

def _extract_payload(flow: "HTTPFlow") -> str:
    """
    Extract a meaningful classification payload from an HTTP flow.
    Combines: method, path, query string, and body.
    """
    req = flow.request
    parts = [f"{req.method} {req.path}"]

    # Query string
    if req.query_string:
        try:
            decoded_qs = urllib.parse.unquote_plus(req.query_string.decode())
            parts.append(decoded_qs)
        except Exception:
            parts.append(req.query_string.decode(errors="replace"))

    # Request body
    if req.content:
        try:
            body_text = req.content.decode("utf-8", errors="replace")
            parts.append(body_text[:2048])
        except Exception:
            pass

    # Key headers of interest
    for header in ["User-Agent", "Referer", "X-Forwarded-For", "Cookie"]:
        val = req.headers.get(header)
        if val:
            parts.append(f"{header}: {val[:256]}")

    return " | ".join(parts)


# ---------------------------------------------------------------------------
# mitmproxy addon class
# ---------------------------------------------------------------------------

if MITMPROXY_AVAILABLE:

    class WafAddon:
        """
        mitmproxy addon that classifies every HTTP request through the WAF engine.
        In active mode, malicious requests receive a 403 response.
        In shadow mode, they are forwarded but logged.
        """

        def __init__(self):
            self._client = None

        def _get_client(self) -> httpx.Client:
            if self._client is None:
                self._client = httpx.Client(timeout=2.0)
            return self._client

        def request(self, flow: HTTPFlow) -> None:
            """Called for every intercepted HTTP request."""
            payload = _extract_payload(flow)
            client_ip = flow.client_conn.peername[0] if flow.client_conn.peername else ""

            try:
                resp = self._get_client().post(
                    f"{_ENGINE_URL}/inspect",
                    json={
                        "payload": payload,
                        "client_ip": client_ip,
                        "method": flow.request.method,
                        "path": flow.request.path,
                    },
                )
                decision = resp.json()
            except Exception as e:
                # Engine unreachable — fail open (allow traffic)
                print(f"[WAF] Engine unreachable: {e} — failing open")
                return

            label = decision.get("label", "UNKNOWN")
            confidence = decision.get("confidence", 0.0)
            is_malicious = decision.get("is_malicious", False)

            should_block = is_malicious and confidence >= _THRESHOLD

            if should_block and _MODE == "active":
                # Return a 403 immediately without forwarding
                flow.response = mhttp.Response.make(
                    403,
                    json.dumps({
                        "error": "Forbidden",
                        "reason": "Request blocked by TransformerWAF",
                        "label": label,
                        "confidence": round(confidence, 3),
                    }).encode(),
                    {"Content-Type": "application/json", "X-WAF": "TransformerWAF/1.0"},
                )
            elif should_block and _MODE == "shadow":
                # Add a header so you can see what shadow mode would have blocked
                flow.request.headers["X-WAF-Shadow-Block"] = f"{label}:{confidence:.3f}"

            # Always add classification info header (useful for debugging)
            flow.request.headers["X-WAF-Label"] = label
            flow.request.headers["X-WAF-Confidence"] = str(round(confidence, 3))

        def response(self, flow: HTTPFlow) -> None:
            """
            Optionally inspect server RESPONSES for exfiltration / C2 detection.
            Currently just adds a response header with WAF mode.
            """
            if flow.response:
                flow.response.headers["X-Protected-By"] = "TransformerWAF/1.0"

    addons = [WafAddon()]


# ---------------------------------------------------------------------------
# Standalone fallback (when mitmproxy is not available)
# ---------------------------------------------------------------------------

else:
    # Pure Python HTTPS-capable reverse proxy using httpx + asyncio
    # Simpler than mitmproxy but sufficient for HTTP (no TLS inspection)
    import sys

    async def _handle_request(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            data = await asyncio.wait_for(reader.read(65536), timeout=5.0)
            request_text = data.decode("utf-8", errors="replace")

            # Parse first line
            first_line = request_text.split("\r\n")[0]
            parts = first_line.split(" ")
            method = parts[0] if parts else "GET"
            path = parts[1] if len(parts) > 1 else "/"

            # Classify via WAF engine
            try:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    resp = await client.post(
                        f"{_ENGINE_URL}/inspect",
                        json={"payload": request_text[:4096], "method": method, "path": path},
                    )
                    decision = resp.json()
            except Exception:
                decision = {"decision": "ALLOWED", "label": "UNKNOWN", "confidence": 0}

            should_block = (
                decision.get("is_malicious")
                and decision.get("confidence", 0) >= _THRESHOLD
                and _MODE == "active"
            )

            if should_block:
                response = (
                    "HTTP/1.1 403 Forbidden\r\n"
                    "Content-Type: application/json\r\n"
                    "X-WAF: TransformerWAF/1.0\r\n\r\n"
                    '{"error":"Blocked by TransformerWAF"}'
                )
                writer.write(response.encode())
            else:
                # Forward to target
                target_host = _CFG.get("proxy", {}).get("target_host", "localhost")
                target_port = _CFG.get("proxy", {}).get("target_port", 3000)
                try:
                    tr, tw = await asyncio.open_connection(target_host, target_port)
                    tw.write(data)
                    await tw.drain()
                    resp_data = await asyncio.wait_for(tr.read(65536), timeout=10.0)
                    writer.write(resp_data)
                    tw.close()
                except Exception as e:
                    writer.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")

            await writer.drain()
        except Exception as e:
            pass
        finally:
            writer.close()

    async def _run_proxy(host: str, port: int) -> None:
        server = await asyncio.start_server(_handle_request, host, port)
        print(f"[WAF Proxy] Listening on {host}:{port} → {_ENGINE_URL}")
        async with server:
            await server.serve_forever()

    if __name__ == "__main__":
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--host", default="0.0.0.0")
        parser.add_argument("--port", type=int, default=8080)
        args = parser.parse_args()
        asyncio.run(_run_proxy(args.host, args.port))

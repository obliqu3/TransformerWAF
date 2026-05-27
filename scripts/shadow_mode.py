"""
scripts/shadow_mode.py
-----------------------
Runs the WAF in Shadow Mode: proxies live traffic to a target server,
runs all requests through the AI engine, but NEVER blocks anything.
All decisions are logged so you can audit false positives before going live.

Usage
-----
python scripts/shadow_mode.py --target http://localhost:3000
python scripts/shadow_mode.py --target http://myapp.internal --port 8080 --verbose

Architecture
------------
Client → [Shadow Proxy :8080] → [AI Engine :8000] (classify, log)
                              ↓
                   [Target Server :3000] (always forwarded)
"""

from __future__ import annotations

import asyncio
import json
import time
import signal
import sys
from collections import defaultdict
from datetime import datetime

import httpx
import typer
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import Response
import uvicorn
from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.panel import Panel

console = Console()
app_cli = typer.Typer()

# ---------------------------------------------------------------------------
# Shadow proxy FastAPI app
# ---------------------------------------------------------------------------

shadow_app = FastAPI(title="TransformerWAF Shadow Proxy")

# Runtime stats (updated as requests flow through)
_stats = {
    "total": 0,
    "would_block": 0,
    "benign": 0,
    "by_label": defaultdict(int),
    "start_time": time.time(),
    "recent": [],           # last 20 decisions
}

_config: dict = {}
_engine_url: str = "http://localhost:8000"
_target_url: str = "http://localhost:3000"
_verbose: bool = False


@shadow_app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"])
async def shadow_handler(request: Request, path: str):
    """Intercept every request, classify it, then forward it regardless."""
    body = await request.body()
    payload = _build_payload_string(request, body)
    client_ip = request.client.host if request.client else ""

    # ---- Classify via AI engine ----
    decision_data = await _classify(payload, client_ip, request.method, f"/{path}")

    # ---- Update stats ----
    _stats["total"] += 1
    label = decision_data.get("label", "UNKNOWN")
    _stats["by_label"][label] += 1

    if decision_data.get("is_malicious") and decision_data.get("confidence", 0) >= 0.85:
        _stats["would_block"] += 1
        action = "🚫 WOULD BLOCK"
    else:
        _stats["benign"] += 1
        action = "✅ ALLOWED"

    _stats["recent"].append({
        "ts": datetime.now().strftime("%H:%M:%S"),
        "method": request.method,
        "path": f"/{path}",
        "label": label,
        "confidence": round(decision_data.get("confidence", 0), 3),
        "action": action,
    })
    _stats["recent"] = _stats["recent"][-20:]

    if _verbose:
        console.print(
            f"[dim]{datetime.now().strftime('%H:%M:%S')}[/dim] "
            f"[cyan]{request.method}[/cyan] /{path} → "
            f"[{'red' if 'BLOCK' in action else 'green'}]{label}[/] "
            f"({decision_data.get('confidence', 0):.2%})"
        )

    # ---- Always forward to target ----
    return await _forward(request, path, body)


async def _classify(payload: str, client_ip: str, method: str, path: str) -> dict:
    """Call the WAF AI engine."""
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.post(
                f"{_engine_url}/inspect",
                json={
                    "payload": payload[:4096],   # truncate very large bodies
                    "client_ip": client_ip,
                    "method": method,
                    "path": path,
                },
            )
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        pass
    return {"label": "UNKNOWN", "confidence": 0.0, "is_malicious": False}


async def _forward(request: Request, path: str, body: bytes) -> Response:
    """Forward the request to the target server and return its response."""
    target = f"{_target_url}/{path}"
    if request.url.query:
        target += f"?{request.url.query}"

    headers = dict(request.headers)
    headers.pop("host", None)

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.request(
                method=request.method,
                url=target,
                headers=headers,
                content=body,
                follow_redirects=True,
            )
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                headers=dict(resp.headers),
                media_type=resp.headers.get("content-type"),
            )
    except httpx.ConnectError:
        return Response(
            content=b"Shadow proxy: target server unreachable",
            status_code=502,
        )


def _build_payload_string(request: Request, body: bytes) -> str:
    """Combine URL + headers + body into a single classification payload."""
    parts = [
        f"{request.method} {request.url.path}",
    ]
    if request.url.query:
        parts.append(f"?{request.url.query}")
    if body:
        try:
            parts.append(body.decode("utf-8", errors="replace")[:2048])
        except Exception:
            pass
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Rich live stats dashboard (terminal)
# ---------------------------------------------------------------------------

def _render_stats() -> Panel:
    elapsed = time.time() - _stats["start_time"]
    rps = _stats["total"] / max(elapsed, 1)

    table = Table(show_header=True, header_style="bold magenta", box=None)
    table.add_column("Metric", style="dim", width=22)
    table.add_column("Value", justify="right")

    table.add_row("Total Requests", str(_stats["total"]))
    table.add_row("Would Block", f"[red]{_stats['would_block']}[/red]")
    table.add_row("Allowed", f"[green]{_stats['benign']}[/green]")
    table.add_row("Req/sec", f"{rps:.1f}")
    table.add_row("Uptime", f"{int(elapsed)}s")
    table.add_row("", "")

    for label, count in sorted(_stats["by_label"].items(), key=lambda x: -x[1]):
        color = "red" if label not in ("BENIGN", "UNKNOWN") else "green"
        table.add_row(f"  {label}", f"[{color}]{count}[/{color}]")

    recent_table = Table(show_header=True, header_style="bold blue", box=None)
    recent_table.add_column("Time", width=8)
    recent_table.add_column("Method", width=7)
    recent_table.add_column("Path", width=30)
    recent_table.add_column("Label", width=10)
    recent_table.add_column("Conf.", width=6)
    recent_table.add_column("Action", width=15)

    for entry in reversed(_stats["recent"][-10:]):
        color = "red" if "BLOCK" in entry["action"] else "green"
        recent_table.add_row(
            entry["ts"], entry["method"], entry["path"][:29],
            f"[{color}]{entry['label']}[/{color}]",
            str(entry["confidence"]),
            entry["action"],
        )

    from rich.columns import Columns
    from rich.text import Text

    content = Columns([table, recent_table])
    return Panel(
        content,
        title="[bold cyan]🛡️ TransformerWAF — Shadow Mode[/bold cyan]",
        subtitle=f"[dim]Engine: {_engine_url} → Target: {_target_url}[/dim]",
        border_style="cyan",
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

@app_cli.command()
def run(
    target: str = typer.Option("http://localhost:3000", help="Target server URL"),
    engine: str = typer.Option("http://localhost:8000", help="WAF engine URL"),
    port: int = typer.Option(8080, help="Port for the shadow proxy to listen on"),
    host: str = typer.Option("0.0.0.0", help="Host for the shadow proxy"),
    config: str = typer.Option("./config.yaml", help="Config file path"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Print each request"),
    no_dashboard: bool = typer.Option(False, help="Disable live terminal dashboard"),
) -> None:
    """Run TransformerWAF in Shadow Mode — classify traffic but never block."""
    global _engine_url, _target_url, _config, _verbose

    _engine_url = engine
    _target_url = target
    _verbose = verbose

    try:
        with open(config) as f:
            _config = yaml.safe_load(f)
    except FileNotFoundError:
        _config = {}

    console.print(Panel(
        f"[bold green]Shadow Mode Active[/bold green]\n\n"
        f"Proxy listening on [cyan]:{port}[/cyan]\n"
        f"Forwarding to [cyan]{target}[/cyan]\n"
        f"AI Engine at [cyan]{engine}[/cyan]\n\n"
        f"All traffic is [bold]forwarded normally[/bold].\n"
        f"Blocks are [bold]logged only[/bold] — nothing is dropped.",
        title="🛡️ TransformerWAF",
        border_style="green",
    ))

    config_obj = uvicorn.Config(
        shadow_app,
        host=host,
        port=port,
        log_level="error",
    )
    server = uvicorn.Server(config_obj)
    server.run()


if __name__ == "__main__":
    app_cli()

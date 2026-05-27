"""
scripts/waf_cli.py
-------------------
Unified command-line interface for TransformerWAF.

Usage
-----
  python scripts/waf_cli.py inspect "' OR 1=1--"
  python scripts/waf_cli.py inspect --file data/sample_payloads.txt
  python scripts/waf_cli.py status
  python scripts/waf_cli.py mode shadow
  python scripts/waf_cli.py mode active
  python scripts/waf_cli.py blocklist add 1.2.3.4
  python scripts/waf_cli.py blocklist remove 1.2.3.4
  python scripts/waf_cli.py logs tail
  python scripts/waf_cli.py logs stats
  python scripts/waf_cli.py outbound-scan --response-file response.bin
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.live import Live
from rich.text import Text

# Project root on path
sys.path.insert(0, str(Path(__file__).parent.parent))

console = Console()
app = typer.Typer(
    name="waf",
    help="TransformerWAF — AI-powered Web Application Firewall CLI",
    add_completion=False,
    rich_markup_mode="rich",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_config(path: str) -> dict:
    try:
        with open(path) as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        return {}


def _get_client(engine_url: str):
    from waf_engine.client import WafClient
    return WafClient(base_url=engine_url)


def _label_color(label: str) -> str:
    return {
        "BENIGN": "green",
        "SQLI":   "red",
        "XSS":    "bright_red",
        "LFI":    "magenta",
        "CMDI":   "yellow",
        "ANOMALY":"bright_red",
    }.get(label, "white")


def _decision_color(decision: str) -> str:
    if decision == "ALLOWED":
        return "green"
    if "SHADOW" in decision:
        return "yellow"
    return "red"


# ---------------------------------------------------------------------------
# inspect command
# ---------------------------------------------------------------------------



@app.command("inspect")
def inspect_cmd(
    payload: str = typer.Argument(None, help="Payload string to classify"),
    file: Path = typer.Option(None, "--file", "-f", help="File of payloads (one per line)"),
    engine: str = typer.Option("http://localhost:8000", "--engine", "-e"),
    config: str = typer.Option("./config.yaml", "--config", "-c"),
    client_ip: str = typer.Option("", "--ip", help="Client IP for blocklist checks"),
    method: str = typer.Option("GET", "--method", "-m"),
    path: str = typer.Option("/", "--path", "-p"),
    json_out: bool = typer.Option(False, "--json", help="Output raw JSON"),
    show_scores: bool = typer.Option(False, "--scores", "-s", help="Show per-class probabilities"),
) -> None:
    """[bold cyan]Classify[/bold cyan] one or many HTTP payloads via the WAF engine."""

    from waf_engine.client import WafClient, WafClientError

    # Collect payloads
    payloads = []
    if payload:
        payloads.append(payload)
    if file:
        if not file.exists():
            console.print(f"[red]File not found: {file}[/red]")
            raise typer.Exit(1)
        lines = file.read_text().splitlines()
        payloads.extend(l.strip() for l in lines if l.strip() and not l.startswith("#"))

    if not payloads:
        console.print("[red]Provide a payload argument or --file[/red]")
        raise typer.Exit(1)

    with WafClient(base_url=engine) as client:
        # Check engine health first
        try:
            h = client.health()
            if not h.get("model_loaded"):
                console.print("[yellow]⚠ Engine model not yet loaded — results may be degraded[/yellow]")
        except Exception:
            console.print(f"[red]⚠ Cannot reach engine at {engine} — is it running?[/red]")
            raise typer.Exit(1)

        if len(payloads) == 1:
            _inspect_single(client, payloads[0], client_ip, method, path, json_out, show_scores)
        else:
            _inspect_batch(client, payloads, json_out)


def _inspect_single(client, payload, client_ip, method, path, json_out, show_scores):
    from waf_engine.client import WafClientError
    try:
        result = client.inspect(payload, client_ip=client_ip, method=method, path=path)
    except WafClientError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)

    if json_out:
        console.print_json(json.dumps({
            "decision": result.decision,
            "label": result.label,
            "confidence": result.confidence,
            "is_malicious": result.is_malicious,
            "scores": result.scores,
            "source": result.source,
            "inference_ms": result.inference_ms,
            "threat_level": result.threat_level,
        }))
        return

    lc = _label_color(result.label)
    dc = _decision_color(result.decision)
    icon = "🚫" if result.blocked else "✅"

    content = (
        f"[bold]Payload:[/bold]    {payload[:180]}\n\n"
        f"[bold]Decision:[/bold]   [{dc}]{result.decision}[/{dc}]    "
        f"([dim]{result.threat_level}[/dim])\n"
        f"[bold]Label:[/bold]      [{lc}]{result.label}[/{lc}]\n"
        f"[bold]Confidence:[/bold] {result.confidence:.1%}\n"
        f"[bold]Source:[/bold]     {result.source}\n"
        f"[bold]Latency:[/bold]    {result.inference_ms:.0f}ms"
    )
    if result.reason:
        content += f"\n[bold]Reason:[/bold]     {result.reason}"

    console.print(Panel(content, title=f"{icon} WAF Classification", border_style=dc))

    if show_scores and result.scores:
        table = Table(title="Class Probabilities", box=None, padding=(0, 2))
        table.add_column("Label", style="bold")
        table.add_column("Score", justify="right")
        table.add_column("Bar")
        for label, score in sorted(result.scores.items(), key=lambda x: -x[1]):
            bar_len = int(score * 25)
            bar = "█" * bar_len + "░" * (25 - bar_len)
            color = _label_color(label)
            table.add_row(
                f"[{color}]{label}[/{color}]",
                f"{score:.4f}",
                f"[{color}]{bar}[/{color}]",
            )
        console.print(table)


def _inspect_batch(client, payloads, json_out):
    from waf_engine.client import WafClientError

    table = Table(title=f"Batch Results ({len(payloads)} payloads)")
    table.add_column("#",          width=4,  justify="right", style="dim")
    table.add_column("Payload",    max_width=55)
    table.add_column("Label",      width=10)
    table.add_column("Confidence", width=11, justify="right")
    table.add_column("Decision",   width=14)
    table.add_column("ms",         width=5,  justify="right", style="dim")

    results = []
    with console.status(f"Classifying {len(payloads)} payloads..."):
        batch = [{"payload": p} for p in payloads]
        try:
            results = client.inspect_batch(batch)
        except WafClientError as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1)

    blocks = 0
    for i, (payload, result) in enumerate(zip(payloads, results), 1):
        if result.blocked:
            blocks += 1
        lc = _label_color(result.label)
        dc = _decision_color(result.decision)
        table.add_row(
            str(i),
            payload[:54],
            f"[{lc}]{result.label}[/{lc}]",
            f"{result.confidence:.1%}",
            f"[{dc}]{result.decision}[/{dc}]",
            f"{result.inference_ms:.0f}",
        )

    console.print(table)
    br = f"{blocks}/{len(payloads)}"
    color = "red" if blocks else "green"
    console.print(f"\n[{color}]{br}[/{color}] payloads would be blocked")

    if json_out:
        out = [{"payload": p, "label": r.label, "decision": r.decision,
                "confidence": r.confidence} for p, r in zip(payloads, results)]
        console.print_json(json.dumps(out))


# ---------------------------------------------------------------------------
# status command
# ---------------------------------------------------------------------------

@app.command("status")
def status_cmd(
    engine: str = typer.Option("http://localhost:8000", "--engine", "-e"),
    watch: bool = typer.Option(False, "--watch", "-w", help="Refresh every 2 seconds"),
) -> None:
    """Show WAF engine [bold cyan]runtime status[/bold cyan]."""
    from waf_engine.client import WafClient, WafClientError

    def _render(client) -> Panel:
        try:
            s = client.status()
            mode_color = "yellow" if s.mode == "shadow" else "red"
            model_color = "green" if s.model_loaded else "red"
            content = (
                f"[bold]Status:[/bold]        {s.status.upper()}\n"
                f"[bold]Mode:[/bold]          [{mode_color}]{s.mode.upper()}[/{mode_color}]\n"
                f"[bold]Model:[/bold]         [{model_color}]{'✅ Loaded' if s.model_loaded else '❌ Not loaded'}[/{model_color}]\n"
                f"[bold]Base Model:[/bold]    {s.base_model}\n"
                f"[bold]Model Path:[/bold]    {s.model_path}\n"
                f"[bold]Block Threshold:[/bold] {s.block_threshold:.0%}\n"
                f"[bold]Fast Filter:[/bold]  {'✅ Enabled' if s.fast_filter_enabled else '⚠ Disabled'}\n"
                f"[bold]Uptime:[/bold]        {s.uptime_human}"
            )
            return Panel(content, title="🛡️  TransformerWAF Engine Status", border_style="cyan")
        except WafClientError:
            return Panel(
                f"[red]Cannot connect to engine at {engine}[/red]\n"
                "[dim]Start with: uvicorn waf_engine.main:app --port 8000[/dim]",
                title="Engine Status",
                border_style="red",
            )

    with WafClient(base_url=engine) as client:
        if not watch:
            console.print(_render(client))
        else:
            with Live(refresh_per_second=0.5) as live:
                while True:
                    live.update(_render(client))
                    time.sleep(2)


# ---------------------------------------------------------------------------
# mode command
# ---------------------------------------------------------------------------

@app.command("mode")
def mode_cmd(
    new_mode: str = typer.Argument(..., help="'shadow' or 'active'"),
    engine: str = typer.Option("http://localhost:8000", "--engine", "-e"),
) -> None:
    """Switch WAF [bold]operating mode[/bold] at runtime (no restart needed)."""
    from waf_engine.client import WafClient, WafClientError

    if new_mode not in ("shadow", "active"):
        console.print("[red]Mode must be 'shadow' or 'active'[/red]")
        raise typer.Exit(1)

    with WafClient(base_url=engine) as client:
        try:
            result = client.set_mode(new_mode)
            color = "yellow" if new_mode == "shadow" else "red"
            console.print(f"[{color}]Mode switched to: {new_mode.upper()}[/{color}]")
            if new_mode == "active":
                console.print("[dim]⚠  Active mode will BLOCK malicious requests.[/dim]")
            else:
                console.print("[dim]   Shadow mode logs decisions but does not block.[/dim]")
        except WafClientError as e:
            console.print(f"[red]Failed: {e}[/red]")
            raise typer.Exit(1)


# ---------------------------------------------------------------------------
# blocklist command
# ---------------------------------------------------------------------------

blocklist_app = typer.Typer(help="Manage the IP blocklist")
app.add_typer(blocklist_app, name="blocklist")


@blocklist_app.command("add")
def blocklist_add(
    cidr: str = typer.Argument(..., help="IP address or CIDR range"),
    engine: str = typer.Option("http://localhost:8000"),
) -> None:
    """Add an IP/CIDR to the runtime [bold red]blocklist[/bold red]."""
    from waf_engine.client import WafClient, WafClientError
    with WafClient(base_url=engine) as client:
        try:
            client.add_ip_to_blocklist(cidr)
            console.print(f"[red]✓ Blocked:[/red] {cidr}")
        except WafClientError as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1)


@blocklist_app.command("remove")
def blocklist_remove(
    cidr: str = typer.Argument(..., help="IP address or CIDR range to unblock"),
    engine: str = typer.Option("http://localhost:8000"),
) -> None:
    """Remove an IP/CIDR from the runtime blocklist."""
    from waf_engine.client import WafClient, WafClientError
    with WafClient(base_url=engine) as client:
        try:
            result = client.remove_ip_from_blocklist(cidr)
            status = result.get("status", "unknown")
            color = "green" if status == "removed" else "yellow"
            console.print(f"[{color}]{status.upper()}:[/{color}] {cidr}")
        except WafClientError as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1)


# ---------------------------------------------------------------------------
# logs command
# ---------------------------------------------------------------------------

logs_app = typer.Typer(help="View and analyse WAF logs")
app.add_typer(logs_app, name="logs")


@logs_app.command("tail")
def logs_tail(
    log_file: str = typer.Option("./logs/waf.jsonl", "--file", "-f"),
    lines: int = typer.Option(20, "--lines", "-n"),
    follow: bool = typer.Option(False, "--follow", "-F", help="Follow log in real time"),
) -> None:
    """[bold cyan]Tail[/bold cyan] the WAF JSONL threat log."""
    log_path = Path(log_file)
    if not log_path.exists():
        console.print(f"[yellow]Log file not found: {log_file}[/yellow]")
        console.print("[dim]Start the WAF engine to begin generating logs.[/dim]")
        raise typer.Exit(0)

    def _print_entry(line: str) -> None:
        try:
            entry = json.loads(line)
            decision = entry.get("decision", "")
            label = entry.get("label", "")
            dc = _decision_color(decision)
            lc = _label_color(label)
            console.print(
                f"[dim]{entry.get('ts','')[:19]}[/dim]  "
                f"[{dc}]{decision:<13}[/{dc}]  "
                f"[{lc}]{label:<12}[/{lc}]  "
                f"[cyan]{entry.get('confidence',0):.0%}[/cyan]  "
                f"[dim]{entry.get('client_ip','')}[/dim]  "
                f"{entry.get('path','')}"
            )
        except json.JSONDecodeError:
            console.print(line)

    lines_data = log_path.read_text().splitlines()
    for line in lines_data[-lines:]:
        if line.strip():
            _print_entry(line)

    if follow:
        console.print("\n[dim]Following log (Ctrl+C to stop)...[/dim]\n")
        with log_path.open() as f:
            f.seek(0, 2)  # Seek to end
            while True:
                line = f.readline()
                if line:
                    _print_entry(line)
                else:
                    time.sleep(0.25)


@logs_app.command("stats")
def logs_stats(
    log_file: str = typer.Option("./logs/waf.jsonl", "--file", "-f"),
) -> None:
    """Print [bold cyan]summary statistics[/bold cyan] from the WAF log."""
    log_path = Path(log_file)
    if not log_path.exists():
        console.print(f"[yellow]Log not found: {log_file}[/yellow]")
        raise typer.Exit(0)

    entries = []
    for line in log_path.read_text().splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            pass

    if not entries:
        console.print("[yellow]No log entries found.[/yellow]")
        raise typer.Exit(0)

    total = len(entries)
    by_decision: dict = {}
    by_label: dict = {}
    latencies = []

    for e in entries:
        d = e.get("decision", "UNKNOWN")
        l = e.get("label", "UNKNOWN")
        by_decision[d] = by_decision.get(d, 0) + 1
        by_label[l] = by_label.get(l, 0) + 1
        if e.get("inference_ms"):
            latencies.append(e["inference_ms"])

    avg_lat = sum(latencies) / len(latencies) if latencies else 0
    top_ips: dict = {}
    for e in entries:
        ip = e.get("client_ip", "")
        if ip:
            top_ips[ip] = top_ips.get(ip, 0) + 1

    table = Table(title=f"WAF Log Statistics ({total} entries)", show_header=True)
    table.add_column("Metric", style="bold dim")
    table.add_column("Value")

    table.add_row("Total Entries", str(total))
    table.add_row("Avg Latency", f"{avg_lat:.1f}ms")
    table.add_row("", "")

    for decision, count in sorted(by_decision.items(), key=lambda x: -x[1]):
        color = _decision_color(decision)
        pct = count / total * 100
        table.add_row(f"  {decision}", f"[{color}]{count} ({pct:.1f}%)[/{color}]")

    table.add_row("", "")
    for label, count in sorted(by_label.items(), key=lambda x: -x[1]):
        color = _label_color(label)
        pct = count / total * 100
        table.add_row(f"  {label}", f"[{color}]{count} ({pct:.1f}%)[/{color}]")

    console.print(table)

    if top_ips:
        ip_table = Table(title="Top 10 Client IPs")
        ip_table.add_column("IP Address")
        ip_table.add_column("Requests", justify="right")
        for ip, count in sorted(top_ips.items(), key=lambda x: -x[1])[:10]:
            ip_table.add_row(ip, str(count))
        console.print(ip_table)


# ---------------------------------------------------------------------------
# outbound-scan command
# ---------------------------------------------------------------------------

@app.command("outbound-scan")
def outbound_scan(
    response_file: Path = typer.Option(None, "--response-file", "-r",
                                        help="Raw HTTP response binary file"),
    body: str = typer.Option(None, "--body", "-b", help="Response body text to scan"),
    status_code: int = typer.Option(200, "--status", "-s"),
    path: str = typer.Option("/", "--path", "-p"),
    config: str = typer.Option("./config.yaml"),
) -> None:
    """Scan a server [bold cyan]response[/bold cyan] for C2 / exfiltration / leakage patterns."""
    from waf_engine.outbound_detector import OutboundDetector

    cfg = _load_config(config)
    detector = OutboundDetector.from_config(cfg)

    if response_file and response_file.exists():
        body_bytes = response_file.read_bytes()
    elif body:
        body_bytes = body.encode()
    else:
        console.print("[red]Provide --response-file or --body[/red]")
        raise typer.Exit(1)

    decision = detector.analyse(
        response_headers={},
        response_body=body_bytes,
        status_code=status_code,
        request_path=path,
    )

    if not decision.threats:
        console.print(Panel(
            f"[green]✅ No outbound threats detected[/green]\n"
            f"Response size: {decision.response_size} bytes\n"
            f"Analysis time: {decision.analysis_ms:.1f}ms",
            title="Outbound Scan",
            border_style="green",
        ))
    else:
        table = Table(title=f"⚠ {len(decision.threats)} Outbound Threat(s) Detected")
        table.add_column("Type", width=16)
        table.add_column("Sub-type", width=26)
        table.add_column("Severity", width=10)
        table.add_column("Description")
        table.add_column("Evidence", max_width=40)

        for t in decision.threats:
            sev_color = {"CRITICAL":"red","HIGH":"bright_red","MEDIUM":"yellow","LOW":"dim"}.get(t.severity,"white")
            table.add_row(
                t.threat_type,
                t.sub_type,
                f"[{sev_color}]{t.severity}[/{sev_color}]",
                t.description[:80],
                t.evidence[:40],
            )
        console.print(table)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app()

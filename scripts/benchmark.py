"""
scripts/benchmark.py
---------------------
Performance benchmark suite for the TransformerWAF pipeline.

Measures:
  - Fast-filter throughput (regex pattern matching)
  - Rate-limiter throughput (token bucket + sliding window)
  - Preprocessor throughput (decode + normalise)
  - AI engine inference latency (requires running engine)
  - End-to-end pipeline throughput

Usage
-----
  python scripts/benchmark.py                     # all benchmarks
  python scripts/benchmark.py --component filter  # single component
  python scripts/benchmark.py --requests 5000     # custom load
  python scripts/benchmark.py --engine-url http://localhost:8000  # live engine
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time
import types
from pathlib import Path
from typing import Callable, List, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

sys.path.insert(0, str(Path(__file__).parent.parent))

# Stub structlog so benchmark works without full install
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

console = Console()
app = typer.Typer(name="benchmark", add_completion=False)


# ---------------------------------------------------------------------------
# Payload corpus
# ---------------------------------------------------------------------------

BENIGN_PAYLOADS = [
    "GET /search?q=python+tutorial HTTP/1.1",
    "POST /api/login HTTP/1.1\r\n\r\nusername=alice&password=hunter2",
    "GET /products?category=books&sort=price&page=2 HTTP/1.1",
    "GET /user/profile/42 HTTP/1.1",
    "POST /checkout HTTP/1.1\r\n\r\ncart_id=99&promo=SAVE10",
    "GET /api/v2/items?filter=active&limit=20 HTTP/1.1",
    "GET /static/img/logo.png HTTP/1.1",
    "GET /health HTTP/1.1",
]

ATTACK_PAYLOADS = [
    "' OR '1'='1",
    "1; DROP TABLE users--",
    "' UNION SELECT username,password FROM users--",
    "<script>alert(document.cookie)</script>",
    "<img src=x onerror=alert(1)>",
    "../../etc/passwd",
    "php://filter/convert.base64-encode/resource=index.php",
    "; cat /etc/passwd",
    "$(id)",
    "`whoami`",
    "{{7*7}}",
    "${7*7}",
    "%27%20OR%20%271%27%3D%271",          # URL-encoded SQLi
    "&#x27;&#x20;OR&#x20;&#x27;1&#x27;=&#x27;1&#x27;",  # HTML-encoded SQLi
    "UNION%20SELECT%20NULL%2CNULL%2CNULL--",
]

ALL_PAYLOADS = BENIGN_PAYLOADS * 3 + ATTACK_PAYLOADS * 2  # ~54 payloads


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def _run_benchmark(
    name: str,
    fn: Callable,
    payloads: List[str],
    n: int,
    warmup: int = 50,
) -> dict:
    """
    Run `fn(payload)` for `n` iterations and collect latency statistics.
    Returns a dict of timing metrics (all in milliseconds).
    """
    # Warmup
    for i in range(warmup):
        fn(payloads[i % len(payloads)])

    latencies: List[float] = []
    start_wall = time.perf_counter()

    for i in range(n):
        payload = payloads[i % len(payloads)]
        t0 = time.perf_counter()
        fn(payload)
        latencies.append((time.perf_counter() - t0) * 1000)

    wall_ms = (time.perf_counter() - start_wall) * 1000
    rps = n / (wall_ms / 1000)

    return {
        "name":       name,
        "n":          n,
        "total_ms":   round(wall_ms, 1),
        "rps":        round(rps, 0),
        "p50_ms":     round(statistics.median(latencies), 4),
        "p95_ms":     round(statistics.quantiles(latencies, n=20)[18], 4),  # 95th
        "p99_ms":     round(statistics.quantiles(latencies, n=100)[98], 4),
        "min_ms":     round(min(latencies), 4),
        "max_ms":     round(max(latencies), 4),
        "mean_ms":    round(statistics.mean(latencies), 4),
        "stdev_ms":   round(statistics.stdev(latencies) if len(latencies) > 1 else 0, 4),
    }


async def _run_async_benchmark(
    name: str,
    fn,          # async callable
    payloads: List[str],
    n: int,
    concurrency: int = 10,
) -> dict:
    """Run async benchmark with concurrent tasks."""
    sem = asyncio.Semaphore(concurrency)
    latencies: List[float] = []

    async def timed_call(payload: str):
        async with sem:
            t0 = time.perf_counter()
            await fn(payload)
            latencies.append((time.perf_counter() - t0) * 1000)

    start = time.perf_counter()
    tasks = [timed_call(payloads[i % len(payloads)]) for i in range(n)]
    await asyncio.gather(*tasks)
    wall_ms = (time.perf_counter() - start) * 1000

    return {
        "name":     name,
        "n":        n,
        "total_ms": round(wall_ms, 1),
        "rps":      round(n / (wall_ms / 1000), 0),
        "p50_ms":   round(statistics.median(latencies), 4),
        "p95_ms":   round(statistics.quantiles(latencies, n=20)[18], 4),
        "p99_ms":   round(statistics.quantiles(latencies, n=100)[98], 4),
        "mean_ms":  round(statistics.mean(latencies), 4),
    }


# ---------------------------------------------------------------------------
# Individual benchmarks
# ---------------------------------------------------------------------------

def bench_fast_filter(n: int) -> dict:
    from waf_engine.fast_filter import FastFilter
    f = FastFilter(enabled=True)
    return _run_benchmark("FastFilter.check()", f.check, ALL_PAYLOADS, n)


def bench_rate_limiter(n: int) -> dict:
    from waf_engine.rate_limiter import RateLimiter, TokenBucketLimiter, SlidingWindowLimiter
    rl = RateLimiter(
        token_bucket=TokenBucketLimiter(capacity=1e9, refill_rate=1e9),  # never limit
        sliding_window=SlidingWindowLimiter(max_requests=int(1e9), window_seconds=60),
    )
    ips = [f"10.0.{i//256}.{i%256}" for i in range(100)]

    def fn(payload: str):
        ip = ips[hash(payload) % len(ips)]
        rl.check(ip)

    return _run_benchmark("RateLimiter.check()", fn, ALL_PAYLOADS, n)


def bench_preprocessor(n: int) -> dict:
    from waf_engine.preprocessor import PayloadPreprocessor
    pp = PayloadPreprocessor()
    return _run_benchmark("Preprocessor.process()", pp.process, ALL_PAYLOADS, n)


def bench_threat_intel(n: int) -> dict:
    import tempfile
    from waf_engine.threat_intel import ThreatIntelManager

    with tempfile.TemporaryDirectory() as tmp:
        mgr = ThreatIntelManager(feeds=[], cache_dir=tmp)
        # Seed with 10,000 IPs for realistic lookup cost
        for i in range(10000):
            from waf_engine.threat_intel import ThreatEntry
            ip = f"1.{i//65536 % 256}.{i//256 % 256}.{i%256}"
            mgr._block_set.add(ip, ThreatEntry(ip=ip, feed_name="bench"))

        # Mix of hit/miss IPs
        check_ips = [f"1.{i//256 % 256}.{i%256}.1" for i in range(200)]

        def fn(payload: str):
            ip = check_ips[hash(payload) % len(check_ips)]
            mgr.check_ip(ip)

        return _run_benchmark("ThreatIntel.check_ip()", fn, ALL_PAYLOADS, n)


def bench_pipeline(n: int) -> dict:
    """Full pipeline: rate limiter → fast filter → preprocessor (no AI)."""
    from waf_engine.fast_filter import FastFilter
    from waf_engine.rate_limiter import RateLimiter, TokenBucketLimiter, SlidingWindowLimiter
    from waf_engine.preprocessor import PayloadPreprocessor

    ff = FastFilter(enabled=True)
    rl = RateLimiter(
        token_bucket=TokenBucketLimiter(capacity=1e9, refill_rate=1e9),
        sliding_window=SlidingWindowLimiter(max_requests=int(1e9), window_seconds=60),
    )
    pp = PayloadPreprocessor()

    def fn(payload: str):
        rl.check("127.0.0.1")
        pre = pp.process(payload)
        ff.check(pre.canonical, client_ip="127.0.0.1")

    return _run_benchmark("Full pipeline (no AI)", fn, ALL_PAYLOADS, n)


async def bench_engine_live(engine_url: str, n: int, concurrency: int) -> Optional[dict]:
    """Benchmark the live AI engine via HTTP."""
    try:
        import httpx
    except ImportError:
        console.print("[yellow]httpx not installed — skipping live engine benchmark[/yellow]")
        return None

    async def call(payload: str):
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(
                f"{engine_url}/inspect",
                json={"payload": payload, "client_ip": "127.0.0.1", "method": "GET", "path": "/bench"},
            )

    # Warmup
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{engine_url}/health")
            if r.status_code != 200:
                return None
    except Exception as e:
        console.print(f"[yellow]Engine not reachable at {engine_url}: {e}[/yellow]")
        return None

    return await _run_async_benchmark(
        f"Live Engine (concurrency={concurrency})",
        call, ALL_PAYLOADS, n, concurrency,
    )


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def _render_results(results: List[dict]) -> None:
    table = Table(
        title="TransformerWAF — Benchmark Results",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Component",   style="bold", width=34)
    table.add_column("Requests",    justify="right", width=10)
    table.add_column("Throughput",  justify="right", width=12)
    table.add_column("p50",         justify="right", width=10)
    table.add_column("p95",         justify="right", width=10)
    table.add_column("p99",         justify="right", width=10)
    table.add_column("max",         justify="right", width=10)

    for r in results:
        rps = r["rps"]
        rps_color = "green" if rps > 10000 else "yellow" if rps > 1000 else "red"
        table.add_row(
            r["name"],
            f"{r['n']:,}",
            f"[{rps_color}]{rps:,.0f} req/s[/{rps_color}]",
            f"{r['p50_ms']:.3f}ms",
            f"{r['p95_ms']:.3f}ms",
            f"{r['p99_ms']:.3f}ms",
            f"{r['max_ms']:.3f}ms",
        )

    console.print()
    console.print(table)

    # Throughput summary
    if results:
        best = max(results, key=lambda x: x["rps"])
        slowest = min(results, key=lambda x: x["rps"])
        console.print(
            f"\n[dim]Fastest component:[/dim] [green]{best['name']}[/green] "
            f"([green]{best['rps']:,.0f} req/s[/green])"
        )
        console.print(
            f"[dim]Slowest component:[/dim] [yellow]{slowest['name']}[/yellow] "
            f"([yellow]{slowest['rps']:,.0f} req/s[/yellow])"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@app.command()
def run(
    component: str = typer.Option(
        "all",
        "--component", "-c",
        help="Component to benchmark: all | filter | rate | preprocess | intel | pipeline | engine",
    ),
    requests: int = typer.Option(2000, "--requests", "-n", help="Number of requests per benchmark"),
    engine_url: str = typer.Option("http://localhost:8000", "--engine-url"),
    engine_n: int = typer.Option(200, "--engine-n", help="Requests for live engine benchmark"),
    concurrency: int = typer.Option(10, "--concurrency", help="Concurrent requests for engine benchmark"),
    json_out: bool = typer.Option(False, "--json", help="Output results as JSON"),
) -> None:
    """Run TransformerWAF [bold cyan]performance benchmarks[/bold cyan]."""

    console.print(Panel(
        f"Benchmark suite  ·  [cyan]{requests:,}[/cyan] requests per component",
        title="🛡️  TransformerWAF Benchmark",
        border_style="cyan",
    ))

    benchmarks = {
        "filter":    lambda: bench_fast_filter(requests),
        "rate":      lambda: bench_rate_limiter(requests),
        "preprocess": lambda: bench_preprocessor(requests),
        "intel":     lambda: bench_threat_intel(requests),
        "pipeline":  lambda: bench_pipeline(requests),
    }

    run_all = component == "all"
    results = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        for name, fn in benchmarks.items():
            if not run_all and component != name:
                continue
            task = progress.add_task(f"Benchmarking {name}...", total=None)
            try:
                r = fn()
                results.append(r)
            except Exception as e:
                console.print(f"[red]Error in {name}: {e}[/red]")
            progress.remove_task(task)

        if run_all or component == "engine":
            task = progress.add_task("Benchmarking live engine...", total=None)
            try:
                r = asyncio.run(bench_engine_live(engine_url, engine_n, concurrency))
                if r:
                    results.append(r)
            except Exception as e:
                console.print(f"[yellow]Engine benchmark skipped: {e}[/yellow]")
            progress.remove_task(task)

    if json_out:
        import json
        console.print_json(json.dumps(results, indent=2))
    else:
        _render_results(results)


if __name__ == "__main__":
    app()

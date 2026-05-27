#!/usr/bin/env python3
"""
scripts/setup.py
-----------------
One-shot setup script for TransformerWAF.

Automates:
  1. Python version check
  2. Dependency installation
  3. Directory scaffolding
  4. Configuration validation
  5. TLS certificate generation
  6. Dataset preparation
  7. Model fine-tuning (optional — slow)
  8. Smoke test against the engine
  9. Launch instructions

Usage
-----
  python scripts/setup.py                    # interactive
  python scripts/setup.py --quick            # skip training
  python scripts/setup.py --non-interactive  # CI mode
  python scripts/setup.py --docker           # Docker-based setup
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Colour helpers (no external deps)
# ---------------------------------------------------------------------------

RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[32m"
YELLOW = "\033[33m"
RED    = "\033[31m"
CYAN   = "\033[36m"
DIM    = "\033[2m"


def _c(text: str, colour: str) -> str:
    return f"{colour}{text}{RESET}"


def step(msg: str) -> None:
    print(f"\n{BOLD}{CYAN}▶ {msg}{RESET}")


def ok(msg: str) -> None:
    print(f"  {GREEN}✅ {msg}{RESET}")


def warn(msg: str) -> None:
    print(f"  {YELLOW}⚠  {msg}{RESET}")


def fail(msg: str) -> None:
    print(f"  {RED}❌ {msg}{RESET}")


def info(msg: str) -> None:
    print(f"  {DIM}{msg}{RESET}")


def ask(prompt: str, default: str = "y") -> bool:
    """Ask a yes/no question. Returns True for yes."""
    hint = f"[Y/n]" if default == "y" else "[y/N]"
    ans = input(f"  {BOLD}{prompt} {hint}: {RESET}").strip().lower()
    if not ans:
        return default == "y"
    return ans in ("y", "yes")


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_python_version() -> None:
    step("Checking Python version")
    major, minor = sys.version_info.major, sys.version_info.minor
    version_str = f"{major}.{minor}.{sys.version_info.micro}"
    if (major, minor) < (3, 9):
        fail(f"Python {version_str} detected. Python 3.9+ is required.")
        sys.exit(1)
    ok(f"Python {version_str}")


def check_system() -> None:
    step("Checking system")
    info(f"OS:      {platform.system()} {platform.release()}")
    info(f"Arch:    {platform.machine()}")
    info(f"CPUs:    {os.cpu_count()}")

    # Check disk space (need ~5 GB for model weights)
    try:
        total, used, free = shutil.disk_usage(".")
        free_gb = free / (1024 ** 3)
        if free_gb < 3:
            warn(f"Low disk space: {free_gb:.1f} GB free. Model download needs ~2 GB.")
        else:
            ok(f"Disk: {free_gb:.1f} GB free")
    except Exception:
        pass

    # GPU check
    try:
        import torch
        if torch.cuda.is_available():
            ok(f"GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")
            info("  Training will use GPU — much faster!")
        else:
            warn("No GPU detected. Training will use CPU (slower but works fine).")
    except ImportError:
        info("PyTorch not installed yet — GPU check skipped.")


def check_openssl() -> None:
    if shutil.which("openssl"):
        ok("openssl found")
    else:
        warn("openssl not found — TLS certificate generation may fail.")
        info("Install: apt-get install openssl  OR  brew install openssl")


# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------

def install_dependencies(dev: bool = False) -> None:
    step("Installing Python dependencies")
    req_file = Path("requirements.txt")
    if not req_file.exists():
        fail("requirements.txt not found. Are you in the project root?")
        sys.exit(1)

    cmd = [sys.executable, "-m", "pip", "install", "-r", str(req_file), "--quiet"]
    if dev:
        cmd += ["-r", "requirements-dev.txt"] if Path("requirements-dev.txt").exists() else []

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        fail("Dependency installation failed.")
        print(result.stderr[-2000:])
        sys.exit(1)
    ok("All dependencies installed")


# ---------------------------------------------------------------------------
# Directory scaffolding
# ---------------------------------------------------------------------------

def scaffold_directories() -> None:
    step("Creating project directories")
    dirs = [
        "models/distilbert-waf",
        "data",
        "logs",
        "proxy/certs",
        "docker",
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    ok(f"Directories ready ({len(dirs)} created/verified)")


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

def validate_config() -> None:
    step("Validating configuration")
    config_path = Path("config.yaml")
    if not config_path.exists():
        fail("config.yaml not found.")
        sys.exit(1)

    try:
        import yaml
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        required_keys = ["waf", "engine", "proxy", "fast_filter", "training", "logging"]
        missing = [k for k in required_keys if k not in cfg]
        if missing:
            warn(f"Missing config sections: {missing}")
        else:
            ok("config.yaml is valid")

        mode = cfg.get("waf", {}).get("mode", "shadow")
        threshold = cfg.get("waf", {}).get("block_threshold", 0.85)
        info(f"  Mode: {mode.upper()}  |  Block threshold: {threshold:.0%}")

        if mode == "active":
            warn("WAF is configured in ACTIVE mode — it will block requests!")

    except Exception as e:
        fail(f"Config parse error: {e}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# TLS certificates
# ---------------------------------------------------------------------------

def generate_certs() -> None:
    step("Generating TLS certificates")
    cert_dir = Path("proxy/certs")
    cert_file = cert_dir / "waf.crt"
    key_file  = cert_dir / "waf.key"

    if cert_file.exists() and key_file.exists():
        ok("Certificates already exist — skipping generation")
        return

    try:
        sys.path.insert(0, ".")
        from proxy.tls_config import generate_ca_cert, generate_server_cert
        generate_ca_cert(output_dir=cert_dir)
        generate_server_cert(hostname="localhost", output_dir=cert_dir)
        ok("Certificates generated in proxy/certs/")
        warn("Install proxy/certs/ca.crt into your browser/OS to avoid TLS warnings")
    except Exception as e:
        warn(f"Certificate generation failed: {e}")
        info("You can run manually: python proxy/tls_config.py")


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------

def prepare_dataset() -> None:
    step("Preparing training dataset")
    dataset_path = Path("data/waf_dataset.csv")

    if dataset_path.exists():
        import csv
        with open(dataset_path) as f:
            row_count = sum(1 for _ in csv.reader(f)) - 1  # minus header
        ok(f"Dataset already exists ({row_count:,} samples)")
        return

    try:
        result = subprocess.run(
            [sys.executable, "data/prepare_dataset.py"],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode == 0:
            ok("Dataset prepared (data/waf_dataset.csv)")
        else:
            fail("Dataset preparation failed.")
            print(result.stderr[-1000:])
    except subprocess.TimeoutExpired:
        fail("Dataset preparation timed out.")


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def train_model(quick: bool = False) -> None:
    step("Fine-tuning DistilBERT model")
    model_dir = Path("models/distilbert-waf")

    if (model_dir / "config.json").exists():
        ok("Fine-tuned model already exists — skipping training")
        info("Delete models/distilbert-waf/ to retrain from scratch")
        return

    warn("Training will download ~260 MB DistilBERT weights on first run.")
    info("This takes 5–30 minutes depending on CPU/GPU.")

    args = ["--epochs", "1" if quick else "3"]
    if quick:
        args += ["--batch-size", "8"]

    try:
        result = subprocess.run(
            [sys.executable, "scripts/train.py"] + args,
            timeout=3600,
        )
        if result.returncode == 0:
            ok("Model trained and saved to models/distilbert-waf/")
        else:
            warn("Training exited with errors. Check output above.")
    except subprocess.TimeoutExpired:
        fail("Training exceeded 1-hour timeout.")
    except KeyboardInterrupt:
        warn("Training interrupted by user.")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def smoke_test(engine_url: str = "http://localhost:8000") -> bool:
    step("Running smoke test against engine")
    info(f"Checking {engine_url}/health ...")

    try:
        import urllib.request
        with urllib.request.urlopen(f"{engine_url}/health", timeout=3) as r:
            import json
            data = json.loads(r.read())
            if data.get("status") == "ok":
                ok(f"Engine healthy (model_loaded={data.get('model_loaded')})")
                return True
            else:
                warn(f"Engine returned unexpected status: {data}")
                return False
    except Exception as e:
        warn(f"Engine not reachable at {engine_url}: {e}")
        info("Start engine with: uvicorn waf_engine.main:app --port 8000")
        return False


# ---------------------------------------------------------------------------
# Print launch instructions
# ---------------------------------------------------------------------------

def print_launch_instructions() -> None:
    print(f"\n{'═' * 60}")
    print(f"{BOLD}{GREEN}  🛡️  TransformerWAF is ready!{RESET}")
    print(f"{'═' * 60}")
    print(f"""
{BOLD}Start the AI engine:{RESET}
  uvicorn waf_engine.main:app --host 0.0.0.0 --port 8000

{BOLD}Run in shadow mode (log only):{RESET}
  python scripts/shadow_mode.py --target http://localhost:3000

{BOLD}Open the dashboard:{RESET}
  Open dashboard/index.html in your browser

{BOLD}Run the CLI:{RESET}
  python scripts/waf_cli.py inspect "' OR 1=1--"
  python scripts/waf_cli.py status
  python scripts/waf_cli.py logs tail

{BOLD}Run tests:{RESET}
  pytest tests/ -v

{BOLD}Docker (full stack):{RESET}
  docker-compose up

{BOLD}Flip to active blocking:{RESET}
  python scripts/waf_cli.py mode active
  {DIM}(or: make mode-active){RESET}

{DIM}API docs:  http://localhost:8000/docs
Metrics:   http://localhost:8000/metrics
Grafana:   http://localhost:3001  (admin / waf-admin){RESET}
""")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="TransformerWAF setup script")
    parser.add_argument("--quick",           action="store_true", help="Skip full training (1 epoch)")
    parser.add_argument("--non-interactive", action="store_true", help="CI mode — no prompts")
    parser.add_argument("--skip-training",   action="store_true", help="Skip model training entirely")
    parser.add_argument("--docker",          action="store_true", help="Setup for Docker deployment")
    parser.add_argument("--smoke-test",      action="store_true", help="Smoke test only")
    args = parser.parse_args()

    print(f"\n{BOLD}{'═' * 60}")
    print(f"  🛡️  TransformerWAF Setup")
    print(f"{'═' * 60}{RESET}\n")

    if args.smoke_test:
        smoke_test()
        return

    non_interactive = args.non_interactive or args.docker

    # ── Checks ──────────────────────────────────────────────────
    check_python_version()
    check_system()
    check_openssl()

    # ── Install ─────────────────────────────────────────────────
    if non_interactive or ask("Install Python dependencies?"):
        install_dependencies()

    # ── Scaffold ────────────────────────────────────────────────
    scaffold_directories()

    # ── Config ──────────────────────────────────────────────────
    validate_config()

    # ── Certs ───────────────────────────────────────────────────
    if not args.docker:
        if non_interactive or ask("Generate TLS certificates?"):
            generate_certs()

    # ── Dataset ─────────────────────────────────────────────────
    if non_interactive or ask("Prepare training dataset?"):
        prepare_dataset()

    # ── Training ────────────────────────────────────────────────
    if not args.skip_training:
        if non_interactive or ask("Fine-tune DistilBERT? (takes 5–30 min)"):
            train_model(quick=args.quick)
        else:
            warn("Skipping training. Engine will use base DistilBERT weights.")
            info("Fine-tune later with: python scripts/train.py")

    # ── Smoke test ──────────────────────────────────────────────
    if not args.skip_training:
        smoke_test()

    # ── Done ────────────────────────────────────────────────────
    print_launch_instructions()


if __name__ == "__main__":
    main()

"""
scripts/evaluate.py
--------------------
Evaluate a saved WAF model against the test dataset or custom payloads.

Usage
-----
python scripts/evaluate.py                        # evaluate against test split
python scripts/evaluate.py --payload "' OR 1=1--"  # test a single payload
python scripts/evaluate.py --file ./my_payloads.txt  # test a file of payloads
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()
app = typer.Typer()


@app.command()
def evaluate(
    config: str = typer.Option("./config.yaml"),
    payload: str = typer.Option(None, help="Single payload to test"),
    file: str = typer.Option(None, help="File of payloads to test (one per line)"),
    threshold: float = typer.Option(None, help="Override block threshold"),
    show_scores: bool = typer.Option(False, help="Show per-class probability scores"),
) -> None:
    """Evaluate the WAF model against payloads."""

    with open(config) as f:
        cfg = yaml.safe_load(f)

    # Update threshold if provided
    if threshold:
        cfg.setdefault("waf", {})["block_threshold"] = threshold

    # Lazy import to keep startup fast
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from waf_engine.model import WafModel

    model = WafModel.from_config(cfg)
    model.load()
    model.warmup()

    # ---- Single payload ----
    if payload:
        _evaluate_single(model, payload, cfg, show_scores)
        return

    # ---- File of payloads ----
    if file:
        payloads = Path(file).read_text().splitlines()
        payloads = [p.strip() for p in payloads if p.strip()]
        _evaluate_batch(model, payloads, cfg, show_scores)
        return

    # ---- Full dataset evaluation ----
    _evaluate_dataset(model, cfg, show_scores)


def _evaluate_single(model, payload: str, cfg: dict, show_scores: bool) -> None:
    threshold = cfg.get("waf", {}).get("block_threshold", 0.85)
    t0 = time.time()
    pred = model.predict(payload)
    elapsed = (time.time() - t0) * 1000

    blocked = pred.is_malicious and pred.confidence >= threshold
    color = "red" if blocked else "green"
    decision = "BLOCKED" if blocked else "ALLOWED"

    console.print(Panel(
        f"[bold]Payload:[/bold] {payload[:200]}\n\n"
        f"[bold]Decision:[/bold] [{color}]{decision}[/{color}]\n"
        f"[bold]Label:[/bold] [{color}]{pred.label}[/{color}]\n"
        f"[bold]Confidence:[/bold] {pred.confidence:.2%}\n"
        f"[bold]Inference:[/bold] {pred.inference_ms:.1f}ms",
        title="WAF Evaluation",
        border_style=color,
    ))

    if show_scores:
        table = Table(title="Class Probabilities")
        table.add_column("Label")
        table.add_column("Score", justify="right")
        table.add_column("Bar")
        for label, score in sorted(pred.scores.items(), key=lambda x: -x[1]):
            bar = "█" * int(score * 30)
            color = "red" if label not in ("BENIGN",) else "green"
            table.add_row(label, f"{score:.4f}", f"[{color}]{bar}[/{color}]")
        console.print(table)


def _evaluate_batch(model, payloads: list, cfg: dict, show_scores: bool) -> None:
    threshold = cfg.get("waf", {}).get("block_threshold", 0.85)
    table = Table(title=f"Batch Evaluation ({len(payloads)} payloads)")
    table.add_column("Payload", max_width=60)
    table.add_column("Label", width=10)
    table.add_column("Confidence", width=12)
    table.add_column("Decision", width=10)

    blocks = 0
    for p in payloads:
        pred = model.predict(p)
        blocked = pred.is_malicious and pred.confidence >= threshold
        if blocked:
            blocks += 1
        color = "red" if blocked else "green"
        table.add_row(
            p[:60],
            f"[{color}]{pred.label}[/{color}]",
            f"{pred.confidence:.2%}",
            f"[{color}]{'BLOCKED' if blocked else 'ALLOWED'}[/{color}]",
        )

    console.print(table)
    console.print(f"\n[bold]Summary:[/bold] {blocks}/{len(payloads)} would be blocked")


def _evaluate_dataset(model, cfg: dict, show_scores: bool) -> None:
    """Full evaluation against the CSV test split."""
    import pandas as pd
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, accuracy_score

    dataset_path = cfg.get("training", {}).get("dataset_path", "./data/waf_dataset.csv")
    if not Path(dataset_path).exists():
        console.print(f"[red]Dataset not found: {dataset_path}[/red]")
        console.print("Run: python data/prepare_dataset.py")
        raise typer.Exit(1)

    df = pd.read_csv(dataset_path)
    _, eval_df = train_test_split(df, test_size=0.15, random_state=42, stratify=df["label"])

    console.print(f"Evaluating on {len(eval_df)} samples...")

    label_names = cfg.get("labels", {0: "BENIGN", 1: "SQLI", 2: "XSS", 3: "LFI", 4: "CMDI", 5: "ANOMALY"})
    label_names = {int(k): v for k, v in label_names.items()}

    true_labels = []
    pred_labels = []

    with console.status("Running inference..."):
        for _, row in eval_df.iterrows():
            pred = model.predict(str(row["payload"]))
            true_labels.append(int(row["label"]))
            pred_label_id = next(k for k, v in label_names.items() if v == pred.label)
            pred_labels.append(pred_label_id)

    # Classification report
    report = classification_report(
        true_labels, pred_labels,
        target_names=[label_names[i] for i in range(len(label_names))],
        zero_division=0,
    )
    acc = accuracy_score(true_labels, pred_labels)

    console.print(Panel(report, title=f"Classification Report (Accuracy: {acc:.2%})", border_style="cyan"))


if __name__ == "__main__":
    app()

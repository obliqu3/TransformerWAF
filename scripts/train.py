"""
scripts/train.py
-----------------
Fine-tune DistilBERT on the WAF payload dataset.

Usage
-----
python scripts/train.py
python scripts/train.py --epochs 5 --batch-size 32 --lr 3e-5
python scripts/train.py --config ./config.yaml --no-eval

The script:
  1. Loads waf_dataset.csv (run data/prepare_dataset.py first)
  2. Tokenizes payloads with DistilBERT tokenizer
  3. Fine-tunes via HuggingFace Trainer API
  4. Saves the model to ./models/distilbert-waf
  5. Prints classification report on the held-out eval set
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import typer
import yaml
from rich.console import Console
from rich.table import Table
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

console = Console()
app = typer.Typer(pretty_exceptions_enable=False)

LABEL_MAP = {
    "BENIGN": 0,
    "SQLI": 1,
    "XSS": 2,
    "LFI": 3,
    "CMDI": 4,
    "ANOMALY": 5,
}
ID2LABEL = {v: k for k, v in LABEL_MAP.items()}


@app.command()
def train(
    config: str = typer.Option("./config.yaml", help="Path to config.yaml"),
    epochs: int = typer.Option(None, help="Override training epochs"),
    batch_size: int = typer.Option(None, help="Override batch size"),
    lr: float = typer.Option(None, help="Override learning rate"),
    no_eval: bool = typer.Option(False, help="Skip evaluation after training"),
    dry_run: bool = typer.Option(False, help="Verify dataset only, no training"),
) -> None:
    """Fine-tune DistilBERT for WAF payload classification."""

    # ------------------------------------------------------------------ #
    # Lazy imports (keep startup fast if user just wants --help)           #
    # ------------------------------------------------------------------ #
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        EarlyStoppingCallback,
    )
    from sklearn.metrics import accuracy_score, f1_score

    # ------------------------------------------------------------------ #
    # Config                                                               #
    # ------------------------------------------------------------------ #
    with open(config) as f:
        cfg = yaml.safe_load(f)

    train_cfg = cfg.get("training", {})
    engine_cfg = cfg.get("engine", {})

    dataset_path = train_cfg.get("dataset_path", "./data/waf_dataset.csv")
    output_dir   = train_cfg.get("output_dir",  "./models/distilbert-waf")
    base_model   = engine_cfg.get("base_model", "distilbert-base-uncased")
    max_length   = engine_cfg.get("max_token_length", 256)
    seed         = train_cfg.get("seed", 42)
    eval_split   = train_cfg.get("eval_split", 0.15)

    n_epochs     = epochs    or train_cfg.get("epochs", 3)
    bs           = batch_size or train_cfg.get("batch_size", 16)
    learning_rate = lr       or train_cfg.get("learning_rate", 2e-5)
    weight_decay = train_cfg.get("weight_decay", 0.01)
    warmup_steps = train_cfg.get("warmup_steps", 100)

    console.print(f"[bold cyan]TransformerWAF Training[/bold cyan]")
    console.print(f"  Base model : {base_model}")
    console.print(f"  Dataset    : {dataset_path}")
    console.print(f"  Output     : {output_dir}")
    console.print(f"  Epochs     : {n_epochs} | Batch: {bs} | LR: {learning_rate}")

    # ------------------------------------------------------------------ #
    # Load dataset                                                         #
    # ------------------------------------------------------------------ #
    if not Path(dataset_path).exists():
        console.print(f"[red]Dataset not found: {dataset_path}[/red]")
        console.print("Run:  python data/prepare_dataset.py")
        raise typer.Exit(1)

    df = pd.read_csv(dataset_path)
    console.print(f"\n[green]Loaded {len(df)} samples[/green]")
    console.print(df["label_name"].value_counts().to_string())

    if dry_run:
        console.print("\n[yellow]Dry run — exiting before training.[/yellow]")
        raise typer.Exit(0)

    # ------------------------------------------------------------------ #
    # Train / eval split                                                   #
    # ------------------------------------------------------------------ #
    train_df, eval_df = train_test_split(
        df, test_size=eval_split, random_state=seed, stratify=df["label"]
    )
    console.print(f"\nTrain: {len(train_df)}  |  Eval: {len(eval_df)}")

    # ------------------------------------------------------------------ #
    # Tokenizer + tokenize                                                 #
    # ------------------------------------------------------------------ #
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    def tokenize(batch):
        # Cast to plain Python list — required by the Rust-backed fast tokenizer
        texts = [str(t) for t in batch["payload"]]
        return tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,          # DataCollator handles padding
        )

    train_ds = Dataset.from_pandas(train_df[["payload", "label"]].reset_index(drop=True))
    eval_ds  = Dataset.from_pandas(eval_df[["payload", "label"]].reset_index(drop=True))

    train_ds = train_ds.map(tokenize, batched=True)
    eval_ds  = eval_ds.map(tokenize, batched=True)

    train_ds = train_ds.rename_column("label", "labels")
    eval_ds  = eval_ds.rename_column("label", "labels")

    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    eval_ds.set_format("torch",  columns=["input_ids", "attention_mask", "labels"])

    # ------------------------------------------------------------------ #
    # Model                                                                #
    # ------------------------------------------------------------------ #
    num_labels = len(LABEL_MAP)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=num_labels,
        id2label=ID2LABEL,
        label2id=LABEL_MAP,
    )

    # ------------------------------------------------------------------ #
    # Training arguments                                                   #
    # ------------------------------------------------------------------ #
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=n_epochs,
        per_device_train_batch_size=bs,
        per_device_eval_batch_size=bs * 2,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_steps=50,
        seed=seed,
        report_to="none",           # disable W&B / HF Hub by default
        fp16=torch.cuda.is_available(),
    )

    # ------------------------------------------------------------------ #
    # Metrics                                                              #
    # ------------------------------------------------------------------ #
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = accuracy_score(labels, preds)
        f1_macro = f1_score(labels, preds, average="macro", zero_division=0)
        f1_weighted = f1_score(labels, preds, average="weighted", zero_division=0)
        return {"accuracy": acc, "f1_macro": f1_macro, "f1_weighted": f1_weighted}

    # ------------------------------------------------------------------ #
    # Trainer                                                              #
    # ------------------------------------------------------------------ #
    data_collator = DataCollatorWithPadding(tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    console.print("\n[bold]Starting training...[/bold]")
    trainer.train()

    # ------------------------------------------------------------------ #
    # Save                                                                 #
    # ------------------------------------------------------------------ #
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    console.print(f"\n[green]Model saved to {output_dir}[/green]")

    # ------------------------------------------------------------------ #
    # Evaluation report                                                    #
    # ------------------------------------------------------------------ #
    if not no_eval:
        console.print("\n[bold]Evaluation Report[/bold]")
        predictions = trainer.predict(eval_ds)
        preds = np.argmax(predictions.predictions, axis=-1)
        labels = predictions.label_ids

        report = classification_report(
            labels, preds,
            target_names=[ID2LABEL[i] for i in range(num_labels)],
            zero_division=0,
        )
        console.print(report)

        # Save report
        report_path = Path(output_dir) / "eval_report.txt"
        report_path.write_text(report)
        console.print(f"Report saved to {report_path}")

        # Confusion matrix
        cm = confusion_matrix(labels, preds)
        cm_path = Path(output_dir) / "confusion_matrix.json"
        cm_path.write_text(json.dumps(cm.tolist()))
        console.print(f"Confusion matrix saved to {cm_path}")


if __name__ == "__main__":
    app()

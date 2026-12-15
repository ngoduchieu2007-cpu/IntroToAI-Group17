"""Candidate and selected configurations of the 30VNFoods study, and the test summary of the final runs."""

import csv
import statistics

from ..config import MODEL_TITLES
from .training import write_json

FINAL_SEEDS = (3, 4, 5, 6, 7)
NEURAL_MODELS = ("mlp", "cnn", "resnet50")
TRAIN_AUGMENTATION = "online"


_COMMON = {"label_smoothing": 0.1, "warmup": 0.15, "amp_dtype": "bfloat16", "fused_adamw": True}
_BASE = {
    "mlp": {"epochs": 40, "batch_size": 4096, "weight_decay": 1e-4, "dropout": 0.3, "hidden": [1024, 512]},
    "cnn": {"epochs": 40, "batch_size": 512, "weight_decay": 5e-4, "dropout": 0.3},
    "resnet50": {"epochs": 12, "batch_size": 256, "weight_decay": 1e-4, "dropout": 0.2,
                 "head_epochs": 3, "head_lr": 1e-3, "head_lr_multiplier": 10.0},
}
_CANDIDATES = {
    "mlp": [{"lr": 1e-3}, {"lr": 3e-3}, {"lr": 6e-3},
            {"lr": 3e-3, "weight_decay": 1e-3, "hidden": [2048, 512]}],
    "cnn": [{"lr": 2e-3}, {"lr": 4e-3}, {"lr": 8e-3},
            {"lr": 4e-3, "dropout": 0.2, "label_smoothing": 0.0}],
    "resnet50": [{"lr": 3e-4}, {"lr": 6e-4}, {"lr": 1.2e-3},
                 {"lr": 6e-4, "head_lr_multiplier": 3.0}],
}
SELECTED = {"mlp": "mlp-02", "cnn": "cnn-02", "resnet50": "resnet50-03"}
SEARCH_SEED = 0
CONFIRMATION_SEEDS = (1, 2)
FINALISTS = 2


def neural_candidates(models=NEURAL_MODELS, *, workers=8):
    plan = []
    for model in models:
        for i, overrides in enumerate(_CANDIDATES[model]):
            settings = {**_BASE[model], **_COMMON, **overrides, "workers": workers}
            plan.append({"model": model, "id": f"{model}-{i:02d}", "settings": settings})
    return plan


def final_configs(*, workers=8):
    return [c for c in neural_candidates(workers=workers) if c["id"] == SELECTED[c["model"]]]


def cli_options(settings):
    options = []
    for name, value in settings.items():
        option = "--" + name.replace("_", "-")
        if value is True:
            options.append(option)
        elif value is not False:
            options.append(option)
            options.extend(map(str, value if isinstance(value, (list, tuple)) else (value,)))
    return options


def test_row(run):
    result = run["test"]
    return {
        "model": run["model"], "config_id": run["config_id"], "seed": run["seed"],
        "test_images": run["test_images"], "top1": result["top1"], "macro_f1": result["f1"],
        "top5": result["top5"], "latency_ms": result["latency_ms"], "params": result["params"],
        "size_mb": result["size_mb"], "train_seconds": run["train_seconds"], "hardware": run["hardware"],
        "artifact_dir": run["artifact_dir"],
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(output, test_runs):
    output.mkdir(parents=True, exist_ok=True)
    test_rows = [test_row(run) for run in test_runs]
    write_csv(output / "test_per_seed.csv", test_rows)
    rows = []
    for model in ("classical", *NEURAL_MODELS):
        runs = [row for row in test_rows if row["model"] == model]
        if not runs:
            continue
        row = {"model": MODEL_TITLES[model], "config_id": runs[0]["config_id"], "n": len(runs)}
        for metric in ("top1", "macro_f1", "top5", "latency_ms", "train_seconds"):
            values = [r[metric] for r in runs if r[metric] is not None]
            row[f"{metric}_mean"] = statistics.mean(values) if values else None
            row[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else None
        rows.append(row)
    write_csv(output / "test_summary.csv", rows)
    metrics = ("top1", "macro_f1", "top5")
    lines = ["# Phase 3 test results", "",
             f"Mean ± sample standard deviation across the runs of each model on {test_rows[0]['test_images']:,} test images.",
             "", "| Model | Runs | Top-1 (%) | Macro-F1 (%) | Top-5 (%) |",
             "|---|---:|---:|---:|---:|"]
    for row in rows:
        cells = []
        for metric in metrics:
            value = f"{row[f'{metric}_mean'] * 100:.2f}"
            sd = row[f"{metric}_sd"]
            cells.append(f"{value} ± {sd * 100:.2f}" if sd is not None else value)
        lines.append(f"| {row['model']} | {row['n']} | " + " | ".join(cells) + " |")
    (output / "test_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(output / "test_summary.json", rows)

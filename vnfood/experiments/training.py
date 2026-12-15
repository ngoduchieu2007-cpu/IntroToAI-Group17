"""Training settings and records shared by experiment runs."""

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class NeuralSettings:
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    dropout: float
    seed: int = 0
    workers: int = min(8, os.cpu_count() or 1)
    label_smoothing: float = 0.1
    warmup: float = 0.15
    amp_dtype: str = "float16"
    fused_adamw: bool = False
    gpu_cache: str | None = None


@dataclass(frozen=True)
class MLPSettings(NeuralSettings):
    hidden: tuple[int, int] = (1024, 512)


@dataclass(frozen=True)
class ResNetSettings(NeuralSettings):
    head_epochs: int = 3
    head_lr: float = 1e-3
    head_lr_multiplier: float = 10.0


def record_epoch(run_dir, row):
    if run_dir is not None:
        with (run_dir / "history.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)

"""Train one Phase 3 model and evaluate its best validation checkpoint on test."""

import argparse
import random
import time
from dataclasses import asdict, replace
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .. import benchmark
from ..config import DATA_DIR, MODELS
from .study import TRAIN_AUGMENTATION
from .training import utc_now, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="model", required=True)
    for model in (name for name in MODELS if name != "classical"):
        command = commands.add_parser(model, allow_abbrev=False)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--seed", type=int)
        command.add_argument("--workers", type=int)
        command.add_argument("--amp-dtype", choices=("float16", "bfloat16"))
        command.add_argument("--fused-adamw", action="store_true", default=None)
        command.add_argument("--gpu-cache", help="Directory containing the validation and test cache")
        for name in ("epochs", "batch-size"):
            command.add_argument("--" + name, type=int)
        for name in ("lr", "weight-decay", "dropout", "label-smoothing", "warmup"):
            command.add_argument("--" + name, type=float)
        if model == "resnet50":
            command.add_argument("--head-epochs", type=int)
            command.add_argument("--head-lr", type=float)
            command.add_argument("--head-lr-multiplier", type=float)
        if model == "mlp":
            command.add_argument("--hidden", nargs=2, type=int)
    args = vars(parser.parse_args(argv))
    model, run_dir = args.pop("model"), args.pop("run_dir")
    if args.get("hidden"):
        args["hidden"] = tuple(args["hidden"])
    trainer = import_module(f"models.{model}.train")
    settings = replace(trainer.DEFAULTS, **{k: v for k, v in args.items() if v is not None})
    cache = settings.gpu_cache
    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    use_cuda = torch.cuda.is_available()
    if cache and not use_cuda:
        parser.error("--gpu-cache requires CUDA")
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        if cache:
            torch.backends.cudnn.benchmark_limit = 5
    dev = torch.device("cuda" if use_cuda else "cpu")
    run_dir.mkdir(parents=True, exist_ok=False)
    started = utc_now()
    metadata = {
        "model": model, "settings": asdict(settings), "started_utc": started,
        "data_root": str(DATA_DIR), "selection_metric": "validation_top1", "train_augmentation": TRAIN_AUGMENTATION,
        "hardware": benchmark.hardware_name(dev), "cuda": torch.version.cuda,
        "amp": use_cuda, "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "versions": {k: version(k) for k in ("torch", "torchvision", "numpy", "pillow", "scikit-learn")},
    }
    write_json(run_dir / "config.json", metadata)
    t0 = time.perf_counter()
    training = trainer.train(settings, run_dir)
    train_seconds = time.perf_counter() - t0
    if cache:
        metadata.update(effective_batch_size=training["batch_size"],
                        update_steps_per_epoch=training["update_steps_per_epoch"])
        write_json(run_dir / "config.json", metadata)
    eval_options = ["--run-dir", str(run_dir), "--device", str(dev), "--workers", str(settings.workers)]
    if cache:
        eval_options += ["--gpu-cache", cache]
    test = benchmark.main([*eval_options, "--split", "test"])
    summary = {
        "model": model, "seed": settings.seed, "run": run_dir.name,
        "started_utc": started, "finished_utc": utc_now(), "hardware": test["hardware"],
        "train_seconds": round(train_seconds, 2), "total_seconds": round(time.perf_counter() - t0, 2),
        "best_val_top1": training["val_acc"], "test": test["models"][model], "test_images": test["images"],
        "train_augmentation": TRAIN_AUGMENTATION,
    }
    if cache:
        summary.update(batch_size=training["batch_size"],
                       update_steps_per_epoch=training["update_steps_per_epoch"])
    print(f"{model} seed {settings.seed} done: test Top-1 {summary['test']['top1']:.4f}", flush=True)
    write_json(run_dir / "summary.json", summary)
    return summary


if __name__ == "__main__":
    main()

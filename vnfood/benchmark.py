"""Evaluate every trained model on the test split.

Writes results/benchmark.json (with per-dish accuracy and confusion matrices) and results/benchmark.md.
"""

import argparse
import datetime as dt
import json
import platform
import statistics
import time
from importlib import import_module
from pathlib import Path

import numpy as np

from .config import CLASSES, DATA_DIR, MODEL_TITLES, MODELS, RESULTS_DIR, checkpoint_path, device as pick_device
from .data import list_split, load_image


def load_predictor(key, dev, run_dir=None):
    """models/<key>/predict.py's Predictor for the saved checkpoint, or None if it has not been trained."""
    path = checkpoint_path(key)
    if run_dir is not None:
        path = run_dir / path.name
    if not path.exists():
        return None
    return import_module(f"models.{key}.predict").Predictor(path, dev)


def score(y_true, probs):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, top_k_accuracy_score

    labels = list(range(len(CLASSES)))
    y_pred = probs.argmax(1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    support = cm.sum(1)
    per_class = np.divide(np.diag(cm), support, out=np.zeros(len(labels)), where=support > 0)
    return {
        "top1": float((y_pred == y_true).mean()),
        "top5": float(top_k_accuracy_score(y_true, probs, k=5, labels=labels)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "per_class_acc": [round(float(a), 4) for a in per_class],
        "confusion": cm.tolist(),
    }


def latency_ms(pred, paths, runs=50, warmup=5):
    """Median time for one image, from file on disk to probabilities."""
    sample = (paths * ((runs + warmup) // max(len(paths), 1) + 1))[: runs + warmup]
    times = []
    for i, path in enumerate(sample):
        t0 = time.perf_counter()
        pred.probs(load_image(path, pred.size_hint))
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def hardware_name(dev):
    if dev.type == "cuda":
        import torch

        return torch.cuda.get_device_name(dev)
    return platform.processor() or platform.machine()


def markdown_table(report):
    head = "| Model | Top-1 | Top-5 | Macro F1 | Latency (ms) | Params | Size (MB) |\n"
    head += "|---|---:|---:|---:|---:|---:|---:|\n"
    rows = []
    for key in MODELS:
        m = report["models"].get(key)
        if not m:
            continue
        latency = f"{m['latency_ms']:.1f}" if m["latency_ms"] is not None else "—"
        rows.append(
            f"| {MODEL_TITLES[key]} | {m['top1']:.4f} | {m['top5']:.4f} | {m['f1']:.4f} | "
            f"{latency} | {m['params']:,} | {m['size_mb']:.1f} |"
        )
    return head + "\n".join(rows) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--data")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--limit-per-class", type=int)
    ap.add_argument("--device")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--run-dir", type=Path, help="Evaluate this experiment's checkpoint and save per-image outputs")
    ap.add_argument("--gpu-cache", type=Path, help="Read a prepared image cache for resident CUDA evaluation")
    args = ap.parse_args(argv)
    out = RESULTS_DIR
    if args.run_dir:
        config = json.loads((args.run_dir / "config.json").read_text())
        args.models = [config["model"]]
        out = args.run_dir / args.split
        out.mkdir(parents=True, exist_ok=True)

    dev = pick_device(args.device)
    if args.gpu_cache and (dev.type != "cuda" or len(args.models) != 1
                           or args.models[0] == "classical" or args.limit_per_class is not None):
        ap.error("--gpu-cache requires one neural model on CUDA and the full split")
    items = list_split(args.split, args.data, args.limit_per_class)
    paths = [p for p, _ in items]
    root = Path(args.data or DATA_DIR)
    relative_paths = [p.relative_to(root).as_posix() for p in paths]
    y_true = np.array([y for _, y in items])
    print(f"{len(items)} {args.split} images, device {dev}")

    report = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "split": args.split,
        "images": len(items),
        "device": str(dev),
        "hardware": hardware_name(dev),
        "classes": CLASSES,
        "models": {},
    }
    for key in args.models:
        pred = load_predictor(key, dev, args.run_dir)
        if pred is None:
            print(f"{key}: no checkpoint, skipped")
            continue
        t0 = time.time()
        if args.gpu_cache:
            from .experiments.gpu_input import evaluate_resident

            cached_paths, cached_labels, probs = evaluate_resident(key, pred, args.gpu_cache, args.split, dev)
            if cached_paths != relative_paths or not np.array_equal(cached_labels, y_true):
                raise ValueError("Cached labels or paths do not match the requested dataset split")
        else:
            probs = pred.probs_for_paths(paths, workers=args.workers)
        result = score(y_true, probs)
        if args.run_dir:
            np.savez_compressed(out / "predictions.npz",
                                paths=relative_paths,
                                classes=CLASSES, y_true=y_true, y_pred=probs.argmax(1), probabilities=probs)
        eval_seconds = round(time.time() - t0, 1)
        latency = None if args.gpu_cache else round(latency_ms(pred, paths[:: max(1, len(paths) // 60)]), 2)
        result.update(
            title=MODEL_TITLES[key],
            eval_seconds=eval_seconds,
            latency_ms=latency,
            params=pred.param_count(),
            size_mb=round(pred.path.stat().st_size / 1e6, 2),
            train_images=pred.meta.get("train_images"),
            val_acc=pred.meta.get("val_acc"),
        )
        report["models"][key] = result
        print(f"{key}: top1 {result['top1']:.4f}  top5 {result['top5']:.4f}  f1 {result['f1']:.4f}"
              + (f"  {latency:.1f} ms" if latency is not None else "  cached CUDA inputs"))

    if not report["models"]:
        raise SystemExit("no trained models found in checkpoints/")
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(report, indent=1))
    table = markdown_table(report)
    note = f"{report['images']} {args.split} images, {report['hardware']} ({report['device']}), {report['created']}\n\n"
    (out / "benchmark.md").write_text(note + table)
    print()
    print(table)
    return report


if __name__ == "__main__":
    main()

"""Run the main 30VNFoods experiment on this machine's NVIDIA GPUs.

The selected settings were run on an NVIDIA H100 80GB. Training images are augmented as they are loaded
each epoch. Validation and test images are cached for evaluation on the GPU. Every method is trained once
per seed and scored on the test split. Summaries are written to <work-dir>/<study-id>/report. Finished runs
are skipped when resuming the same study.

    python -m vnfood.experiments.run
    python -m vnfood.experiments.run --gpus 0 1 2 3
    python -m vnfood.experiments.run --models cnn resnet50 --seeds 3
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import queue
import re
import shutil
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from ..config import DATA_DIR, MODELS, ROOT, SPLITS
from .training import utc_now, write_json

EXPECTED_IMAGES = {"train": 17581, "val": 2515, "test": 5040}
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
IMAGE_SIZES = {"mlp": 64, "cnn": 128, "resnet50": 224}


def check_dataset():
    if any(not (DATA_DIR / folder).is_dir() for folder in SPLITS.values()):
        raise SystemExit(
            f"Dataset not found in {DATA_DIR}. Download it as described in README.md, "
            "or point VNFOOD_DATA at the folder holding Train, Validate and Test."
        )
    for split, count in EXPECTED_IMAGES.items():
        found = sum(p.suffix.lower() in SUFFIXES for p in (DATA_DIR / SPLITS[split]).glob("*/*"))
        if found != count:
            raise SystemExit(f"Expected {count} {split} images in {DATA_DIR}, found {found}")


def check_gpus(gpus):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found.")
    count = torch.cuda.device_count()
    if any(g < 0 or g >= count for g in gpus):
        raise SystemExit(f"--gpus must be between 0 and {count - 1}")
    names = []
    for g in gpus:
        props = torch.cuda.get_device_properties(g)
        names.append(props.name)
        if props.total_memory < 40 * 2**30:
            print(f"Warning: GPU {g} ({props.name}) has {props.total_memory / 2**30:.0f} GB; "
                  "the selected settings were run on an H100 80GB and may not fit.", flush=True)
    return names


def eval_cache_path(work_dir, model):
    return work_dir / "cache" / f"{model}-eval"


def check_disk(work_dir, models):
    """Estimate disk usage of validation and test caches."""
    per_image = {m: (EXPECTED_IMAGES["val"] + EXPECTED_IMAGES["test"]) * 3 * IMAGE_SIZES[m] ** 2 for m in models}
    needed = sum(size for m, size in per_image.items()
                 if not (eval_cache_path(work_dir, m) / "manifest.json").is_file())
    free = shutil.disk_usage(work_dir).free
    if needed + 2e9 > free:
        raise SystemExit(f"The image caches need about {needed / 1e9:.0f} GB, {work_dir} has {free / 1e9:.0f} GB free.")


def save_manifest(root, manifest):
    path = root / "manifest.json"
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        previous.pop("started", None)
        if previous != manifest:
            raise SystemExit(f"{root} holds a study with other settings; choose a new --study-id")
    else:
        write_json(path, {**manifest, "started": utc_now()})


def run_logged(command, log_path, prefix, environment):
    """Run a command, echo its output with a prefix and keep it in a log file."""
    with open(log_path, "a", encoding="utf-8") as log, subprocess.Popen(
        command, cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    ) as process:
        for line in process.stdout:
            print(f"[{prefix}] {line}", end="", flush=True)
            log.write(line)
    return process.returncode


def neural_trial(root, config, seed, gpu):
    from .study import TRAIN_AUGMENTATION, cli_options

    trial = root / "trials" / config["id"] / f"seed-{seed}"
    marker = trial / "completed.json"
    if marker.is_file():
        result = json.loads(marker.read_text(encoding="utf-8"))
        if result.get("train_augmentation") != TRAIN_AUGMENTATION:
            raise RuntimeError(f"{trial} uses a different training augmentation; choose a new --study-id")
        return result
    attempt = trial / f"attempt-{uuid.uuid4().hex[:12]}"
    trial.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "vnfood.experiments.train", config["model"],
               "--seed", str(seed), "--run-dir", str(attempt), *cli_options(config["settings"])]
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1",
                   "PYTHONIOENCODING": "utf-8"}
    log = trial / f"{attempt.name}.log"
    if run_logged(command, log, f"{config['model']} seed {seed}", environment) != 0:
        raise RuntimeError(f"{config['model']} seed {seed} failed, see {log}")
    result = json.loads((attempt / "summary.json").read_text(encoding="utf-8"))
    result.update(config_id=config["id"], artifact_dir=attempt.relative_to(root).as_posix())
    write_json(marker, result)
    return result


def prepare_neural_cache(name, work_dir, workers):
    """Prepare the deterministic validation and test cache for one model."""
    from .gpu_input import prepare_cache

    if name == "resnet50":
        from torchvision.models import ResNet50_Weights

        ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=False, check_hash=True)
    cache = eval_cache_path(work_dir, name)
    prepare_cache(name, cache, workers=workers)
    return cache


def train_on_gpus(root, jobs, gpus, on_start=None, on_done=None):
    """Run (config, seed) jobs with neural_trial, one job per GPU at a time, and return their summaries."""
    free = queue.Queue()
    for gpu in gpus:
        free.put(gpu)

    def run_one(config, seed):
        gpu = free.get()
        try:
            if on_start:
                on_start(config, seed)
            result = neural_trial(root, config, seed, gpu)
            if on_done:
                on_done(config, seed)
            return result
        finally:
            free.put(gpu)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(run_one, config, seed) for config, seed in jobs]
        return [future.result() for future in futures]


def main(argv=None):
    from .study import FINAL_SEEDS, NEURAL_MODELS, TRAIN_AUGMENTATION, final_configs, write_report

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study-id", default="phase3", help="Folder name of this study inside --work-dir")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "runs",
                        help="Where the image caches, runs and reports are written")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(FINAL_SEEDS))
    parser.add_argument("--gpus", nargs="+", type=int, default=[0],
                        help="GPU indices; neural runs are spread over them, one run per GPU at a time")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="Processes for cache preparation; neural training uses up to eight per run")
    parser.add_argument("--classical-jobs", type=int, default=5,
                        help="Processes for the five calibration folds of the classical model")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.study_id):
        parser.error(f"Invalid study ID: {args.study_id!r}")

    from models.classical.study import MAIN_CONFIG

    neural = [m for m in NEURAL_MODELS if m in args.models]
    gpu_names = check_gpus(args.gpus) if neural else []
    check_dataset()
    work_dir = args.work_dir.resolve()
    root = work_dir / args.study_id
    root.mkdir(parents=True, exist_ok=True)
    check_disk(work_dir, neural)

    plan = final_configs(workers=min(8, args.workers))
    save_manifest(root, {"plan": plan, "train_augmentation": TRAIN_AUGMENTATION, "classical": MAIN_CONFIG})

    totals = {m: len(args.seeds) for m in args.models}
    progress = {m: {"stage": "waiting", "completed": 0, "total": n} for m, n in totals.items()}
    status_lock = Lock()

    def status(stage="running"):
        completed = sum(item["completed"] for item in progress.values())
        write_json(root / "status.json", {"stage": stage, "completed": completed, "total": sum(totals.values()),
                                         "models": progress, "gpus": gpu_names, "updated": utc_now()})
        print(f"[{args.study_id}] {stage} ({completed}/{sum(totals.values())})", flush=True)

    def update(name, stage, done=0):
        with status_lock:
            progress[name]["stage"] = stage
            progress[name]["completed"] += done
            status()

    def run_classical():
        from models.classical.study import prepare_cache, score_seeded_trial

        update("classical", "extracting features")
        features = root / "classical-multiseed" / "features"
        prepare_cache(features, workers=args.workers)
        results = []
        for seed in args.seeds:
            update("classical", f"seed {seed}")
            results.append(score_seeded_trial(features, root, MAIN_CONFIG, seed, jobs=args.classical_jobs))
            update("classical", "test", 1)
        update("classical", "complete")
        return results

    def run_neural():
        jobs = []
        for config in (c for c in plan if c["model"] in neural):
            name = config["model"]
            update(name, "preparing image cache")
            cache = prepare_neural_cache(name, work_dir, args.workers)
            config = {**config, "settings": {**config["settings"], "gpu_cache": str(cache)}}
            jobs.extend((config, seed) for seed in args.seeds)
            update(name, "queued")
        results = train_on_gpus(root, jobs, args.gpus,
                                on_start=lambda config, seed: update(config["model"], f"seed {seed}"),
                                on_done=lambda config, seed: update(config["model"], "test", 1))
        for name in neural:
            update(name, "complete")
        return results

    status()
    tests, errors = [], []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = []
        if "classical" in args.models:
            futures.append(("classical", pool.submit(run_classical)))
        if neural:
            futures.append(("neural", pool.submit(run_neural)))
        for name, future in futures:
            try:
                tests.extend(future.result())
            except Exception as error:
                errors.append(f"{name}: {error}")
    if errors:
        write_json(root / "error.json", {"updated": utc_now(), "message": "\n".join(errors)})
        status("failed")
        raise SystemExit("\n".join(errors))

    write_report(root / "report", tests)
    status("complete")
    print(f"Report: {root / 'report' / 'test_summary.md'}")


if __name__ == "__main__":
    main()

"""Hyperparameter search of the 30VNFoods study, which chose the settings that vnfood.experiments.run trains.

Neural networks: every candidate in vnfood.experiments.study is trained with seed 0, the two with the highest
validation Top-1 accuracy are trained again with seeds 1 and 2, and the candidate with the highest mean over
seeds 0-2 is selected. Classical CV: a 27-setting grid over PCA size, C and kernel scale with all three
descriptors, then the seven descriptor subsets at k = 128, C = 100, kappa = 1, all with seed 0 and the five
calibration folds in dataset order; the setting with the highest validation Top-1 accuracy is selected.

Only validation accuracy is used for the choices. Each neural run is also scored on the test split, because it
shares its training script with the final runs, but those scores are not read here. Results are written to
<work-dir>/<study-id>/report, and finished runs are skipped, so the same command resumes an interrupted search.

    python -m vnfood.experiments.sweep
    python -m vnfood.experiments.sweep --gpus 0 1 2 3
    python -m vnfood.experiments.sweep --models classical
    python -m vnfood.experiments.sweep --dry-run
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

from ..config import MODELS, ROOT
from .training import utc_now, write_json


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def search_neural(root, models, gpus, workers, work_dir):
    from .run import prepare_neural_cache, train_on_gpus
    from .study import CONFIRMATION_SEEDS, FINALISTS, SEARCH_SEED, neural_candidates

    plan = neural_candidates(models, workers=min(8, workers))
    caches = {m: prepare_neural_cache(m, work_dir, workers) for m in models}
    with_cache = {c["id"]: {**c, "settings": {**c["settings"], "gpu_cache": str(caches[c["model"]])}} for c in plan}

    def val(result):
        return result["best_val_top1"]

    print(f"Stage 1: {len(plan)} candidates with seed {SEARCH_SEED}", flush=True)
    first = train_on_gpus(root, [(with_cache[c["id"]], SEARCH_SEED) for c in plan], gpus)
    scores = {(r["config_id"], r["seed"]): val(r) for r in first}
    finalists = {}
    for model in models:
        ranked = sorted((c["id"] for c in plan if c["model"] == model), key=lambda i: -scores[(i, SEARCH_SEED)])
        finalists[model] = ranked[:FINALISTS]

    jobs = [(with_cache[i], seed) for model in models for i in finalists[model] for seed in CONFIRMATION_SEEDS]
    print(f"Stage 2: {len(jobs)} runs of the finalists with seeds {list(CONFIRMATION_SEEDS)}", flush=True)
    scores.update({(r["config_id"], r["seed"]): val(r) for r in train_on_gpus(root, jobs, gpus)})

    rows, selected = [], {}
    seeds = (SEARCH_SEED, *CONFIRMATION_SEEDS)
    for c in plan:
        runs = {s: scores[(c["id"], s)] for s in seeds if (c["id"], s) in scores}
        mean = statistics.mean(runs.values()) if len(runs) == len(seeds) else None
        rows.append({"model": c["model"], "config_id": c["id"], "finalist": c["id"] in finalists[c["model"]],
                     **{f"val_top1_seed{s}": runs.get(s) for s in seeds}, "val_top1_mean": mean,
                     "settings": json.dumps(c["settings"], sort_keys=True)})
    for model in models:
        selected[model] = max(finalists[model], key=lambda i: statistics.mean(scores[(i, s)] for s in seeds))
    return rows, selected


def search_classical(root, workers, jobs):
    from models.classical.study import ABLATION, GRID, SEARCH_SEED, fit_trial, prepare_cache, trial_name

    features = root / "classical" / "features"
    prepare_cache(features, workers=workers)
    rows, seen = [], set()
    for stage, configs in (("grid", GRID), ("descriptors", ABLATION)):
        for params in configs:
            name = trial_name(params)
            if name in seen:
                continue
            seen.add(name)
            print(f"classical {stage}: {name}", flush=True)
            result = fit_trial(features, root / "classical" / "trials", params, SEARCH_SEED, jobs,
                               shuffle_folds=False)
            rows.append({"stage": stage, "config_id": name, "features": "+".join(params["features"]),
                         "pca": params["pca"], "c": params["c"], "gamma_factor": params["gamma_factor"],
                         "val_top1": result["top1"], "val_top5": result["top5"], "val_macro_f1": result["f1"],
                         "fit_seconds": result["fit_seconds"]})
    best = max(rows, key=lambda r: r["val_top1"])
    return rows, best["config_id"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study-id", default="search", help="Folder name of this search inside --work-dir")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "runs",
                        help="Where the image caches, runs and reports are written")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--gpus", nargs="+", type=int, default=[0],
                        help="GPU indices; neural runs are spread over them, one run per GPU at a time")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="Processes for decoding images and extracting descriptors")
    parser.add_argument("--classical-jobs", type=int, default=5,
                        help="Processes for the five calibration folds of the classical model")
    parser.add_argument("--dry-run", action="store_true", help="Print the configurations to search and exit")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.study_id):
        parser.error(f"Invalid study ID: {args.study_id!r}")

    from models.classical.study import ABLATION, GRID, MAIN_CONFIG, trial_name

    from .run import check_dataset, check_disk, check_gpus, save_manifest
    from .study import NEURAL_MODELS, SELECTED, TRAIN_AUGMENTATION, neural_candidates

    neural = [m for m in NEURAL_MODELS if m in args.models]
    plan = neural_candidates(neural, workers=min(8, args.workers))
    if args.dry_run:
        for c in plan:
            print(c["id"], json.dumps(c["settings"], sort_keys=True))
        if "classical" in args.models:
            names = list(dict.fromkeys(trial_name(p) for p in GRID + ABLATION))
            print(f"classical: {len(names)} settings:", " ".join(names))
        return None

    if neural:
        check_gpus(args.gpus)
    check_dataset()
    work_dir = args.work_dir.resolve()
    root = work_dir / args.study_id
    root.mkdir(parents=True, exist_ok=True)
    check_disk(work_dir, neural)
    manifest = {"neural": plan, "classical_grid": [dict(p, features=list(p["features"])) for p in GRID],
                "classical_descriptors": [dict(p, features=list(p["features"])) for p in ABLATION]}
    if neural:
        save_manifest(root, {**manifest, "train_augmentation": TRAIN_AUGMENTATION})
    else:
        write_json(root / "manifest.json", {**manifest, "started": utc_now()})

    report = root / "report"
    report.mkdir(exist_ok=True)
    selected = {}
    if neural:
        rows, chosen = search_neural(root, neural, args.gpus, args.workers, work_dir)
        write_csv(report / "neural_candidates.csv", rows)
        selected.update(chosen)
    if "classical" in args.models:
        rows, chosen = search_classical(root, args.workers, args.classical_jobs)
        write_csv(report / "classical_search.csv", rows)
        selected["classical"] = chosen
    write_json(report / "selected.json", selected)

    expected = {**SELECTED, "classical": trial_name(MAIN_CONFIG)}
    for model, choice in selected.items():
        note = "" if choice == expected[model] else f"  (vnfood.experiments.run trains {expected[model]})"
        print(f"{model}: selected {choice}{note}", flush=True)
    print(f"Report: {report}")
    return selected


if __name__ == "__main__":
    main()

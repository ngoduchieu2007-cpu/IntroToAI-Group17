"""Search, train and evaluate the Classical CV pipeline: the validation search and the seeded final runs."""

import json
import platform
import time
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from vnfood.benchmark import latency_ms, score
from vnfood.config import CLASSES, DATA_DIR
from vnfood.data import list_split
from vnfood.experiments.training import utc_now, write_json

from .features import FEATURE_DIMENSIONS, IMAGE_SIZE, batch_features, select_features
from .model import build_preprocessor, build_svm
from .predict import Predictor

from itertools import combinations

MAIN_CONFIG = {"features": ["HSV", "LBP"], "pca": 128, "c": 100, "gamma_factor": 1}
SEARCH_SEED = 0
GRID = [{"features": ["HSV", "HOG", "LBP"], "pca": k, "c": c, "gamma_factor": g}
        for k in (64, 128, 256) for c in (1, 10, 100) for g in (0.1, 1, 10)]
ABLATION = [{"features": list(groups), "pca": 128, "c": 100, "gamma_factor": 1}
            for n in (1, 2, 3) for groups in combinations(("HSV", "HOG", "LBP"), n)]


def trial_name(params):
    groups = "-".join(params["features"]).lower()
    return f"{groups}-p{params['pca']}-c{params['c']:g}-g{params['gamma_factor']:g}"


def prepare_cache(cache, workers):
    """Publish feature matrices and image IDs after all requested splits are complete."""
    splits = ("train", "val", "test")
    manifest = cache / "manifest.json"
    if manifest.exists():
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        if not set(splits) <= set(existing["splits"]):
            raise ValueError(f"Missing requested splits in feature cache at {cache}")
        return
    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache.parent) as directory:
        staging = Path(directory) / "features"
        staging.mkdir()
        counts = {}
        for split in splits:
            items = list_split(split)
            paths, labels = zip(*items)
            print(f"Extracting {len(items)} {split} images", flush=True)
            matrix = batch_features(paths, n_jobs=workers)
            np.save(staging / f"{split}.npy", matrix)
            np.savez(staging / f"{split}-index.npz", labels=labels,
                     paths=[path.relative_to(DATA_DIR).as_posix() for path in paths])
            counts[split] = len(items)
        write_json(staging / "manifest.json", {
            "splits": counts, "feature_dimensions": FEATURE_DIMENSIONS, "image_size": IMAGE_SIZE,
            "pillow": version("pillow"), "created": utc_now(),
        })
        staging.replace(cache)


@lru_cache(maxsize=3)
def load_split_cache(cache, split):
    matrix = np.load(cache / f"{split}.npy", allow_pickle=False)
    with np.load(cache / f"{split}-index.npz", allow_pickle=False) as index:
        return matrix, index["labels"], index["paths"]


def fit_trial(cache, output, params, seed, jobs, shuffle_folds=True):
    """Fit a trial on train features and save calibrated validation predictions.

    The final runs shuffle the five calibration folds with the seed; the search kept them in dataset order.
    """
    name = trial_name(params)
    target = output / name
    result_file = target / "metrics.json"
    if result_file.exists():
        return json.loads(result_file.read_text(encoding="utf-8"))

    started = utc_now()
    train, y_train, _ = load_split_cache(cache, "train")
    val, y_val, val_paths = load_split_cache(cache, "val")
    groups = params["features"]
    train = select_features(train, groups)
    val = select_features(val, groups)
    start = time.perf_counter()
    preprocessor = build_preprocessor(len(train), params["pca"], seed=seed)
    with threadpool_limits(limits=jobs, user_api="blas"):
        train_pca = preprocessor.fit_transform(train)
        val_pca = preprocessor.transform(val)
    if train_pca.shape[1] != params["pca"]:
        raise ValueError("PCA dimensions exceed available training samples")
    variance = float(train_pca.var(dtype=np.float64))
    if variance <= 0:
        raise ValueError("PCA features have zero variance")
    gamma = params["gamma_factor"] / (train_pca.shape[1] * variance)
    preprocess_seconds = time.perf_counter() - start
    cv = StratifiedKFold(5, shuffle=shuffle_folds, random_state=seed if shuffle_folds else None)
    svm = build_svm(params["c"], seed=seed, gamma=gamma, jobs=jobs, cache_size=512, cv=cv)
    start = time.perf_counter()
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        svm.fit(train_pca, y_train)
    fit_seconds = time.perf_counter() - start
    probabilities = np.zeros((len(val), len(CLASSES)), dtype=np.float32)
    probabilities[:, svm.classes_] = svm.predict_proba(val_pca)
    metrics = score(y_val, probabilities)
    settings = {**params, "calibration": "five-fold stratified " + ("shuffle" if shuffle_folds else "in order")}
    result = {
        **settings, "id": name, "gamma": gamma, "seed": seed, "train_images": len(train), "val_images": len(val),
        "started_utc": started, "preprocess_seconds": round(preprocess_seconds, 2),
        "fit_seconds": round(fit_seconds, 2), "scikit_learn": version("scikit-learn"), **metrics,
    }

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        staging = Path(directory) / name
        staging.mkdir()
        pipeline = make_pipeline(*[step for _, step in preprocessor.steps], svm)
        metadata = {
            "model": "classical", "classes": CLASSES, "features": list(groups), "image_size": IMAGE_SIZE,
            "val_acc": metrics["top1"], "train_images": len(train), "created": utc_now(),
        }
        joblib.dump({"pipeline": pipeline, "meta": metadata}, staging / "classical.joblib")
        write_json(staging / "config.json", {"model": "classical", "settings": settings, "seed": seed})
        np.savez_compressed(staging / "predictions.npz", paths=val_paths, classes=CLASSES,
                            y_true=y_val, y_pred=probabilities.argmax(1), probabilities=probabilities)
        write_json(staging / "metrics.json", result)
        staging.replace(target)
    return result


def score_seeded_trial(cache, study_dir, params, seed, jobs):
    trial = study_dir / "classical-multiseed" / "trials" / f"seed-{seed}"
    result = fit_trial(cache, trial, params, seed, jobs)
    artifact = trial / result["id"]
    test_dir = artifact / "test"
    completed = test_dir / "summary.json"
    if completed.is_file():
        return json.loads(completed.read_text(encoding="utf-8"))

    predictor = Predictor(artifact / "classical.joblib")
    features, labels, paths = load_split_cache(cache, "test")
    probabilities = predictor.probs_for_features(features)
    metrics = score(labels, probabilities)
    image_paths = [DATA_DIR / path for path in paths[::max(1, len(paths) // 60)]]
    metrics.update(latency_ms=round(latency_ms(predictor, image_paths), 2), params=predictor.param_count(),
                   size_mb=round(predictor.path.stat().st_size / 1e6, 2))
    row = {"model": "classical", "config_id": result["id"], "seed": seed, "test_images": len(labels),
           "test": metrics, "train_seconds": result["preprocess_seconds"] + result["fit_seconds"],
           "hardware": platform.processor() or platform.machine(),
           "artifact_dir": artifact.relative_to(study_dir).as_posix()}
    test_dir.mkdir(exist_ok=True)
    np.savez_compressed(test_dir / "predictions.npz", paths=paths, classes=CLASSES, y_true=labels,
                        y_pred=probabilities.argmax(1), probabilities=probabilities)
    write_json(completed, row)
    return row

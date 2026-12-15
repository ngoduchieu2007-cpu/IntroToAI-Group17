"""Train the classical model with the setting selected by vnfood.experiments.sweep: HSV and LBP descriptors,
PCA to 128 dimensions and a calibrated RBF SVM with C = 100. Checks it on the validation split.
"""

import datetime as dt
import time

import joblib
import numpy as np

from vnfood.config import CLASSES, checkpoint_path
from vnfood.data import list_split

from .features import IMAGE_SIZE, batch_features, select_features
from .model import fit_classifier

WORKERS = -1
FEATURES = ("HSV", "LBP")
SEED = 0


def log(msg):
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def train():
    train_items = list_split("train")
    val_items = list_split("val")

    log(f"classical: extracting features for {len(train_items)} train / {len(val_items)} val images")
    t0 = time.time()
    x_train = select_features(batch_features([p for p, _ in train_items], n_jobs=WORKERS), FEATURES)
    x_val = select_features(batch_features([p for p, _ in val_items], n_jobs=WORKERS), FEATURES)
    y_train = np.array([y for _, y in train_items])
    y_val = np.array([y for _, y in val_items])
    log(f"features {x_train.shape[1]}-d in {time.time() - t0:.0f}s, fitting SVM")

    t0 = time.time()
    clf = fit_classifier(x_train, y_train, seed=SEED)
    val_acc = float((clf.predict(x_val) == y_val).mean())
    log(f"fit in {time.time() - t0:.0f}s, val acc {val_acc:.4f}")

    meta = {
        "model": "classical",
        "classes": CLASSES,
        "features": list(FEATURES),
        "image_size": IMAGE_SIZE,
        "val_acc": val_acc,
        "train_images": len(train_items),
        "created": dt.datetime.now().isoformat(timespec="seconds"),
    }
    out = checkpoint_path("classical")
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": clf, "meta": meta}, out)
    log(f"saved {out}")
    return meta


if __name__ == "__main__":
    train()

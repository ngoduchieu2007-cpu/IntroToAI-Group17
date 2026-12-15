"""Duplicate photographs in 30VNFoods and their effect on the test accuracy of the released checkpoints.

Exact copies are files with the same SHA-256 hash. Near copies are the same photograph after resizing,
cropping or recompression: two photographs whose 64-bit difference hashes (from a 9 x 8 grayscale thumbnail)
differ in at most --max-distance bits. A test photograph "has a copy in Train" if any training photograph is an
exact or near copy of it. The checkpoints in checkpoints/ are then scored on all test photographs, without those
with a copy, and on those whose copies carry the same label or only another label.

    python -m vnfood.analysis.duplicates
    python -m vnfood.analysis.duplicates --skip-accuracy
"""

import argparse
import hashlib
import json
import warnings
from collections import defaultdict
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ..config import DATA_DIR, MODELS, RESULTS_DIR, SPLITS, checkpoint_path, device as pick_device
from ..data import list_split

SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def dhash(path, size=8):
    """64-bit difference hash: compares neighboring pixels of a 9 x 8 grayscale thumbnail."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def list_files(root):
    files = []
    for folder in SPLITS.values():
        for path in sorted((root / folder).glob("*/*")):
            if path.suffix.lower() in SUFFIXES:
                files.append({"split": folder, "label": path.parent.name, "path": path.relative_to(root).as_posix()})
    return files


def find_copies(root, max_distance):
    files = list_files(root)
    print(f"Hashing {len(files)} images", flush=True)
    sha, hashes = [], np.zeros(len(files), dtype=np.uint64)
    for i, f in enumerate(files):
        sha.append(hashlib.sha256((root / f["path"]).read_bytes()).hexdigest())
        hashes[i] = dhash(root / f["path"])
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}", flush=True)

    groups = defaultdict(list)
    for i, h in enumerate(sha):
        groups[h].append(i)
    exact = [g for g in groups.values() if len(g) > 1]
    conflicts = [g for g in exact if len({files[i]["label"] for i in g}) > 1]

    train = np.array([i for i, f in enumerate(files) if f["split"] == SPLITS["train"]])
    copies = {}
    for split in ("val", "test"):
        for i in (i for i, f in enumerate(files) if f["split"] == SPLITS[split]):
            dist = np.unpackbits(np.bitwise_xor(hashes[train], hashes[i]).view(np.uint8).reshape(-1, 8), axis=1).sum(1)
            near = train[dist <= max_distance]
            exact_ids = [j for j in groups[sha[i]] if files[j]["split"] == SPLITS["train"]]
            found = sorted(set(near.tolist()) | set(exact_ids))
            if found:
                copies[files[i]["path"]] = {"split": split, "label": files[i]["label"], "exact": bool(exact_ids),
                                            "copies": [files[j] for j in found]}
    return files, exact, conflicts, copies


def accuracy_effect(copies, device, workers, root=DATA_DIR):
    root = Path(root)
    items = list_split("test", root=root)
    paths = [p for p, _ in items]
    y = np.array([label for _, label in items])
    keys = [p.relative_to(root).as_posix() for p in paths]
    test_copies = {k: v for k, v in copies.items() if v["split"] == "test"}
    has_copy = np.array([k in test_copies for k in keys])
    same = np.array([k in test_copies and any(c["label"] == test_copies[k]["label"] for c in test_copies[k]["copies"])
                     for k in keys])
    other = has_copy & ~same
    out = {}
    for key in MODELS:
        if not checkpoint_path(key).exists():
            print(f"{key}: no checkpoint, skipped")
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = import_module(f"models.{key}.predict").Predictor(checkpoint_path(key), device)
            hit = pred.probs_for_paths(paths, workers=workers).argmax(1) == y
        groups = {"all": hit, "without_copies": hit[~has_copy],
                  "same_label_copies": hit[same], "other_label_copies": hit[other]}
        out[key] = {name: float(group.mean()) if group.size else None for name, group in groups.items()}
        scores = [f"{name}: {value:.2%}" if value is not None else f"{name}: n/a"
                  for name, value in out[key].items()]
        print(f"{key}: {'  '.join(scores)}", flush=True)
    return {"test_images": len(items), "with_copy": int(has_copy.sum()), "same_label": int(same.sum()),
            "other_label_only": int(other.sum()), "models": out}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--max-distance", type=int, default=4, help="Largest dHash distance counted as a copy")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "duplicates.json")
    parser.add_argument("--skip-accuracy", action="store_true", help="Only find the copies")
    parser.add_argument("--device")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    files, exact, conflicts, copies = find_copies(args.data, args.max_distance)
    test = [v for v in copies.values() if v["split"] == "test"]
    summary = {
        "images": len(files),
        "exact_groups": len(exact),
        "extra_exact_copies": sum(len(g) - 1 for g in exact),
        "exact_groups_with_conflicting_labels": len(conflicts),
        "val_with_train_copy": sum(v["split"] == "val" for v in copies.values()),
        "test_with_train_copy": len(test),
        "test_with_exact_train_copy": sum(v["exact"] for v in test),
    }
    print(json.dumps(summary, indent=1), flush=True)
    result = {**summary, "max_distance": args.max_distance,
              "conflicting_groups": [[files[i] for i in g] for g in conflicts], "copies": copies}
    if not args.skip_accuracy:
        result["accuracy"] = accuracy_effect(copies, pick_device(args.device), args.workers, root=args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")
    return result


if __name__ == "__main__":
    main()

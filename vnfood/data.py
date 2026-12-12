from pathlib import Path

from PIL import Image, ImageOps

from .config import CLASSES, DATA_DIR, SPLITS

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_split(split, root=None, limit_per_class=None):
    """Return [(path, label)] for a split, sorted so runs are reproducible."""
    root = Path(root or DATA_DIR) / SPLITS[split]
    if not root.is_dir():
        raise FileNotFoundError(f"{root} not found. Download the dataset first (see the README).")
    items = []
    for label, name in enumerate(CLASSES):
        folder = root / name
        if not folder.is_dir():
            continue
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if limit_per_class:
            files = files[:limit_per_class]
        items.extend((p, label) for p in files)
    if not items:
        raise FileNotFoundError(f"no images under {root}")
    return items


def load_image(path_or_file, size_hint=None):
    img = Image.open(path_or_file)
    if size_hint and img.format == "JPEG":
        # Let libjpeg decode at a reduced scale; much faster on large photos.
        img.draft("RGB", (size_hint, size_hint))
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


class FoodDataset:
    """(path, label) pairs as a PyTorch dataset: loads each image and applies a transform."""

    def __init__(self, items, transform, size_hint=None):
        self.items = items
        self.transform = transform
        self.size_hint = size_hint

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        return self.transform(load_image(path, self.size_hint)), label

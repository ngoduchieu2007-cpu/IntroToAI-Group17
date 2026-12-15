"""Cache deterministic validation and test images for CUDA evaluation."""

import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torchvision import transforms

from ..config import CLASSES, DATA_DIR
from ..data import FoodDataset, list_split
from .training import write_json


def prepare_cache(model, output, workers=8):
    """Store validation and test pixels using the standard evaluation transform."""
    output = Path(output)
    manifest = output / "manifest.json"
    if manifest.exists():
        current = json.loads(manifest.read_text(encoding="utf-8"))
        if current["model"] != model or current["version"] != 2:
            raise ValueError(f"Incompatible evaluation cache at {output}")
        return
    trainer = import_module(f"models.{model}.train")
    size = trainer.IMAGE_SIZE
    transform = transforms.Compose([*trainer.eval_transform().transforms[:-2], transforms.PILToTensor()])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        staging = Path(work) / "cache"
        staging.mkdir()
        for split in ("val", "test"):
            items = list_split(split)
            data = FoodDataset(items, transform, size * 2)
            generator = torch.Generator().manual_seed(0)
            loader = torch.utils.data.DataLoader(data, batch_size=16, num_workers=workers, generator=generator)
            array = np.lib.format.open_memmap(staging / f"{split}.npy", mode="w+", dtype=np.uint8,
                                              shape=(len(items), 3, size, size))
            start = 0
            for images, _ in loader:
                array[start:start + len(images)] = images.numpy()
                start += len(images)
            array.flush()
            del array
            write_json(staging / f"{split}.json", {
                "labels": [label for _, label in items],
                "paths": [path.relative_to(DATA_DIR).as_posix() for path, _ in items],
            })
            print(f"Cached {len(items)} {split} images", flush=True)
        write_json(staging / "manifest.json", {
            "version": 2, "model": model, "size": size, "classes": CLASSES,
        })
        staging.rename(output)


class ResidentBatches:
    """Normalize cached evaluation images on the target device."""

    def __init__(self, cache, model, split, device, batch_size, mean, std):
        if split not in ("val", "test"):
            raise ValueError("Training images must use online augmentation")
        cache = Path(cache)
        metadata = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        if metadata["version"] not in (1, 2) or metadata["model"] != model or metadata["classes"] != CLASSES:
            raise ValueError(f"Incompatible image cache for {model}")
        index = json.loads((cache / f"{split}.json").read_text(encoding="utf-8"))
        self.paths = index["paths"]
        self.labels = index["labels"]
        pixels = np.load(cache / f"{split}.npy", mmap_mode="c", allow_pickle=False)
        if metadata["version"] == 1:
            pixels = pixels[:, 0]
        if len(pixels) != len(self.paths) or len(pixels) != len(self.labels):
            raise ValueError(f"Incomplete image cache for {split}")
        self.images = torch.from_numpy(pixels).to(device)
        self.dataset = torch.tensor(self.labels, device=device)
        self.mean = torch.tensor(mean, device=device)[None, :, None, None]
        self.std = torch.tensor(std, device=device)[None, :, None, None]
        self.batch_size = batch_size
        self.channels_last = model != "mlp"

    def __len__(self):
        n = len(self.dataset)
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        layout = torch.channels_last if self.channels_last else torch.contiguous_format
        for start in range(0, len(self.dataset), self.batch_size):
            end = start + self.batch_size
            values = self.images[start:end].to(dtype=torch.float32, memory_format=layout)
            yield values.div_(255).sub_(self.mean).div_(self.std), self.dataset[start:end]


def gpu_validation_loader(model_name, dev, settings, mean, std):
    if dev.type != "cuda":
        raise ValueError("The GPU evaluation cache requires CUDA")
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    torch.cuda.set_per_process_memory_fraction(0.85, index)
    return ResidentBatches(settings.gpu_cache, model_name, "val", dev, 256, mean, std)


def evaluate_resident(model_name, predictor, cache, split, device):
    """Reload a saved checkpoint and evaluate cached pixels in order."""
    spec = import_module(f"models.{model_name}.model")
    data = ResidentBatches(cache, model_name, split, device, 256, spec.MEAN, spec.STD)
    with torch.inference_mode():
        output = torch.cat([predictor.model(images).float().softmax(dim=1) for images, _ in data])
    return data.paths, np.asarray(data.labels), output.cpu().numpy()

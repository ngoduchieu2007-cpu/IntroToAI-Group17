"""Convert the fine-tuned ResNet-50 for the static web page: writes web/model/resnet50.onnx and
web/model/resnet50.json (preprocessing settings and dish names).
"""

import argparse
import json
from pathlib import Path

import torch

from models.resnet50.model import IMAGE_SIZE, MEAN, STD, eval_transform
from models.resnet50.predict import Predictor

from .config import CLASSES, DISHES, ROOT, checkpoint_path

OUT_DIR = ROOT / "web" / "model"


def page_settings():
    """What the page needs besides the network: the same preprocessing as eval_transform, and the dish list."""
    resize = eval_transform().transforms[0].size
    return {
        "resize": resize,
        "crop": IMAGE_SIZE,
        "mean": list(MEAN),
        "std": list(STD),
        "dishes": [{"label": c, "name": DISHES[c][0], "about": DISHES[c][1]} for c in CLASSES],
    }


def export(model, out_dir):
    """Write <out_dir>/resnet50.onnx and resnet50.json for an eval-mode ResNet-50."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    program = torch.onnx.export(
        model.eval(), (example,), dynamo=True, input_names=["image"], output_names=["logits"], verbose=False
    )
    program.save(out_dir / "resnet50.onnx")
    (out_dir / "resnet50.json").write_text(json.dumps(page_settings(), ensure_ascii=False, indent=1) + "\n",
                                           encoding="utf-8", newline="\n")
    return out_dir / "resnet50.onnx"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=checkpoint_path("resnet50"))
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    if not args.checkpoint.exists():
        raise SystemExit(f"{args.checkpoint} not found. Run: python -m models.resnet50.train")
    model = Predictor(args.checkpoint, "cpu").model
    path = export(model, args.out)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB) and {path.with_suffix('.json').name}")


if __name__ == "__main__":
    main()

"""Single-image prediction latency of the checkpoints in checkpoints/, on CPU and, if present, on a CUDA GPU.

Each measurement is the median time of 50 single-image predictions after 5 warm-up predictions, from the file on
disk to the class probabilities (vnfood.benchmark.latency_ms), on the same 60 test photographs as the benchmark.
It is repeated --repeats times and the median repeat is reported. The classical model runs on CPU only.

    python -m vnfood.analysis.latency
    python -m vnfood.analysis.latency --devices cpu --repeats 1
"""

import argparse
import json
import platform
import warnings
from importlib import import_module
from pathlib import Path

import torch

from ..benchmark import hardware_name, latency_ms
from ..config import MODELS, RESULTS_DIR, checkpoint_path
from ..data import list_split


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--devices", nargs="+", choices=("cpu", "cuda"),
                        default=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "latency.json")
    args = parser.parse_args(argv)
    if "cuda" in args.devices and not torch.cuda.is_available():
        parser.error("no CUDA GPU found")

    paths = [p for p, _ in list_split("test")]
    sample = paths[:: max(1, len(paths) // 60)]
    result = {"hardware": {d: hardware_name(torch.device(d)) for d in args.devices},
              "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
              "python": platform.python_version(), "images": len(sample), "repeats": args.repeats, "models": {}}
    for key in args.models:
        for device in args.devices:
            if key == "classical" and device != "cpu":
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = import_module(f"models.{key}.predict").Predictor(checkpoint_path(key), device)
                runs = sorted(latency_ms(pred, sample) for _ in range(args.repeats))
            median = runs[len(runs) // 2]
            result["models"].setdefault(key, {})[device] = {"median_ms": round(median, 2),
                                                            "repeats_ms": [round(r, 2) for r in runs]}
            print(f"{key:10s} {device:4s} {median:7.1f} ms   repeats {', '.join(f'{r:.1f}' for r in runs)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")
    return result


if __name__ == "__main__":
    main()

"""Inference cost of models, written to results/resources.csv (one row per model and input size).

  native  1x1x896x1280: one databar-cropped image at full resolution (our protocol)
  paper   1x3x256x256: the baseline paper's squashed RGB input

Latency is sensitive to background load, so run this on an otherwise idle machine.

Usage:  python -m src.profile_models --models FPN-R50 DeepLabV3Plus-R50 UNet-R50 MONAI-UNet
"""

import argparse
import csv

import torch

from src.data import PROJECT_ROOT
from src.models import build_model
from src.provenance import code_version
from src.resources import FULL_IMAGE, profile

OUT = PROJECT_ROOT / "results" / "resources.csv"
INPUTS = {"native": FULL_IMAGE, "paper": (1, 3, 256, 256)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--inputs", nargs="+", default=["native", "paper"], choices=list(INPUTS))
    args = parser.parse_args()

    rows = {}
    if OUT.exists():
        with open(OUT, newline="") as f:
            rows = {(r["model"], r["input"]): r for r in csv.DictReader(f)}
    commit = code_version()["commit"]
    for name in args.models:
        for input_name in args.inputs:
            shape = INPUTS[input_name]
            model = build_model(name, in_channels=shape[1], pretrained=False, normalize=shape[1] == 1)
            stats = profile(model, shape)
            rows[(name, input_name)] = {"model": name, "input": input_name, "shape": "x".join(map(str, shape)),
                                        **{k: round(v, 3) if isinstance(v, float) else v for k, v in stats.items()},
                                        "cpu_threads_all": torch.get_num_threads(), "commit": commit}
            print(rows[(name, input_name)], flush=True)

    fields = list(dict.fromkeys(k for r in rows.values() for k in r))
    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows.values())


if __name__ == "__main__":
    main()

"""Inference cost of models, written to results/resources.csv (one row per model and input size).

  native  1x1x896x1280: one databar-cropped image at full resolution (our protocol). Models named
          "<model>@<scale>" downscale internally, so their native row includes the resizing.
  paper   1x3x256x256: the baseline paper's squashed RGB input

Models with train-time branches (MobileOne) are reparameterized first, as they would be deployed.
CPU peak memory comes from a fresh process that builds the model and runs one inference on one
thread: `cpu_peak_mb` is that process's peak working set (PyTorch runtime included) and
`cpu_inference_mb` how far it rose above the level just before the forward pass.

Latency is sensitive to background load, so run this on an otherwise idle machine.

Usage:  python -m src.profile_models --models FPN-R50 MONAI-UNet
        python -m src.profile_models --models MobileNetV3L-FPN@0.5 --inputs native
"""

import argparse
import csv
import json
import subprocess
import sys

import psutil
import torch
from timm.utils import reparameterize_model

from src.data import PROJECT_ROOT
from src.models import build_model
from src.provenance import code_version
from src.resources import FULL_IMAGE, profile, wait_for_ac_power

OUT = PROJECT_ROOT / "results" / "resources.csv"
INPUTS = {"native": FULL_IMAGE, "paper": (1, 3, 256, 256)}


def deployable(name: str, shape) -> torch.nn.Module:
    model = build_model(name, in_channels=shape[1], pretrained=False, normalize=shape[1] == 1)
    return reparameterize_model(model.eval())


def memory_probe(name: str, input_name: str):
    """Runs in its own process: prints the memory numbers as JSON."""
    torch.set_num_threads(1)
    shape = INPUTS[input_name]
    model, x = deployable(name, shape), torch.zeros(shape)
    process = psutil.Process()
    before = process.memory_info().rss
    with torch.no_grad():
        model(x)
    info = process.memory_info()
    peak = getattr(info, "peak_wset", None)  # Windows
    if peak is None:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux reports KiB
    print(json.dumps({"cpu_peak_mb": peak / 2**20, "cpu_inference_mb": max(peak - before, 0) / 2**20}))


def cpu_memory(name: str, input_name: str) -> dict:
    out = subprocess.run([sys.executable, "-m", "src.profile_models", "--memory-probe", name, input_name],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--inputs", nargs="+", default=["native", "paper"], choices=list(INPUTS))
    parser.add_argument("--missing-only", action="store_true", help="skip rows that already have CPU memory numbers")
    parser.add_argument("--memory-probe", nargs=2, metavar=("MODEL", "INPUT"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.memory_probe:
        return memory_probe(*args.memory_probe)

    rows = {}
    if OUT.exists():
        with open(OUT, newline="") as f:
            rows = {(r["model"], r["input"]): r for r in csv.DictReader(f)}
    commit = code_version()["commit"]
    for name in args.models:
        for input_name in args.inputs:
            if args.missing_only and rows.get((name, input_name), {}).get("cpu_peak_mb"):
                continue
            shape = INPUTS[input_name]
            wait_for_ac_power()
            stats = {**profile(deployable(name, shape), shape), **cpu_memory(name, input_name)}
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

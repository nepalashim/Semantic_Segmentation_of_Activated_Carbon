"""Re-times every row of results/resources.csv in several independent passes and replaces each
latency with its median across passes.

On 2026-11-10 FPN-R50 measured 7.3 s on one thread against 2.9 s in Phase 1, and the three
EfficientNet-B0 variants, which differ only in their weights, came out up to 4x apart. The main cause
is the laptop's hybrid CPU: an unpinned one-thread run lands on a performance, efficiency or
low-power core, about 2.5x apart. One-thread runs are therefore pinned to the fastest core
(`src.resources.cpu_latency_ms`), and each pass visits the models in a different order, so a slow
period of the machine hits one pass of a model, not all of them. Every pass is kept in
results/resources_passes.csv; resources.csv gets the median and the min-max range. Params, FLOPs and
memory are deterministic and are not re-measured.

Usage, plugged in and with the machine otherwise idle:
    python -m src.keep_awake .venv/Scripts/python.exe -m src.retime_models --passes 3
"""

import argparse
import csv
import random
import statistics
import time

import torch

from src.data import PROJECT_ROOT
from src.profile_models import INPUTS, OUT, deployable
from src.provenance import code_version
from src.resources import cpu_latency_ms, fastest_cpu, latency_ms, wait_for_ac_power

PASSES_OUT = PROJECT_ROOT / "results" / "resources_passes.csv"
TIMED = ["cpu_ms_1threads", "cpu_ms_allthreads", "gpu_ms"]
WITH_RANGE = ["cpu_ms_1threads", "cpu_ms_allthreads"]


def pass_order(names: list[str], p: int) -> list[str]:
    """Pass 0 in table order, pass 1 reversed, later passes shuffled (fixed seed)."""
    if p == 0:
        return list(names)
    if p == 1:
        return names[::-1]
    return random.Random(p).sample(names, len(names))


def time_model(name: str, shape) -> dict:
    model = deployable(name, shape)
    stats = {"cpu_ms_1threads": cpu_latency_ms(model, shape, 1),
             "cpu_ms_allthreads": cpu_latency_ms(model, shape, None)}
    if torch.cuda.is_available():
        stats["gpu_ms"] = latency_ms(model, shape, "cuda")
    return stats


def merge_passes(rows: list[dict], passes: list[dict]) -> list[dict]:
    """Each timed field of a row becomes the median over that model's passes, plus min and max."""
    for row in rows:
        mine = [q for q in passes if q["model"] == row["model"] and q["input"] == row["input"]]
        if not mine:
            continue
        for key in TIMED:
            values = [float(q[key]) for q in mine if q.get(key) not in (None, "")]
            if not values:
                continue
            row[key] = round(statistics.median(values), 3)
            if key in WITH_RANGE:
                row[f"{key}_min"], row[f"{key}_max"] = round(min(values), 3), round(max(values), 3)
        row["timing_passes"] = len(mine)
    return rows


def write_csv(path, rows: list[dict]):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--models", nargs="+", help="default: every row of resources.csv")
    args = parser.parse_args()

    with open(OUT, newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [(r["model"], r["input"]) for r in rows if not args.models or r["model"] in args.models]
    kept = []  # with --models, the other models' earlier passes stay in the passes file
    if args.models and PASSES_OUT.exists():
        with open(PASSES_OUT, newline="") as f:
            kept = [q for q in csv.DictReader(f) if q["model"] not in args.models]
    commit, cpu = code_version()["commit"], fastest_cpu()
    print(f"one-thread runs pinned to logical CPU {cpu}", flush=True)
    passes = []
    for p in range(args.passes):
        for name, input_name in pass_order(keys, p):
            wait_for_ac_power()
            stats = time_model(name, INPUTS[input_name])
            passes.append({"pass": p, "model": name, "input": input_name, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                           **{k: round(v, 3) for k, v in stats.items()}, "pinned_cpu": cpu, "commit": commit})
            print(passes[-1], flush=True)
        write_csv(PASSES_OUT, kept + passes)  # after every pass, so an interruption keeps the finished ones

    write_csv(OUT, merge_passes(rows, passes))
    print(f"wrote {OUT} and {PASSES_OUT}")


if __name__ == "__main__":
    main()

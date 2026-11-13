"""The pre-registered Phase 3 choices (RESEARCH_PLAN.md, Phase 3), from validation Dice only.

  --heavy-band   T* = the band target with the best mean validation Dice on TinyNetD-FPN; prints
                 "FPN-R50+band<T*>"
  --combined     model D = TinyNetD-FPN + each of +film / +kd whose mean validation Dice is at least
                 0.5 above TinyNetD-FPN's, at the cheapest resolution policy (native, uniform 1/2, or
                 a band) whose mean validation Dice is within 0.5 of the best policy; prints its name

The expected one-thread CPU time of a banded model is the mean over all images of the time at each
image's shrink factor (results/resources.csv rows of TinyNetD-FPN at full, 1/2 and 1/4 scale).
Every choice is also written to results/phase3_choices.json.
"""

import argparse
import csv
import glob
import json
import statistics

import torch

from src.data import PROJECT_ROOT, list_samples, pixel_sizes
from src.models import band_factor

STUDENT, HEAVY = "TinyNetD-FPN", "FPN-R50"
TARGETS = (10, 20, 40)
KEEP_MARGIN, POLICY_MARGIN = 0.5, 0.5  # Dice points
OUT = PROJECT_ROOT / "results" / "phase3_choices.json"


def mean_val_dice(model: str, runs: int = 15) -> float:
    paths = glob.glob(str(PROJECT_ROOT / "results" / "ours" / model / "cv5-f*_seed*.json"))
    values = [json.load(open(p))["best_val_dice"] for p in paths]
    if len(values) != runs:
        raise RuntimeError(f"{model}: {len(values)} runs, expected {runs}")
    return 100 * statistics.mean(values)


def one_thread_ms() -> dict[str, float]:
    with open(PROJECT_ROOT / "results" / "resources.csv", newline="") as f:
        return {r["model"]: float(r["cpu_ms_1threads"]) for r in csv.DictReader(f) if r["input"] == "native"}


def expected_ms(policy: str, ms: dict[str, float]) -> float:
    """Mean one-thread time over all images for a resolution policy: '', '@0.5' or '+band<T>'."""
    if not policy.startswith("+band"):
        return ms[STUDENT + policy]
    nm = [pixel_sizes()[s["name"]] for s in list_samples()]  # the 127 unique images
    factors = band_factor(torch.tensor(nm), float(policy.removeprefix("+band")))
    at = {1.0: ms[STUDENT], 0.5: ms[f"{STUDENT}@0.5"], 0.25: ms[f"{STUDENT}@0.25"]}
    return statistics.mean(at[f] for f in factors.tolist())


def heavy_band() -> str:
    val = {t: mean_val_dice(f"{STUDENT}+band{t}") for t in TARGETS}
    best = max(val, key=val.get)
    record("heavy_band", {"validation_dice": val, "target": best})
    return f"{HEAVY}+band{best}"


def combined() -> str:
    base = mean_val_dice(STUDENT)
    kept = {m: mean_val_dice(f"{STUDENT}+{m}") for m in ("film", "kd")}
    mods = [m for m, v in kept.items() if v >= base + KEEP_MARGIN]
    ms = one_thread_ms()
    policies = {"": base, "@0.5": mean_val_dice(f"{STUDENT}@0.5"), **{f"+band{t}": mean_val_dice(f"{STUDENT}+band{t}") for t in TARGETS}}
    best = max(policies.values())
    eligible = [p for p, v in policies.items() if v >= best - POLICY_MARGIN]
    policy = min(eligible, key=lambda p: expected_ms(p, ms))
    if policy == "@0.5":
        name = STUDENT + "@0.5" + "".join(f"+{m}" for m in mods)
    else:
        name = STUDENT + "".join(f"+{m}" for m in mods) + policy
    record("combined", {"baseline_validation_dice": base, "modifier_validation_dice": kept, "kept": mods,
                        "policy_validation_dice": policies, "policy_expected_ms": {p: expected_ms(p, ms) for p in policies},
                        "policy": policy or "native", "model": name})
    return name


def record(key: str, value: dict):
    choices = json.loads(OUT.read_text()) if OUT.exists() else {}
    choices[key] = value
    OUT.write_text(json.dumps(choices, indent=1))


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--heavy-band", action="store_true")
    group.add_argument("--combined", action="store_true")
    args = parser.parse_args()
    print(heavy_band() if args.heavy_band else combined())


if __name__ == "__main__":
    main()

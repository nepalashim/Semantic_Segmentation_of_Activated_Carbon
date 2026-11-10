"""Phase 2 tables (results/phase2_summary.md) and the shortlist for the input-resolution sweep.

For each model: inference cost (results/resources.csv, full 1280x896 input), accuracy on leak-free
cv5 with our recipe (folds x seeds), filtered pore metrics (results/pore_filter.csv), training cost,
the success criteria it meets (RESEARCH_PLAN.md section 3), and whether it is on the Pareto front.
Phase 1's heavy models and the classical methods are included for reference.

Seeds 1 and 2 run only for 10 models (results/phase2_seed_set.txt), fixed once seed 0 is complete: the
10 best by seed-0 validation Dice, of which at least 3 have <= 1 M parameters.

The shortlist (results/phase2_shortlist.txt) is chosen on validation Dice only, never on test scores:
the three Phase 2 models with the highest mean validation Dice, plus the best one with at most 1 M
parameters if it is not among them. Each is then trained at 1/2 and 1/4 input resolution.

Usage:  python -m src.summarize_phase2
"""

import csv
import json

import numpy as np

from src.data import PROJECT_ROOT
from src.models import PHASE1_MODELS, PHASE2_MODELS, parse_name
from src.summarize import holm, load, paired_test, per_image_dice, pm

RESULTS = PROJECT_ROOT / "results"
OUT = RESULTS / "phase2_summary.md"
SHORTLIST = RESULTS / "phase2_shortlist.txt"
SEED_SET = RESULTS / "phase2_seed_set.txt"
REFERENCE = "FPN-R50"
HEAVY = ("FPN-R50", "DeepLabV3Plus-R50", "UNet-R50")
MAX_PARAMS, MAX_CPU_MS, MAX_TRAIN_MIN = 1e6, 1000, 4.0
OURS = (lambda r: r["test"], lambda r: r["per_image"])
FAMILIES = (  # (label, test on the model name), first match wins
    ("Input resolution", lambda n: "@" in n),
    ("Phase 1 reference", lambda n: n in PHASE1_MODELS),
    ("Width-scaled U-Net, scratch", lambda n: n.startswith("MONAI-UNet")),
    ("Decoder variant", lambda n: n in ("MobileNetV3L-FPN128", "MobileNetV3L-FPN256", "MobileNetV3L-UNet")),
    ("Pretraining variant", lambda n: n.startswith("EfficientNetB0-FPN-")),
    ("Mobile hybrid + slim FPN", lambda n: n.startswith("MobileViT")),
    ("Mobile CNN + slim FPN", lambda n: n.endswith("-FPN")),
    ("Efficient transformer", lambda n: n.startswith("SegFormer")),
    ("Purpose-built tiny", lambda n: True),
)


def family(name: str) -> str:
    return next(label for label, test in FAMILIES if test(name))


def pareto(points: dict[str, tuple[float, float]]) -> set[str]:
    """Names not dominated in (cost, score): nothing else is at least as cheap and as good, and better in one."""
    return {n for n, (c, s) in points.items()
            if not any(c2 <= c and s2 >= s and (c2 < c or s2 > s) for m, (c2, s2) in points.items() if m != n)}


def seed_set(val_dice: dict[str, float], params: dict[str, float], k: int = 10, min_small: int = 3) -> list[str]:
    """Models that get seeds 1 and 2: the k best by validation Dice, of which at least `min_small` have
    <= 1 M params (the best small models replace the lowest-ranked large ones if needed)."""
    ranked = sorted(val_dice, key=val_dice.get, reverse=True)
    small = [n for n in ranked if params.get(n, float("inf")) <= MAX_PARAMS][:min_small]
    picks = ranked[:k]
    for n in small:
        if n not in picks:
            drop = next(m for m in reversed(picks) if m not in small)
            picks.remove(drop)
            picks.append(n)
    return sorted(picks, key=ranked.index)


def shortlist(val_dice: dict[str, float], params: dict[str, float], k: int = 3) -> list[str]:
    ranked = sorted(val_dice, key=val_dice.get, reverse=True)
    picks = ranked[:k]
    small = [n for n in ranked if params.get(n, float("inf")) <= MAX_PARAMS]
    if small and small[0] not in picks:
        picks.append(small[0])
    return picks


def main():
    with open(RESULTS / "resources.csv", newline="") as f:
        cost = {r["model"]: r for r in csv.DictReader(f) if r["input"] == "native"}
    filtered = {}
    if (RESULTS / "pore_filter.csv").exists():
        with open(RESULTS / "pore_filter.csv", newline="") as f:
            filtered = {r["method"]: r for r in csv.DictReader(f) if r["min_area"] == "cross-fitted"}
    runs = load("ours/*/cv5-f*_seed*.json")
    classical = load("classical/*/cv5-f*.json")
    groups = json.loads((PROJECT_ROOT / "splits" / "groups.json").read_text())

    models = [m for m in PHASE1_MODELS + PHASE2_MODELS if runs.get(m)]
    models += sorted(m for m in runs if "@" in m)
    order = [label for label, _ in FAMILIES]
    models.sort(key=lambda m: (order.index(family(m)), float(cost[m]["params"]) if m in cost else runs[m][0]["params"]))
    dice = {m: float(np.mean([r["test"]["dice_mean"] for r in runs[m]])) * 100 for m in models}
    target = 0.97 * max(dice[m] for m in HEAVY if m in dice) if any(m in dice for m in HEAVY) else float("nan")

    scores = {m: per_image_dice(runs[m], OURS[1]) for m in models}
    tests = {m: paired_test(scores[m], scores[REFERENCE], groups) for m in models if m != REFERENCE and REFERENCE in scores}
    tests = {m: t for m, t in tests.items() if t}
    adjusted = dict(zip(tests, holm([t["p_groups"] for t in tests.values()])))

    def meets(m):
        c, flags = cost.get(m), []
        train_min = np.mean([r["train_seconds"] for r in runs[m]]) / 60
        flags.append("Dice" if dice[m] >= target else "")
        flags.append("params" if c and float(c["params"]) <= MAX_PARAMS else "")
        flags.append("CPU" if c and float(c["cpu_ms_1threads"]) < MAX_CPU_MS else "")
        flags.append("train" if train_min <= MAX_TRAIN_MIN else "")
        met = [f for f in flags if f]
        return "**all**" if len(met) == 4 else ", ".join(met) or "none"

    latency = {m: (float(cost[m]["cpu_ms_1threads"]), dice[m]) for m in models if m in cost}
    size = {m: (float(cost[m]["params"]), dice[m]) for m in models if m in cost}
    for method, rs in classical.items():
        latency[method] = (float(np.mean([r.get("cpu_ms_per_image", 1000 * r.get("cpu_s_per_image", np.nan)) for r in rs])),
                           float(np.mean([r["test"]["dice_mean"] for r in rs])) * 100)
    front_latency, front_size = pareto(latency), pareto(size)

    lines = ["# Phase 2 summary", "",
             f"Leak-free cv5, our recipe; ± = std across runs (folds × seeds). Costs at 1280×896 on the laptop CPU "
             f"(one thread, and all {next(iter(cost.values()))['cpu_threads_all'] if cost else '?'} threads). "
             f"Success criteria (RESEARCH_PLAN.md section 3): Dice ≥ {target:.1f} (97% of the best heavy model), "
             f"≤ 1 M params, < 1 s on one CPU thread, ≤ 4 min training. Δ = paired difference to {REFERENCE} on "
             f"per-image Dice, with a 95% interval bootstrapped over zoom series and Holm-corrected p over series. "
             f"Front: on the Pareto front of Dice vs one-thread CPU time (L) or vs params (P).", "",
             "| Model | Family | Params (M) | GFLOPs | CPU ms (1 / all) | CPU peak MB (rise) | Dice | Val Dice "
             f"| Δ vs {REFERENCE} | p | Pore F1 filtered | Porosity err (pp) | Train min | Train Wh | Runs | Meets | Front |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        c, rs, t = cost.get(m), runs[m], tests.get(m)
        cost_cells = (f"{float(c['params']) / 1e6:.3f} | {float(c['gflops']):.1f} | {float(c['cpu_ms_1threads']):.0f} / "
                      f"{float(c['cpu_ms_allthreads']):.0f} | " + (f"{float(c['cpu_peak_mb']):.0f} ({float(c['cpu_inference_mb']):.0f})"
                                                                  if c.get("cpu_peak_mb") else "–")
                      if c else f"{rs[0]['params'] / 1e6:.3f} | – | – | –")
        delta = f"{t['diff']:+.1f} ({t['interval'][0]:+.1f} to {t['interval'][1]:+.1f})" if t else "–"
        p = f"{adjusted[m]:.2g}" if m in adjusted else "–"
        f1 = f"{float(filtered[m]['pore_f1']):.1f}" if m in filtered else "–"
        front = "".join(k for k, s in (("L", front_latency), ("P", front_size)) if m in s) or "–"
        lines.append(f"| {m} | {family(m)} | {cost_cells} | {pm(r['test']['dice_mean'] for r in rs)} "
                     f"| {pm(r['best_val_dice'] for r in rs)} | {delta} | {p} | {f1} "
                     f"| {pm((r['test']['porosity_abs_err_pp'] for r in rs), scale=1, digits=2)} "
                     f"| {pm((r['train_seconds'] for r in rs), scale=1 / 60, digits=1)} "
                     f"| {pm((r['train_wh'] for r in rs), scale=1, digits=2)} | {len(rs)} | {meets(m)} | {front} |")

    lines += ["", "## Classical methods (reference)", "", "| Method | Dice | Pore F1 filtered | CPU ms (1 thread) | Front |", "|---|---|---|---|---|"]
    for method, rs in sorted(classical.items()):
        f1 = f"{float(filtered[method]['pore_f1']):.1f}" if method in filtered else "–"
        lines.append(f"| {method} | {pm(r['test']['dice_mean'] for r in rs)} | {f1} | {latency[method][0]:.0f} "
                     f"| {'L' if method in front_latency else '–'} |")

    base_models = [m for m in PHASE2_MODELS if runs.get(m)]
    val = {m: float(np.mean([r["best_val_dice"] for r in runs[m]])) for m in base_models}
    params = {m: float(cost[m]["params"]) if m in cost else runs[m][0]["params"] for m in base_models}
    seed0 = {m: [r for r in runs.get(m, []) if r["seed"] == 0] for m in PHASE2_MODELS}
    if not SEED_SET.exists() and all(len(rs) == 5 for rs in seed0.values()):  # frozen once seed 0 is complete
        val0 = {m: float(np.mean([r["best_val_dice"] for r in rs])) for m, rs in seed0.items()}
        SEED_SET.write_text("\n".join(seed_set(val0, params)) + "\n")
    if SEED_SET.exists():
        chosen = SEED_SET.read_text().split()
        lines += ["", "## Models with seeds 1 and 2 (chosen on seed-0 validation Dice)", "",
                  "The other Phase 2 models have one seed (5 runs), so their intervals are wider.", "",
                  "| Model | Params (M) |", "|---|---|"]
        lines += [f"| {m} | {params[m] / 1e6:.3f} |" for m in chosen]
    picks = shortlist(val, params)
    SHORTLIST.write_text("\n".join(picks) + "\n")
    lines += ["", "## Shortlist for the input-resolution sweep (validation Dice only)", "",
              "| Model | Mean validation Dice | Params (M) |", "|---|---|---|"]
    lines += [f"| {m} | {100 * val[m]:.1f} | {params[m] / 1e6:.3f} |" for m in picks]
    resolution = sorted({parse_name(m)[0] for m in runs if "@" in m})
    if resolution:
        lines += ["", "## Input resolution: Dice and one-thread CPU time at each scale", "",
                  "| Model | 1 | 1/2 | 1/4 |", "|---|---|---|---|"]
        for base in resolution:
            cells = []
            for name in (base, f"{base}@0.5", f"{base}@0.25"):
                d = f"{dice[name]:.1f}" if name in dice else "–"
                ms = f"{float(cost[name]['cpu_ms_1threads']):.0f} ms" if name in cost else "–"
                cells.append(f"{d} · {ms}")
            lines.append(f"| {base} | " + " | ".join(cells) + " |")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(PROJECT_ROOT)}; shortlist: {', '.join(picks)}")


if __name__ == "__main__":
    main()

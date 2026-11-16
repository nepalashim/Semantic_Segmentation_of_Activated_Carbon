"""Phase 5 summary: learning curves and RQ5 (results/phase5_summary.md, results/figures/phase5_learning_curves.png).

Scores every run of src/learning_curve.py with Phase 4's pipeline (src/phase4_filter.py), in two read-outs:
  labels-only   final weights, Phase 4's speck filter for the same model and fold (the primary read-out)
  +validation   best-validation weights, speck filter chosen on the run's own validation images
and, to split the difference between them into weights and filter (exploratory, added after the results):
  best_phase4   best-validation weights, Phase 4's speck filter
Per-run scores are cached in results/phase5_scores.json, so a re-run only scores new runs. Per test image,
values are averaged over the draws (pore counts summed, for pooled pore F1). Decision rules:
RESEARCH_PLAN.md, Phase 5 (fixed before any run).

Usage:  python -m src.summarize_phase5 [--root results/phase5] [--rescore]
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from joblib import Parallel, delayed
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import PROJECT_ROOT, list_samples, load_mask, pixel_sizes  # noqa: E402
from src.learning_curve import OUT as RUNS, SPLIT  # noqa: E402
from src.metrics import dice_iou  # noqa: E402
from src.phase4_filter import COLS, C, OUT_JSON as FILTER_JSON, SETTINGS, choose, f1, f1_interval, labels_of, score_image  # noqa: E402
from src.splits import load_fold  # noqa: E402
from src.summarize import holm, series_interval  # noqa: E402
from src.summarize_phase4 import BLUE, INK, MUTED, ORANGE, paired  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
OUT, SCORES, FIGURE = RESULTS / "phase5_summary.md", RESULTS / "phase5_scores.json", RESULTS / "figures" / "phase5_learning_curves.png"
TINY, HEAVY = "TinyNetD-FPN", "FPN-R50"
COLOURS = {TINY: ORANGE, HEAVY: BLUE}  # as in the Phase 4 figures
SHORT = {TINY: "Tiny", HEAVY: "FPN-R50"}
READOUTS = {"labels_only": "labels only", "with_val": "+ validation"}
SCORED = (*READOUTS, "best_phase4")
HOURS_PER_IMAGE = 0.75  # the authors' 45 min per image
MARGIN = 3.0  # Dice points: RQ5's "within ~3 points" and the label-scarcity caveat


def image_scores(path: Path, gt: dict, nm: float, settings) -> tuple[float, np.ndarray]:
    """Dice of the unfiltered mask and Phase 4's count rows (one per setting) of one image."""
    pred, raw = np.asarray(Image.open(path)) > 0, gt["raw"]
    dice = dice_iou(int((pred & raw).sum()), int((pred & ~raw).sum()), int((~pred & raw).sum()))[0]
    return dice, score_image(path, gt, nm, settings)


def score_run(pred_dir: Path, fold: int, phase4_choice, gts: dict, nm: dict, n_jobs: int, readouts=SCORED) -> dict:
    parts = load_fold(SPLIT, fold)
    scores = lambda state, role, settings: Parallel(n_jobs)(delayed(image_scores)(
        pred_dir / state / role / f"{n}.png", gts[n], nm[n], settings) for n in parts[role])

    def readout(state: str, setting) -> dict:
        result = scores(state, "test", [setting])
        return {"filter": list(setting), "names": parts["test"], "dice": [d for d, _ in result],
                "rows": [r[0].tolist() for _, r in result]}

    out = {}
    if "labels_only" in readouts:
        out["labels_only"] = readout("final", phase4_choice)
    if "with_val" in readouts:
        out["with_val"] = readout("best", SETTINGS[choose(np.stack([r for _, r in scores("best", "val", SETTINGS)]))["any"]])
    if "best_phase4" in readouts:
        out["best_phase4"] = readout("best", phase4_choice)
    return out


def load_runs(root: Path) -> list[dict]:
    """Run records (src/learning_curve.py) without their per-epoch history."""
    runs = []
    for path in sorted(root.glob("*/cv5-f*_n*_d*.json")):
        r = json.loads(path.read_text())
        runs.append({k: r[k] for k in ("model", "fold", "draw", "size", "train_seconds", "train_wh", "ac_power", "best_epoch")}
                    | {"tag": path.stem, "pred": path.parent / "pred" / path.stem})
    return runs


def collect(entries: list[tuple[dict, dict]]) -> dict:
    """Per-image draw averages from (run, read-out scores) pairs of one model, size and read-out."""
    dice, rows, porosity, draws = {}, {}, {}, {}
    for run, s in entries:
        for name, d, r in zip(s["names"], s["dice"], s["rows"]):
            dice.setdefault(name, []).append(d)
            rows.setdefault(name, []).append(r)
            porosity.setdefault(name, []).append(abs(r[C["porosity_err"]]))
            draws.setdefault(run["draw"], []).append(d)
    return {"dice": {n: float(np.mean(v)) for n, v in dice.items()},
            "rows": {n: np.sum(v, axis=0) for n, v in rows.items()},
            "porosity": {n: float(np.mean(v)) for n, v in porosity.items()},
            "draw_dice": {d: float(np.mean(v)) for d, v in sorted(draws.items())},
            "runs": len(entries)}


def pooled_f1(c: dict, groups: dict, other: dict | None = None) -> tuple[float, list[float]]:
    """Pooled pore F1 (points) of c and its series-bootstrap interval, or of c - other on shared images."""
    names = sorted(set(c["rows"]) & set(other["rows"])) if other else sorted(c["rows"])
    ids = np.array([groups[n] for n in names])
    a = np.stack([c["rows"][n] for n in names])
    b = None if other is None else np.stack([other["rows"][n] for n in names])
    value = 100 * float(f1(a)[2]) - (0 if b is None else 100 * float(f1(b)[2]))
    return value, f1_interval(a, b, ids)


def mean_interval(values: dict, groups: dict, scale: float = 100.0) -> tuple[float, list[float]]:
    names = sorted(values)
    v = scale * np.array([values[n] for n in names])
    return float(v.mean()), series_interval(v, np.array([groups[n] for n in names]))


def fmt(value: float, interval: list[float], digits: int = 1, sign: bool = False) -> str:
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    return f"{f.format(value)} ({f.format(interval[0])} to {f.format(interval[1])})"


def size_label(size, mean_all: float) -> str:
    return f"all ({mean_all:.0f})" if size == "all" else str(size)


def curve_table(curves: dict, model: str, readout: str, groups: dict, mean_all: float) -> list[str]:
    sizes = curves[model][readout]
    full = sizes.get("all")
    lines = [f"**{SHORT[model]}, {READOUTS[readout]}**", "",
             "| Training images | Annotator hours | Runs | Dice | Dice by draw | Dice deficit to all | Pore F1 | "
             "Pore F1 deficit to all | Porosity MAE (pp) |", "|---|---|---|---|---|---|---|---|---|"]
    for size, c in sizes.items():
        n = mean_all if size == "all" else size
        dice = fmt(*mean_interval(c["dice"], groups))
        by_draw = " / ".join(f"{100 * v:.1f}" for v in c["draw_dice"].values())
        pore = fmt(*pooled_f1(c, groups))
        if full is None or size == "all":
            deficit = pore_deficit = "—"
        else:
            t = paired(full["dice"], c["dice"], groups, 100)
            deficit = f"{t['diff']:+.1f} ({t['interval'][0]:+.1f} to {t['interval'][1]:+.1f})"
            pore_deficit = fmt(*pooled_f1(full, groups, c), sign=True)
        lines.append(f"| {size_label(size, mean_all)} | {n * HOURS_PER_IMAGE:.0f} | {c['runs']} | {dice} | {by_draw} | "
                     f"{deficit} | {pore} | {pore_deficit} | {100 * np.mean(list(c['porosity'].values())):.2f} |")
    return lines


def rq5_decision(curves: dict, groups: dict) -> list[str]:
    sizes = curves.get(TINY, {}).get("labels_only", {})
    if "all" not in sizes:
        return ["RQ5 needs the TinyNetD-FPN runs on all training images; not decided yet."]
    reached = None
    for size in sorted(s for s in sizes if s != "all"):
        t = paired(sizes["all"]["dice"], sizes[size]["dice"], groups, 100)
        if t["interval"][1] < MARGIN:
            reached = size
            break
    verdict = ("supported" if reached is not None and reached <= 20 else "partly supported" if reached == 40
               else "not supported")
    found = (f"the smallest set whose labels-only Dice deficit to all has an upper bound below {MARGIN:g} points "
             f"is **{reached} images** ({reached * HOURS_PER_IMAGE:.0f} annotator hours)" if reached is not None else
             f"no subset has a labels-only Dice deficit with an upper bound below {MARGIN:g} points")
    return [f"**RQ5: {verdict}.** Under the pre-registered rule, {found}."]


def readout_section(curves: dict, groups: dict, mean_all: float) -> list[str]:
    lines = ["## What the validation images add", "",
             "+validation minus labels-only on the same runs (points): best-validation weights and a validation-chosen "
             "filter against final weights and Phase 4's filter. The pore F1 difference is split (exploratory, added "
             "after the results) into the weights' part (best-validation minus final weights, both with Phase 4's "
             "filter) and the filter's part (validation-chosen minus Phase 4's filter, both on best-validation weights). "
             "Dice is unfiltered, so all of its difference comes from the weights.", "",
             "| Model | Training images | Dice difference | Pore F1 difference | from the weights | from the filter |",
             "|---|---|---|---|---|---|"]
    for model, readouts in curves.items():
        if not set(SCORED) <= set(readouts):
            continue
        for size in readouts["labels_only"]:
            a, b, mid = readouts["with_val"].get(size), readouts["labels_only"][size], readouts["best_phase4"].get(size)
            if a is None or mid is None:
                continue
            t = paired(a["dice"], b["dice"], groups, 100)
            lines.append(f"| {SHORT[model]} | {size_label(size, mean_all)} | "
                         f"{t['diff']:+.1f} ({t['interval'][0]:+.1f} to {t['interval'][1]:+.1f}) | "
                         f"{fmt(*pooled_f1(a, groups, b), sign=True)} | {fmt(*pooled_f1(mid, groups, b), sign=True)} | "
                         f"{fmt(*pooled_f1(a, groups, mid), sign=True)} |")
    return lines


def gap_section(curves: dict, groups: dict, mean_all: float) -> list[str]:
    if not all(m in curves for m in (TINY, HEAVY)):
        return ["## Tiny vs FPN-R50", "", "Needs both models' runs; not yet available."]
    lines = ["## Tiny vs FPN-R50", "",
             "FPN-R50 minus Tiny on the same subsets, labels-only read-out. Gap change: the Dice gap at that size "
             "minus the gap with all images (Holm over the sizes ≤ 20).", "",
             "| Training images | Dice gap | Pore F1 gap | Dice gap change vs all |", "|---|---|---|---|"]
    tiny, heavy = curves[TINY]["labels_only"], curves[HEAVY]["labels_only"]
    shared = [s for s in heavy if s in tiny]
    gap = {s: {n: heavy[s]["dice"][n] - tiny[s]["dice"][n] for n in set(heavy[s]["dice"]) & set(tiny[s]["dice"])}
           for s in shared}
    changes = {s: paired(gap[s], gap["all"], groups, 100) for s in shared if s != "all" and "all" in gap}
    adjusted = dict(zip(changes, holm([t["p"] for t in changes.values()]))) if changes else {}
    caveat = []
    for s in shared:
        t = paired(heavy[s]["dice"], tiny[s]["dice"], groups, 100)
        change = "—"
        if s in changes:
            c = changes[s]
            change = f"{c['diff']:+.1f} ({c['interval'][0]:+.1f} to {c['interval'][1]:+.1f}), Holm p = {adjusted[s]:.3f}"
            if s <= 20 and c["diff"] >= MARGIN and c["interval"][0] > 0:
                caveat.append(s)
        lines.append(f"| {size_label(s, mean_all)} | {t['diff']:+.1f} ({t['interval'][0]:+.1f} to {t['interval'][1]:+.1f}) | "
                     f"{fmt(*pooled_f1(heavy[s], groups, tiny[s]), sign=True)} | {change} |")
    lines += ["", (f"**Label-scarcity caveat applies** (pre-registered rule) at {', '.join(map(str, caveat))} images."
                   if caveat else "**No label-scarcity caveat** under the pre-registered rule: at no size ≤ 20 does the "
                   f"Dice gap exceed the gap with all images by ≥ {MARGIN:g} points with an interval above 0.")]
    return lines


def cost_section(runs: list[dict]) -> list[str]:
    lines = ["## Training cost", "", "Every run has the same number of steps, so cost does not depend on the subset size. "
             "Median per run; the first run of each queue also pays about 2 min of cuDNN tuning.", "",
             "| Model | Runs | Minutes | Wh | Runs on AC at start and end |", "|---|---|---|---|---|"]
    for model in dict.fromkeys(r["model"] for r in runs):
        rs = [r for r in runs if r["model"] == model]
        wh = [r["train_wh"] for r in rs if r["train_wh"] is not None]
        on_ac = sum(r["ac_power"]["start"] and r["ac_power"]["end"] for r in rs)
        lines.append(f"| {SHORT.get(model, model)} | {len(rs)} | {np.median([r['train_seconds'] for r in rs]) / 60:.1f} | "
                     f"{np.median(wh) if wh else float('nan'):.1f} | {on_ac} of {len(rs)} |")
    return lines


def figure(curves: dict, groups: dict, mean_all: float, path: Path):
    panels = [("Test Dice (%)", lambda c: mean_interval(c["dice"], groups)),
              ("Pore F1 (%)", lambda c: pooled_f1(c, groups)),
              ("Porosity error (pp)", lambda c: mean_interval(c["porosity"], groups))]
    x_of = lambda s: mean_all if s == "all" else s
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for ax, (title, measure) in zip(axes, panels):
        for model, readouts in curves.items():
            for readout, style in (("labels_only", "-"), ("with_val", "--")):
                sizes = readouts.get(readout, {})
                if not sizes:
                    continue
                xs = [x_of(s) for s in sizes]
                values = [measure(c) for c in sizes.values()]
                ys = [v for v, _ in values]
                label = f"{SHORT[model]}, {READOUTS[readout]}"
                ax.plot(xs, ys, color=COLOURS[model], ls=style, lw=2 if style == "-" else 1.2, marker="o" if style == "-" else None,
                        ms=4, label=label, alpha=1 if style == "-" else 0.8)
                if style == "-":
                    ax.fill_between(xs, [i[0] for _, i in values], [i[1] for _, i in values], color=COLOURS[model], alpha=0.12, lw=0)
        ticks = sorted({x_of(s) for r in curves.values() for c in r.values() for s in c})
        ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{'all' if t == mean_all else int(t)}\n{t * HOURS_PER_IMAGE:.0f} h" for t in ticks])
        ax.minorticks_off()
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("Training images (annotator hours)", fontsize=8, color=MUTED)
        ax.tick_params(labelsize=7, colors=MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(names), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=RUNS)
    parser.add_argument("--rescore", action="store_true", help="score every run again")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--scores", type=Path, default=SCORES)
    parser.add_argument("--figure", type=Path, default=FIGURE)
    args = parser.parse_args()
    nm, groups = pixel_sizes(), json.loads((PROJECT_ROOT / "splits" / "groups.json").read_text())
    phase4 = json.loads(FILTER_JSON.read_text())["models"]
    runs = load_runs(args.root)
    saved = {} if args.rescore or not args.scores.exists() else json.loads(args.scores.read_text())["runs"]
    missing = lambda r: [k for k in SCORED if k not in saved.get(r["model"], {}).get(r["tag"], {})]
    todo = [r for r in runs if missing(r)]
    if todo:
        needed = {n for r in todo for role in ("val", "test") for n in load_fold(SPLIT, r["fold"])[role]}
        samples = [s for s in list_samples() if s["name"] in needed]
        gts = dict(zip([s["name"] for s in samples], Parallel(args.jobs)(
            delayed(labels_of)(load_mask(s["mask"]), nm[s["name"]]) for s in samples)))
        for r in todo:
            choice = tuple(phase4[r["model"]]["choices"][r["fold"]]["any"])
            saved.setdefault(r["model"], {}).setdefault(r["tag"], {}).update(
                score_run(r["pred"], r["fold"], choice, gts, nm, args.jobs, missing(r)))
            args.scores.write_text(json.dumps({"cols": COLS, "runs": saved}))  # after every run: resumable
            print(f"scored {r['model']} {r['tag']}", flush=True)

    curves = {}
    for model in dict.fromkeys(r["model"] for r in runs):
        for readout in SCORED:
            entries = {}
            for r in runs:
                if r["model"] == model:
                    entries.setdefault(r["size"], []).append((r, saved[model][r["tag"]][readout]))
            order = sorted((s for s in entries if s != "all")) + (["all"] if "all" in entries else [])
            curves.setdefault(model, {})[readout] = {s: collect(entries[s]) for s in order}
    mean_all = float(np.mean([len(load_fold(SPLIT, k)["train"]) for k in range(5)]))

    lines = ["# Phase 5 summary: learning curves", "",
             "Generated by `src/summarize_phase5.py` from the runs of `src/learning_curve.py` (scores cached in "
             "`results/phase5_scores.json`). Test images of all five cv5 folds; per image, the mean over the draws "
             "(3 per size; the \"all\" draws differ only in seed). Intervals: 95% bootstrap over zoom series. Pore F1: "
             "pooled over images and draws. Annotator hours: 45 min per image (the authors' figure).", "",
             "## RQ5", "", *rq5_decision(curves, groups), "", "## Learning curves", ""]
    for model in curves:
        for readout in READOUTS:
            lines += curve_table(curves, model, readout, groups, mean_all) + [""]
    lines += readout_section(curves, groups, mean_all) + [""]
    lines += gap_section(curves, groups, mean_all) + [""]
    lines += cost_section(runs) + [""]
    figure(curves, groups, mean_all, args.figure)
    lines += ["## Figure", "", f"- `{args.figure.relative_to(PROJECT_ROOT) if args.figure.is_relative_to(PROJECT_ROOT) else args.figure}`: "
              "Dice, pore F1 and porosity error against training images; solid = labels only (with 95% band), "
              "dashed = + validation."]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

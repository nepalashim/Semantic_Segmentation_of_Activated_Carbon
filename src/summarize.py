"""Collect result files into the Phase 1 tables: results/phase1_summary.md. Works on partial results.

Table values are averaged over runs (folds and seeds); ± is the standard deviation across runs.
Paired Wilcoxon tests use per-image Dice averaged over seeds, on the images both sides were tested
on, with Holm correction across the listed tests. Images of one zoom series are not independent,
so each test is repeated on per-series averages (splits/groups.json) and the 95% interval of the
mean difference comes from a bootstrap over whole series.

Usage:  python -m src.summarize
"""

import csv
import json
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from src.data import PROJECT_ROOT, series_of
from src.models import PHASE1_MODELS
from src.splits import SPLIT_DIR, leaked_test_images, load_fold

RESULTS = PROJECT_ROOT / "results"
OUT = RESULTS / "phase1_summary.md"
PAPER = (lambda r: r["final"]["native_resolution"], lambda r: r["final"]["native_resolution_per_image"])
OURS = (lambda r: r["test"], lambda r: r["per_image"])
SERIES = ("P", "W", "mo", "plain")
SMALL_MODEL = "MONAI-UNet"  # the only baseline that is neither heavy nor pretrained
MAGNIFICATION_BANDS = ((0, 2e3), (2e3, 1e4), (1e4, 5e4), (5e4, float("inf")))
# Paper-recipe runs with seed 0 and the paper split ran during an unexplained system slowdown (2026-11-05,
# about 00:25-01:35): about 35-90% slower per epoch. Accuracy is unaffected; training cost uses the later seeds.
CLEAN_PAPER_COST_SEEDS = (1, 2)


def load(pattern: str, keep=None) -> dict[str, list[dict]]:
    """Result files grouped by their parent folder (model or method name), optionally only those in `keep`."""
    groups = defaultdict(list)
    for path in sorted(RESULTS.glob(pattern)):
        if keep is None or path.parent.name in keep:
            groups[path.parent.name].append(json.loads(path.read_text()))
    return groups


def pm(values, scale=100, digits=1) -> str:
    values = np.array([v for v in values if v is not None], dtype=float) * scale
    if len(values) == 0:
        return "–"
    return f"{values.mean():.{digits}f}" if len(values) == 1 else f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}"


def resources() -> dict:
    path = RESULTS / "resources.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {(r["model"], r["input"]): r for r in csv.DictReader(f)}


def per_image_dice(runs: list[dict], rows_of) -> dict[str, float]:
    values = defaultdict(list)
    for run in runs:
        for row in rows_of(run):
            values[row["name"]].append(row["dice"])
    return {name: float(np.mean(v)) for name, v in values.items()}


def series_interval(diff: np.ndarray, ids: np.ndarray, draws: int = 10000, seed: int = 0) -> list[float]:
    """95% bootstrap interval of the mean difference, resampling whole zoom series."""
    unique = np.unique(ids)
    totals = np.array([diff[ids == g].sum() for g in unique])
    counts = np.array([(ids == g).sum() for g in unique])
    picks = np.random.default_rng(seed).integers(0, len(unique), (draws, len(unique)))
    return np.percentile(totals[picks].sum(axis=1) / counts[picks].sum(axis=1), [2.5, 97.5]).tolist()


def paired_test(a: dict[str, float], b: dict[str, float], groups: dict[str, int]) -> dict | None:
    """Wilcoxon signed-rank of a vs b on shared images and on per-series averages."""
    names = sorted(set(a) & set(b))
    if len(names) < 6:
        return None
    x, y = np.array([a[n] for n in names]), np.array([b[n] for n in names])
    ids = np.array([groups[n] for n in names])
    gx = np.array([x[ids == g].mean() for g in np.unique(ids)])
    gy = np.array([y[ids == g].mean() for g in np.unique(ids)])
    return {"n": len(names), "n_groups": len(gx), "diff": 100 * float((x - y).mean()),
            "interval": series_interval(100 * (x - y), ids),
            "p": float(wilcoxon(x, y).pvalue), "p_groups": float(wilcoxon(gx, gy).pvalue)}


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values."""
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(np.argsort(p_values)):
        running = max(running, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


def leak_means(runs: list[dict], rows_of, leaked: set[str]) -> tuple[list[float], list[float]]:
    """Per-run mean Dice on the leaked and on the clean test images."""
    pick = lambda run, keep: float(np.mean([x["dice"] for x in rows_of(run) if (x["name"] in leaked) == keep]))
    return [pick(r, True) for r in runs], [pick(r, False) for r in runs]


def same_image_effect(split: dict[str, float], cv: dict[str, float], leaked: set[str]) -> dict:
    """Paper-split minus cv5 Dice on the same test images, for leaked and clean images (in points)."""
    names = sorted(set(split) & set(cv))
    diff = lambda keep: np.array([100 * (split[n] - cv[n]) for n in names if (n in leaked) == keep])
    mean = lambda scores, keep: 100 * float(np.mean([scores[n] for n in names if (n in leaked) == keep]))
    d = diff(True)
    return {"n": len(d), "split": mean(split, True), "cv": mean(cv, True), "diff": float(d.mean()),
            "median": float(np.median(d)), "p": float(wilcoxon(d).pvalue), "clean_diff": float(diff(False).mean())}


def average_scores(score_dicts: list[dict[str, float]]) -> dict[str, float]:
    return {n: float(np.mean([s[n] for s in score_dicts])) for n in score_dicts[0]}


def magnifications() -> dict[str, float]:
    with open(PROJECT_ROOT / "data" / "metadata.csv", newline="") as f:
        return {r["name"]: float(r["magnification"]) for r in csv.DictReader(f)}


def mean_dice(runs: list[dict], test_of) -> float:
    return float(np.mean([test_of(r)["dice_mean"] for r in runs])) if runs else float("nan")


def main():
    paper_split = load("paper_protocol/*/paper_seed42_seed*.json", PHASE1_MODELS)
    paper_cv = load("paper_protocol/*/cv5-f*_seed*.json", PHASE1_MODELS)
    ours_split = load("ours/*/paper_seed42-f*_seed*.json", PHASE1_MODELS)
    ours = load("ours/*/cv5-f*_seed*.json", PHASE1_MODELS)
    ours_loso = load("ours/*/loso-f*_seed*.json", PHASE1_MODELS)
    classical = load("classical/*/cv5-f*.json")
    res = resources()
    groups = json.loads((SPLIT_DIR / "groups.json").read_text())
    leaked = leaked_test_images(load_fold("paper_seed42"))
    models = sorted(set(paper_split) | set(paper_cv) | set(ours))
    lines = ["# Phase 1 summary", "",
             "Dice values in %. Paper metric = MONAI per-image mean Dice at 256×256 against resized soft masks, "
             "final weights. Native = our metrics at 1280×896 (src/metrics.py), per-image mean unless stated. "
             "± = std across runs (seeds for the paper split, folds × seeds for cv5).", ""]

    lines += ["## RQ1: split and recipe, same metric (native Dice)", "",
              "| Model | Paper split · paper recipe | Paper split · our recipe | "
              "cv5 · paper recipe | cv5 · our recipe |", "|---|---|---|---|---|"]
    for m in models:
        lines.append(f"| {m} | {pm(PAPER[0](r)['dice_mean'] for r in paper_split.get(m, []))} "
                     f"| {pm(OURS[0](r)['dice_mean'] for r in ours_split.get(m, []))} "
                     f"| {pm(PAPER[0](r)['dice_mean'] for r in paper_cv.get(m, []))} "
                     f"| {pm(OURS[0](r)['dice_mean'] for r in ours.get(m, []))} |")

    lines += ["", f"## RQ1: leakage on the paper's split ({len(leaked)} leaked test images, native Dice)", "",
              "| Model | Paper recipe: leaked | Paper recipe: clean | Our recipe: leaked | Our recipe: clean |",
              "|---|---|---|---|---|"]
    for m in models:
        pl, pc = leak_means(paper_split.get(m, []), PAPER[1], leaked)
        ol, oc = leak_means(ours_split.get(m, []), OURS[1], leaked)
        lines.append(f"| {m} | {pm(pl)} | {pm(pc)} | {pm(ol)} | {pm(oc)} |")

    paper_scores = {m: per_image_dice(paper_cv.get(m, []), PAPER[1]) for m in models}
    our_scores = {m: per_image_dice(ours.get(m, []), OURS[1]) for m in models}
    split_scores = {m: per_image_dice(paper_split.get(m, []), PAPER[1]) for m in models}
    heavies = [m for m in models if m != SMALL_MODEL]
    lines += ["", "## RQ1: leakage on the same images, paper recipe, native Dice", "",
              "Each test image of the paper's split is scored twice: with its zoom-series partners in training "
              "(paper split) and without them (cv5). This removes image difficulty from the comparison. The "
              "duplicate `img_79` has no cv5 score. Differences are paper split − cv5.", "",
              "| Model | Leaked images | Paper split | cv5 | Mean difference | Median difference | p (Wilcoxon) "
              "| Clean images: mean difference |", "|---|---|---|---|---|---|---|---|"]
    effect_rows = [(m, split_scores[m], paper_scores[m]) for m in models]
    if all(split_scores[m] and paper_scores[m] for m in heavies):
        effect_rows.append(("Mean of the heavy models", average_scores([split_scores[m] for m in heavies]),
                            average_scores([paper_scores[m] for m in heavies])))
    for label, split, cv in effect_rows:
        if split and cv:
            e = same_image_effect(split, cv, leaked)
            lines.append(f"| {label} | {e['n']} | {e['split']:.1f} | {e['cv']:.1f} | {e['diff']:+.1f} | {e['median']:+.1f} "
                         f"| {e['p']:.2f} | {e['clean_diff']:+.1f} |")

    lines += ["", "## RQ1: the paper's own metric, paper recipe", "",
              "| Model | Paper split | Leaked test images | Clean test images | Leak-free cv5 |", "|---|---|---|---|---|"]
    metric = lambda r, key: r["final"]["paper_metric"][key]
    for m in models:
        ps, pc = paper_split.get(m, []), paper_cv.get(m, [])
        lines.append(f"| {m} | {pm(metric(r, 'test_dice') for r in ps)} | {pm(metric(r, 'test_dice_leaked') for r in ps)} "
                     f"| {pm(metric(r, 'test_dice_clean') for r in ps)} | {pm(metric(r, 'test_dice') for r in pc)} |")

    heavy = max(models, key=lambda m: mean_dice(ours.get(m, []), OURS[0]) if ours.get(m) else -1, default=None)
    tests = [(f"{m}: our recipe − paper recipe", paired_test(our_scores[m], paper_scores[m], groups)) for m in models]
    tests += [(f"Our recipe: {heavy} − {m}", paired_test(our_scores[heavy], our_scores[m], groups)) for m in models if m != heavy]
    for method, runs in sorted(classical.items()):
        tests.append((f"{heavy} (our recipe) − {method}", paired_test(our_scores[heavy], per_image_dice(runs, OURS[1]), groups)))
    tests = [(label, t) for label, t in tests if t]

    lines += ["", "## Paired Wilcoxon tests on per-image native Dice, cv5", "",
              "| Comparison | Mean difference (points) | 95% interval, by zoom series | Images | p (Holm) | Zoom-series units | p (Holm) |",
              "|---|---|---|---|---|---|---|"]
    adjusted = holm([t["p"] for _, t in tests]) if tests else []
    adjusted_groups = holm([t["p_groups"] for _, t in tests]) if tests else []
    for (label, t), p, pg in zip(tests, adjusted, adjusted_groups):
        lines.append(f"| {label} | {t['diff']:+.2f} | {t['interval'][0]:+.2f} to {t['interval'][1]:+.2f} "
                     f"| {t['n']} | {p:.2g} | {t['n_groups']} | {pg:.2g} |")

    for recipe, runs_by_model, test_of in (("paper", paper_cv, PAPER[0]), ("our", ours, OURS[0])):
        scores = {m: mean_dice(r, test_of) for m, r in runs_by_model.items()}
        if len(scores) > 1:
            big = [v for m, v in scores.items() if m != SMALL_MODEL]
            lines += ["", f"Architecture gap, {recipe} recipe, cv5, best − worst: "
                          f"{100 * (max(big) - min(big)):.1f} points among heavy models, "
                          f"{100 * (max(scores.values()) - min(scores.values())):.1f} with {SMALL_MODEL}."]
    if ours.get(heavy):
        best = mean_dice(ours[heavy], OURS[0])
        lines += ["", f"Best heavy model under our recipe: {heavy}, Dice {100 * best:.1f}. "
                      f"The 97% success criterion means Dice ≥ {97 * best:.1f}."]

    lines += ["", "## Leak-free 5-fold CV, native resolution", "",
              "| Method | Dice (per-image mean) | Dice (pooled) | Boundary F1 | Pore F1 | Pore count error | "
              "Porosity error (pp) | PSD W1 (decades) | Params (M) | GFLOPs | CPU ms (1 thread / all) | GPU ms | "
              "GPU peak MB | Train min | Train Wh |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def row(name, runs, accessors, cost):
        test_of, rows_of = accessors
        t = [test_of(r) for r in runs]
        count_error = [np.mean([abs(x["pores_pred"] - x["pores_gt"]) for x in rows_of(r)]) for r in runs]
        return (f"| {name} | {pm(x['dice_mean'] for x in t)} | {pm(x['dice_pooled'] for x in t)} "
                f"| {pm(x['boundary_f1_mean'] for x in t)} | {pm(x['pore_f1'] for x in t)} "
                f"| {pm(count_error, scale=1)} | {pm((x['porosity_abs_err_pp'] for x in t), scale=1, digits=2)} "
                f"| {pm((x['psd_w1_mean'] for x in t), scale=1, digits=2)} | {cost} |")

    for method, runs in sorted(classical.items()):
        if method == "rf":
            cost = (f"– | – | {pm((r['cpu_s_per_image'] for r in runs), scale=1000, digits=0)} ({runs[0]['rf_jobs']} threads) "
                    f"| – | – | {pm((r['fit_seconds'] for r in runs), scale=1 / 60, digits=1)} | –")
        else:
            tune = runs[0].get("tune_seconds")  # one grid search shared by all folds; CPU energy is not measured
            train = "0 | 0" if tune is None else f"{tune / 60:.1f} (grid search) | –"
            cost = f"0 | – | {pm((r['cpu_ms_per_image'] for r in runs), scale=1, digits=0)} | – | – | {train}"
        lines.append(row(f"{method} (classical)", runs, OURS, cost))
    for m in models:
        for label, input_name, runs, accessors in ((f"{m} · paper recipe", "paper", paper_cv.get(m, []), PAPER),
                                                   (f"{m} · our recipe", "native", ours.get(m, []), OURS)):
            if not runs:
                continue
            native = res.get((m, input_name), {})
            cost = (f"{runs[0]['params'] / 1e6:.2f} | {float(native['gflops']):.1f} "
                    f"| {float(native['cpu_ms_1threads']):.0f} / {float(native['cpu_ms_allthreads']):.0f} "
                    f"| {float(native['gpu_ms']):.1f} | {float(native['gpu_peak_mb']):.0f}"
                    if native else f"{runs[0]['params'] / 1e6:.2f} | – | – | – | –")
            cost_runs = [r for r in runs if input_name != "paper" or r["seed"] in CLEAN_PAPER_COST_SEEDS]
            cost += (f" | {pm((r['train_seconds'] for r in cost_runs), scale=1 / 60, digits=1)} "
                     f"| {pm((r['train_wh'] for r in cost_runs), scale=1, digits=2)}")
            lines.append(row(label, runs, accessors, cost))

    lines += ["", f"Paper-recipe training cost comes from seeds {' and '.join(map(str, CLEAN_PAPER_COST_SEEDS))} only; "
                  "the seed 0 runs fell in an unexplained system slowdown. Between comparable runs GPU energy varies by "
                  "up to ±15% (the laptop alternates between about 55 W and 70 W) and training time by about ±4%."]

    filtered = RESULTS / "pore_filter.csv"
    if filtered.exists():
        with open(filtered, newline="") as f:
            rows = list(csv.DictReader(f))
        raw = {r["method"]: r for r in rows if r["min_area"] == "0"}
        fitted = [r for r in rows if r["min_area"] == "cross-fitted" and (r["method"] in classical or r["method"] in models)]
        lines += ["", "## Pore-level metrics after removing small predicted components, cv5", "",
                  "Minimum area per fold chosen on the other folds' test images (src/pore_filter.py). Pooled over runs. "
                  "Paper-recipe predictions were not saved, so that recipe has no filtered values; it has few specks "
                  "because it upsamples from 256 px.", "",
                  "| Method | Pore F1: raw | filtered | Predicted pores per image: raw | filtered | Count error: raw | filtered "
                  "| Dice: raw | filtered | Minimum area per fold (px) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in fitted:
            b = raw[r["method"]]
            lines.append(f"| {r['method']} | {float(b['pore_f1']):.1f} | {float(r['pore_f1']):.1f} "
                         f"| {float(b['pred_per_image']):.1f} | {float(r['pred_per_image']):.1f} "
                         f"| {float(b['count_error']):.1f} | {float(r['count_error']):.1f} "
                         f"| {float(b['dice']):.1f} | {float(r['dice']):.1f} | {r['picks']} |")

    if all(our_scores[m] and paper_scores[m] for m in models) and SMALL_MODEL in models:
        mags = magnifications()
        lines += ["", "## Dice by magnification, our recipe, cv5", "",
                  "| Magnification | Images | " + " | ".join(models) + f" | {heavy} − {SMALL_MODEL} |",
                  "|---|---|" + "---|" * (len(models) + 1)]
        for low, high in MAGNIFICATION_BANDS:
            names = [n for n in our_scores[heavy] if low <= mags[n] < high]
            mean = lambda m: 100 * float(np.mean([our_scores[m][n] for n in names]))
            label = (f"below ×{high:,.0f}" if low == 0 else f"×{low:,.0f} and above" if high == float("inf")
                     else f"×{low:,.0f}–{high:,.0f}")
            lines.append(f"| {label} | {len(names)} | " + " | ".join(f"{mean(m):.1f}" for m in models)
                         + f" | {mean(heavy) - mean(SMALL_MODEL):+.1f} |")

        lines += ["", "## Recipe gain by series, cv5 (our recipe − paper recipe, native Dice)", "",
                  "| Series | Images | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
        for s in SERIES:
            names = [n for n in our_scores[heavy] if series_of(n) == s]
            gain = lambda m: 100 * float(np.mean([our_scores[m][n] - paper_scores[m][n] for n in names]))
            lines.append(f"| {s} | {len(names)} | " + " | ".join(f"{gain(m):+.1f}" for m in models) + " |")

    lines += ["", "## Generalization: leave-one-series-out, our recipe, native Dice", "",
              "| Model | " + " | ".join(f"Held out {s}" for s in SERIES) + " | Mean over series | cv5 (same model) |",
              "|---|---|---|---|---|---|---|"]
    for m in sorted(ours_loso):
        cells = [pm(r["test"]["dice_mean"] for r in ours_loso[m] if series_of(r["per_image"][0]["name"]) == s) for s in SERIES]
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {pm(r['test']['dice_mean'] for r in ours_loso[m])} "
                     f"| {pm(r['test']['dice_mean'] for r in ours.get(m, []))} |")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

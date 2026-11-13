"""Phase 4 summary: results/phase4_summary.md and results/figures/phase4_*.png.

Reads results/phase4_filter.{csv,json} (steps 1-2) and results/phase4_metrology.json (steps 3-5).
Test images decide nothing; the deployment resolution follows the pre-registered rule
(RESEARCH_PLAN.md, Phase 4) on validation images.

Usage:  python -m src.summarize_phase4
"""

import csv
import json

import matplotlib
import numpy as np
import torch
from scipy import ndimage, stats
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import PROJECT_ROOT, list_samples, load_mask, pixel_sizes  # noqa: E402
from src.models import band_factor  # noqa: E402
from src.phase4_filter import OUT_CSV as FILTER_CSV  # noqa: E402
from src.phase4_filter import OUT_JSON as FILTER_JSON  # noqa: E402
from src.phase4_filter import SIZE_BINS, f1, f1_interval  # noqa: E402
from src.phase4_metrology import MACRO, MESO  # noqa: E402
from src.phase4_metrology import OUT as METROLOGY_JSON  # noqa: E402
from src.pores import RESOLUTION_NM, keep_components  # noqa: E402
from src.summarize import MAGNIFICATION_BANDS, holm, magnifications, series_interval  # noqa: E402
from src.summarize_phase3 import expected_ms  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
OUT, FIGURES = RESULTS / "phase4_summary.md", RESULTS / "figures"
HEAVY, TINY, D = "FPN-R50", "TinyNetD-FPN", "TinyNetD-FPN+film+band40"
CANDIDATES = [TINY, f"{TINY}@0.5", f"{TINY}@0.25", D]  # the pre-registered deployment-resolution candidates
F1_MARGIN, W1_MARGIN = 2.0, 0.05  # points; decades
SHORT = {HEAVY: "FPN-R50", TINY: "Tiny (native)", f"{TINY}@0.5": "Tiny ½", f"{TINY}@0.25": "Tiny ¼", D: "D",
         D + ".int8": "D INT8", TINY + ".int8": "Tiny INT8", "rf": "Random forest"}
# figure colours: the dataviz reference palette's first three categorical slots (validated all-pairs,
# light mode) plus neutral ink for the labels
INK, MUTED, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#1baf7a"


def short(model: str) -> str:
    return SHORT.get(model, model)


def band_name(low: float, high: float) -> str:
    fmt = lambda v: f"{v / 1e3:g}k"
    return f"< ×{fmt(high)}" if low == 0 else f"≥ ×{fmt(low)}" if high == float("inf") else f"×{fmt(low)}–{fmt(high)}"


def paired(a: dict, b: dict, groups: dict, scale: float = 1.0) -> dict:
    """Mean of a - b over shared images (x scale), series-bootstrap interval, Wilcoxon over series means."""
    names = sorted(n for n in set(a) & set(b) if np.isfinite(a[n]) and np.isfinite(b[n]))
    diff = scale * np.array([a[n] - b[n] for n in names])
    ids = np.array([groups[n] for n in names])
    per_series = np.array([diff[ids == g].mean() for g in np.unique(ids)])
    return {"diff": float(diff.mean()), "interval": series_interval(diff, ids),
            "p": float(wilcoxon(per_series).pvalue) if np.any(per_series != 0) else 1.0}


def fmt_paired(t: dict, digits: int = 1, adjusted: float | None = None) -> str:
    p = t["p"] if adjusted is None else adjusted
    return f"{t['diff']:+.{digits}f} ({t['interval'][0]:+.{digits}f} to {t['interval'][1]:+.{digits}f}), p = {p:.3f}"


def label_facts(nm: dict) -> list[str]:
    raw_n, kept_n, removed_images, d_px, z = 0, 0, 0, [], []
    for s in list_samples():
        raw = load_mask(s["mask"])
        labels, n = ndimage.label(raw)
        kept = ndimage.label(keep_components(raw, nm[s["name"]]))[1]
        raw_n, kept_n, removed_images = raw_n + n, kept_n + kept, removed_images + (kept < n)
        areas = np.bincount(labels.ravel())[1:]
        areas = areas[areas >= 10]
        d_px += list(2 * np.sqrt(areas / np.pi))
        z += [nm[s["name"]]] * len(areas)
    d_px, z = np.array(d_px), np.array(z)
    rho_px = stats.spearmanr(np.log(z), np.log(d_px))[0]
    rho_nm = stats.spearmanr(np.log(z), np.log(d_px * z))[0]
    return [f"- {raw_n} labelled components; the resolvability floor removes {raw_n - kept_n} specks of 1–3 px in "
            f"{removed_images} masks (annotation artefacts), leaving {kept_n}.",
            f"- Labelled pore size follows pixels, not nanometres: over components ≥ 10 px, Spearman ρ between log pixel "
            f"size and log diameter is {rho_px:+.2f} in pixels but {rho_nm:+.2f} in nm. The annotator labelled what was "
            f"visible at each magnification, so a detection limit in pixels matches the labels."]


def filter_section(rows: list[dict], saved: dict, groups: dict) -> list[str]:
    by = {(r["model"], r["filter"]): r for r in rows}
    models = list(dict.fromkeys(r["model"] for r in rows))
    lines = ["## Speck filter (steps 1–2)", "",
             "Pore F1 = pooled F1 of pores matched at IoU > 0.5 after the floor, the filter and the split (neck 0.5). "
             "Each fold's filter setting is chosen on its validation images; validation columns pool the chosen settings "
             "over all five validation folds. Test intervals: 95% bootstrap over zoom series.", "",
             "| Model | Val F1: none / area / peak | Test F1: none | area | peak | Peak − area | Peak picks |",
             "|---|---|---|---|---|---|---|"]
    for m in models:
        f = lambda fam, key: by[(m, fam)][key]
        lines.append(f"| {short(m)} | {f('floor', 'val_pore_f1')} / {f('area', 'val_pore_f1')} / {f('peak', 'val_pore_f1')} "
                     f"| {f('floor', 'pore_f1')} | {f('area', 'pore_f1')} | {f('peak', 'pore_f1')} {f('peak', 'pore_f1_interval')} "
                     f"| {f('peak', 'peak_minus_area')} | {f('peak', 'picks')} |")
    bins = [f"recall_{lo:g}-{hi:g}px" for lo, hi in zip(SIZE_BINS[:-1], SIZE_BINS[1:])]
    lines += ["", "Recall of labelled pores by size (test), area filter → peak filter; and pores per image (labels: "
              f"{by[(models[0], 'peak')]['gt_per_image']}):", "",
              "| Model | < 100 px | 100–1,000 px | ≥ 1,000 px | Pores per image | Mean count error |", "|---|---|---|---|---|---|"]
    for m in models:
        a, p = by[(m, "area")], by[(m, "peak")]
        lines.append(f"| {short(m)} | " + " | ".join(f"{a[b]} → {p[b]}" for b in bins)
                     + f" | {a['pred_per_image']} → {p['pred_per_image']} | {a['count_error']} → {p['count_error']} |")
    # pairwise pore F1 under the chosen ("any") filter
    names = saved[HEAVY]["test_names"]
    ids = np.array([groups[n] for n in names])
    rows_of = lambda m, fam="any": np.array(saved[m]["test_rows"][fam])
    pairs = [(HEAVY, TINY), (TINY, f"{TINY}@0.5"), (TINY, f"{TINY}@0.25"), (TINY, D), (f"{TINY}@0.5", D),
             (D, D + ".int8"), (TINY, TINY + ".int8"), (TINY, "rf")]
    lines += ["", "Pore F1 differences on the same test images (chosen filter):", ""]
    for a, b in pairs:
        if a in saved and b in saved and saved[a]["test_names"] == names == saved[b]["test_names"]:
            diff = 100 * (f1(rows_of(a))[2] - f1(rows_of(b))[2])
            lines.append(f"- {short(a)} − {short(b)}: {diff:+.1f} {f1_interval(rows_of(a), rows_of(b), ids)}")
    return lines


def rule_section(rows: list[dict], metro: dict, nm_all: list[float]) -> tuple[list[str], str | None]:
    with open(RESULTS / "resources.csv", newline="") as f:
        ms = {r["model"]: float(r["cpu_ms_1threads"]) for r in csv.DictReader(f) if r["input"] == "native"}
    val_f1 = {r["model"]: float(r["val_pore_f1"]) for r in rows if r["filter"] == "any"}
    val_w1 = {m: float(np.nanmean([v["psd_w1"] for v in metro["models"][m]["val"].values()])) for m in CANDIDATES}
    cost = {m: expected_ms(m, ms, nm_all) for m in CANDIDATES}
    best_f1, best_w1 = max(val_f1[m] for m in CANDIDATES), min(val_w1[m] for m in CANDIDATES)
    keep = [m for m in CANDIDATES if val_f1[m] >= best_f1 - F1_MARGIN and val_w1[m] <= best_w1 + W1_MARGIN]
    chosen = min(keep, key=lambda m: cost[m]) if keep else None
    lines = ["## Deployment resolution (pre-registered rule, validation images)", "",
             f"Keep candidates within {F1_MARGIN:g} points of the best validation pore F1 and within {W1_MARGIN:g} decades of "
             "the best mean validation PSD distance; then take the lowest expected one-thread CPU time (PyTorch fp32, "
             "results/resources.csv).", "",
             "| Candidate | Val pore F1 | Val PSD W1 (decades) | Expected CPU ms | Kept |", "|---|---|---|---|---|"]
    for m in CANDIDATES:
        lines.append(f"| {short(m)} | {val_f1[m]:.1f} | {val_w1[m]:.3f} | {cost[m]:.0f} | {'yes' if m in keep else 'no'} |")
    lines += ["", f"**Chosen: {short(chosen)}.**" if chosen else "**No candidate passes both criteria.**"]
    return lines, chosen


def metrology_section(metro: dict, groups: dict, models: list[str]) -> list[str]:
    test = {m: metro["models"][m]["test"] for m in models}
    lines = ["## Measurements against the labels (step 3, test images)", "",
             "Porosity: prediction after the filter minus label, in percentage points; limits of agreement = bias ± 1.96 SD "
             "(Bland–Altman). PSD: area-weighted local-thickness distribution, Wasserstein-1 of log10 diameter in decades "
             "(0.30 = a uniform 2× size error); d50 = area-weighted median diameter, its error as the geometric-mean "
             "factor. W1 and d50 are undefined, and left out, where the filtered prediction has no pore. "
             "Pore-count error: mean |predicted − labelled pores| per image after the split. Seed-0 checkpoints.", "",
             "| Model | Porosity bias (pp) | Limits of agreement (pp) | Porosity MAE (pp) | PSD W1 (decades) | "
             "d50 error | Pore-count error |", "|---|---|---|---|---|---|---|"]
    for m in models:
        r = list(test[m].values())
        d = 100 * np.array([x["porosity_pred"] - x["porosity_gt"] for x in r])
        w1 = np.array([x["psd_w1"] for x in r])
        d50 = np.array([abs(x["d50_pred"] - x["d50_gt"]) for x in r])
        counts = np.array(metro.get("_counts", {}).get(m, []) or [np.nan])
        lines.append(f"| {short(m)} | {d.mean():+.2f} | {d.mean() - 1.96 * d.std(ddof=1):+.1f} to {d.mean() + 1.96 * d.std(ddof=1):+.1f} "
                     f"| {np.abs(d).mean():.2f} | {np.nanmean(w1):.3f} ({np.isnan(w1).sum()} undefined) "
                     f"| ×{10 ** np.nanmean(d50):.2f} | {np.nanmean(counts):.1f} |")
    # paired comparisons against the tiny native model
    lines += ["", "Paired differences, other model − Tiny (native), test images (series bootstrap; Wilcoxon over series means, "
              "Holm over the rows of each column):", "",
              "| Model | |Porosity error| (pp) | PSD W1 (decades) |", "|---|---|---|"]
    others = [m for m in models if m != TINY]
    porosity = lambda m: {n: abs(x["porosity_pred"] - x["porosity_gt"]) for n, x in test[m].items()}
    w1 = lambda m: {n: x["psd_w1"] for n, x in test[m].items()}
    tp = {m: paired(porosity(m), porosity(TINY), groups, 100) for m in others}
    tw = {m: paired(w1(m), w1(TINY), groups) for m in others}
    ap, aw = holm([tp[m]["p"] for m in others]), holm([tw[m]["p"] for m in others])
    for m, p1, p2 in zip(others, ap, aw):
        lines.append(f"| {short(m)} | {fmt_paired(tp[m], 2, p1)} | {fmt_paired(tw[m], 3, p2)} |")
    # model-to-model agreement vs model-to-label agreement
    if HEAVY in test and TINY in test:
        names = sorted(test[HEAVY])
        loa = lambda d: f"{d.mean():+.2f} ± {1.96 * d.std(ddof=1):.1f}"
        tiny_heavy = 100 * np.array([test[TINY][n]["porosity_pred"] - test[HEAVY][n]["porosity_pred"] for n in names])
        heavy_label = 100 * np.array([test[HEAVY][n]["porosity_pred"] - test[HEAVY][n]["porosity_gt"] for n in names])
        tiny_label = 100 * np.array([test[TINY][n]["porosity_pred"] - test[TINY][n]["porosity_gt"] for n in names])
        lines += ["", f"Porosity agreement (bias ± 1.96 SD, pp): Tiny vs FPN-R50 {loa(tiny_heavy)}; FPN-R50 vs labels "
                  f"{loa(heavy_label)}; Tiny vs labels {loa(tiny_label)}."]
    return lines


def resolution_section(metro: dict, nm: dict, mag: dict) -> list[str]:
    labels = metro["labels"]
    names = sorted(labels)
    lines = ["## What each magnification can resolve (step 4)", "",
             f"Smallest measurable pore diameter = 2 × max(pixel size at which the model works, {RESOLUTION_NM:g} nm). "
             f"Micropores (< {MESO:g} nm) are below it in every image. Mesopores ({MESO:g}–{MACRO:g} nm) need a floor below "
             f"{MACRO:g} nm. Labelled shares are from the labels' local thickness (area) and equivalent diameters (counts).", "",
             "| Magnification | Images | nm/px | Floor native (nm) | Floor ½ | Floor D | Images with mesopore floor (native / ½ / D) "
             "| Labelled meso area share | Labelled pores < 50 nm |", "|---|---|---|---|---|---|---|---|---|"]
    d_factor = dict(zip(names, band_factor(torch.tensor([nm[n] for n in names]), 40.0).tolist()))
    floor = lambda n, f: 2 * max(nm[n] / f, RESOLUTION_NM)
    for low, high in MAGNIFICATION_BANDS:
        sel = [n for n in names if low <= mag[n] < high]
        if not sel:
            continue
        z = [nm[n] for n in sel]
        fl = {k: [floor(n, f(n)) for n in sel] for k, f in (("1", lambda n: 1.0), ("h", lambda n: 0.5), ("d", lambda n: d_factor[n]))}
        meso = lambda k: sum(v < MACRO for v in fl[k])
        share = np.mean([labels[n]["classes"][1] for n in sel])
        small = sum(sum(d < MACRO for d in labels[n]["diameters_nm"]) for n in sel)
        total = sum(len(labels[n]["diameters_nm"]) for n in sel)
        lines.append(f"| {band_name(low, high)} | {len(sel)} | {min(z):.2f}–{max(z):.1f} | {min(fl['1']):.0f}–{max(fl['1']):.0f} "
                     f"| {min(fl['h']):.0f}–{max(fl['h']):.0f} | {min(fl['d']):.0f}–{max(fl['d']):.0f} "
                     f"| {meso('1')} / {meso('h')} / {meso('d')} | {100 * share:.1f}% | {small} of {total} |")
    return lines


def classes_section(metro: dict, models: list[str]) -> list[str]:
    lines = ["## Size classes (step 5, test images)", "",
             f"Each pore is classed by its equivalent diameter after the split (meso {MESO:g}–{MACRO:g} nm, macro ≥ {MACRO:g} nm; "
             "no pore is below the floor, so none is micro). Recall = labelled pores of the class matched by a predicted "
             "pore (IoU > 0.5); precision = predicted pores of the class matched by a labelled pore. Meso area share: "
             "local thickness, averaged over images.", "",
             "| Source | Mesopores | Meso recall | Meso precision | Macropores | Macro recall | Macro precision | Meso area share |",
             "|---|---|---|---|---|---|---|---|"]
    first = metro["models"][models[0]]["test"]
    gt = np.sum([r["count_classes_gt"] for r in first.values()], axis=0)
    lines.append(f"| Labels | {gt[1]} | – | – | {gt[2]} | – | – | {100 * np.mean([r['classes_gt'][1] for r in first.values()]):.1f}% |")
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "–"
    for m in models:
        r = list(metro["models"][m]["test"].values())
        c = np.sum([x["count_classes_pred"] for x in r], axis=0)
        hit_gt = np.sum([x["matched_classes_gt"] for x in r], axis=0)
        hit_pred = np.sum([x["matched_classes_pred"] for x in r], axis=0)
        lines.append(f"| {short(m)} | {c[1]} | {pct(hit_gt[1], gt[1])} | {pct(hit_pred[1], c[1])} | {c[2]} | "
                     f"{pct(hit_gt[2], gt[2])} | {pct(hit_pred[2], c[2])} | {100 * np.mean([x['classes_pred'][1] for x in r]):.1f}% |")
    return lines


def psd_figure(metro: dict, mag: dict, path, merge: int = 2):
    """Bins of `merge` x 0.1 decade: 0.1-decade bins alias with the 2^(1/8) local-thickness grid."""
    edges = np.array(metro["psd_edges"])
    n_bins = (len(edges) - 1) // merge * merge
    edges = edges[:n_bins + 1:merge]
    centres = 10 ** ((edges[:-1] + edges[1:]) / 2)
    rebin = lambda h: np.asarray(h[:n_bins], float).reshape(-1, merge).sum(axis=1)
    series = [("Labels", None, INK, "-"), (short(HEAVY), HEAVY, BLUE, "-"), (short(TINY), TINY, ORANGE, "-"),
              (short(D + ".int8"), D + ".int8", AQUA, "-")]
    series = [s for s in series if s[1] is None or s[1] in metro["models"]]
    bands = [b for b in MAGNIFICATION_BANDS if any(b[0] <= mag[n] < b[1] for n in metro["models"][TINY]["test"])]
    fig, axes = plt.subplots(1, len(bands), figsize=(3.4 * len(bands), 3.3), sharey=True)
    for ax, (low, high) in zip(np.atleast_1d(axes), bands):
        for label, model, colour, style in series:
            rows = [r for n, r in metro["models"][model or TINY]["test"].items() if low <= mag[n] < high]
            h = rebin(np.sum([r["psd_gt" if model is None else "psd_pred"] for r in rows], axis=0))
            ax.plot(centres, 100 * h / max(h.sum(), 1), color=colour, lw=2 if model is None else 1.6, ls=style, label=label)
        ax.axvspan(MESO, MACRO, color=MUTED, alpha=0.08, lw=0)
        ax.set_xscale("log")
        ax.set_xlim(1, 3e4)
        ax.set_title(f"{band_name(low, high)} ({len(rows)} images)", fontsize=9, color=INK)
        ax.set_xlabel("Local pore diameter (nm)", fontsize=8, color=MUTED)
        ax.tick_params(labelsize=7, colors=MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel(f"Share of pore area per {merge / 10:g} decade (%)", fontsize=8, color=MUTED)
    first.text(np.sqrt(MESO * MACRO), first.get_ylim()[1] * 0.95, "meso", ha="center", va="top", fontsize=7, color=MUTED)
    handles, names = first.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(names), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bland_altman_figure(metro: dict, models: list[str], path):
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.0), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), models):
        r = list(metro["models"][m]["test"].values())
        p, g = 100 * np.array([x["porosity_pred"] for x in r]), 100 * np.array([x["porosity_gt"] for x in r])
        d = p - g
        ax.scatter((p + g) / 2, d, s=12, color=BLUE, alpha=0.7, lw=0)
        bias, half = d.mean(), 1.96 * d.std(ddof=1)
        for y, style in ((bias, "-"), (bias - half, "--"), (bias + half, "--")):
            ax.axhline(y, color=MUTED, lw=1, ls=style)
        backing = {"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85}
        ax.text(0.98, bias, f"bias {bias:+.1f}", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=7, color=INK, bbox=backing)
        ax.text(0.98, bias + half, f"+1.96 SD {bias + half:+.1f}", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=7, color=MUTED, bbox=backing)
        ax.text(0.98, bias - half, f"−1.96 SD {bias - half:+.1f}", transform=ax.get_yaxis_transform(), ha="right", va="top",
                fontsize=7, color=MUTED, bbox=backing)
        ax.set_title(short(m), fontsize=9, color=INK)
        ax.set_xlabel("Mean of prediction and label porosity (%)", fontsize=8, color=MUTED)
        ax.tick_params(labelsize=7, colors=MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Prediction − label (pp)", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    nm, mag = pixel_sizes(), magnifications()
    groups = json.loads((PROJECT_ROOT / "splits" / "groups.json").read_text())
    with open(FILTER_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    saved = json.loads(FILTER_JSON.read_text())["models"]
    metro = json.loads(METROLOGY_JSON.read_text())
    metro["_counts"] = {m: [abs(r[0] - r[1]) for r in saved[m]["test_rows"]["any"]] for m in saved}
    models = [m for m in [HEAVY, TINY, f"{TINY}@0.5", f"{TINY}@0.25", D, D + ".int8", TINY + ".int8", "rf"]
              if m in metro["models"] and m in saved]
    nm_all = [nm[s["name"]] for s in list_samples()]

    lines = ["# Phase 4 summary: pore metrology and instances", "",
             "Generated by `src/summarize_phase4.py` from `results/phase4_filter.*` and `results/phase4_metrology.json`. "
             "Seed-0 checkpoint of each cv5 fold; every image is a test image once. Choices use validation images only.", "",
             "## Labels", "", *label_facts(nm), ""]
    lines += filter_section(rows, saved, groups) + [""]
    rule, chosen = rule_section(rows, metro, nm_all)
    lines += rule + [""]
    lines += metrology_section(metro, groups, models) + [""]
    lines += resolution_section(metro, nm, mag) + [""]
    lines += classes_section(metro, models) + [""]
    FIGURES.mkdir(exist_ok=True)
    psd_figure(metro, mag, FIGURES / "phase4_psd.png")
    ba_models = [m for m in (HEAVY, TINY, D + ".int8", "rf") if m in models]
    bland_altman_figure(metro, ba_models, FIGURES / "phase4_porosity_bland_altman.png")
    lines += ["## Figures", "", "- `results/figures/phase4_psd.png`: pooled pore-size distributions by magnification "
              "(labels vs models).", "- `results/figures/phase4_porosity_bland_altman.png`: porosity agreement with the labels."]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(PROJECT_ROOT)}; chosen resolution: {chosen}")


if __name__ == "__main__":
    main()

"""Phase 6: where and why the headline models fail (descriptive; no decision rides on it).

Models: TinyNetD-FPN native and FPN-R50, the seed-0 checkpoint of each cv5 fold, on every test image
(Phase 4's regenerated masks, results/phase4/pred/). Per image: Dice of the unfiltered mask, missed and
extra pore pixels, and Phase 4's filtered pore F1, porosity error and size-distribution distance.

The worst images are the WORST lowest by mean Dice of the two models. Their causes were judged by eye on
overlays (`--sheets DIR` writes them) and recorded in data/failure_causes.csv (name, cause, note); the
categories (CAUSES) were named after looking, so they describe these images rather than test a hypothesis.

Writes results/failure_analysis.csv (per image), results/failure_analysis.md and
results/figures/phase6_failures.png (examples, one per cause).

Usage:  python -m src.failure_analysis [--sheets DIR]
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import PROJECT_ROOT, list_samples, load_image, load_mask, pixel_sizes, series_of  # noqa: E402
from src.metrics import dice_iou  # noqa: E402
from src.phase4_filter import C, OUT_JSON as FILTER_JSON  # noqa: E402
from src.phase4_metrology import OUT as METROLOGY_JSON  # noqa: E402
from src.predict_probs import folder  # noqa: E402
from src.summarize import MAGNIFICATION_BANDS, magnifications  # noqa: E402
from src.summarize_phase4 import AQUA, BLUE, INK, MUTED, ORANGE, band_name  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
OUT_CSV, OUT_MD, FIGURE = RESULTS / "failure_analysis.csv", RESULTS / "failure_analysis.md", RESULTS / "figures" / "phase6_failures.png"
CAUSES_CSV = PROJECT_ROOT / "data" / "failure_causes.csv"
TINY, HEAVY = "TinyNetD-FPN", "FPN-R50"
MODELS = {TINY: "tiny", HEAVY: "heavy"}
WORST = 20
CAUSES = {  # what a reader sees on the overlay, and the example shown in the figure
    "dark background": ("dark gaps between particles, or shadowed or out-of-focus background, marked as pores; "
                        "the labels mark only pores in a particle's surface", "411"),
    "filled pore": ("large pores whose floor shows debris or fragments are not dark, and are missed", "406P"),
    "missed pores": ("shallow, grey-floored or partly covered openings are missed", "407W"),
    "sparse": ("few, tiny labelled pores (about 1% of the image), so a handful of pixels swings Dice", "613"),
    "unlabelled pores": ("openings that look like the labelled pores are not labelled, and the models mark them", "mo7"),
    "texture": ("a rough or flaky surface region marked as pore", "67"),
    "image quality": ("blurred images at ×600,000, beyond the useful resolution", "410W"),
}
# overlay colours: label only (missed), model only (extra), both; the validated Phase 4 palette
MISSED, EXTRA, BOTH = BLUE, ORANGE, AQUA


def per_image() -> list[dict]:
    nm, mag = pixel_sizes(), magnifications()
    groups = json.loads((PROJECT_ROOT / "splits" / "groups.json").read_text())
    saved = json.loads(FILTER_JSON.read_text())["models"]
    metro = json.loads(METROLOGY_JSON.read_text())["models"]
    by_name = {s["name"]: s for s in list_samples()}
    rows = {}
    for model, key in MODELS.items():
        names, counts = saved[model]["test_names"], saved[model]["test_rows"]["any"]
        for name, c in zip(names, counts):
            m = metro[model]["test"][name]
            gt = load_mask(by_name[name]["mask"])
            pred = np.asarray(Image.open(folder(model, m["fold"], "test") / f"{name}.png")) > 0
            tp, fp, fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
            row = rows.setdefault(name, {"name": name, "fold": m["fold"], "series": series_of(name), "group": groups[name],
                                         "magnification": mag[name], "nm_per_px": nm[name],
                                         "label_porosity": 100 * float(gt.mean()), "label_pores": int(c[C["gt"]])})
            pore_f1 = 2 * c[C["matched"]] / max(c[C["pred"]] + c[C["gt"]], 1)
            row |= {f"{key}_dice": 100 * dice_iou(tp, fp, fn)[0], f"{key}_missed": 100 * fn / gt.size,
                    f"{key}_extra": 100 * fp / gt.size, f"{key}_pores": int(c[C["pred"]]), f"{key}_pore_f1": 100 * pore_f1,
                    f"{key}_porosity_err": 100 * (m["porosity_pred"] - m["porosity_gt"]), f"{key}_psd_w1": m["psd_w1"]}
    return sorted(rows.values(), key=lambda r: (r["tiny_dice"] + r["heavy_dice"]) / 2)


def overlay(image: np.ndarray, gt: np.ndarray, pred: np.ndarray, alpha=0.45) -> np.ndarray:
    lo, hi = np.percentile(image, (1, 99))
    grey = np.clip((image.astype(float) - lo) / max(hi - lo, 1), 0, 1)
    rgb = np.repeat(grey[..., None], 3, axis=2)
    for mask, colour in ((gt & ~pred, MISSED), (pred & ~gt, EXTRA), (pred & gt, BOTH)):
        rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.array(matplotlib.colors.to_rgb(colour))
    return rgb


def panels(name: str, fold: int):
    s = next(s for s in list_samples() if s["name"] == name)
    image, gt = load_image(s["image"]), load_mask(s["mask"])
    preds = {m: np.asarray(Image.open(folder(m, fold, "test") / f"{name}.png")) > 0 for m in MODELS}
    return image, gt, preds


def sheets(rows: list[dict], out_dir, per_sheet: int = 4):
    """Contact sheets of the worst images for judging causes: raw image, tiny overlay, FPN-R50 overlay."""
    out_dir.mkdir(parents=True, exist_ok=True)
    worst = rows[:WORST]
    for start in range(0, len(worst), per_sheet):
        chunk = worst[start:start + per_sheet]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(15, 3.6 * len(chunk)))
        for ax_row, r in zip(np.atleast_2d(axes), chunk):
            image, gt, preds = panels(r["name"], r["fold"])
            ax_row[0].imshow(image, cmap="gray")
            ax_row[0].set_title(f"{r['name']}  ×{r['magnification']:g}  labels {r['label_porosity']:.1f}%, {r['label_pores']} pores",
                                fontsize=9)
            for ax, model in zip(ax_row[1:], MODELS):
                key = MODELS[model]
                ax.imshow(overlay(image, gt, preds[model]))
                ax.set_title(f"{model}: Dice {r[f'{key}_dice']:.0f}, pore F1 {r[f'{key}_pore_f1']:.0f}", fontsize=9)
            for ax in ax_row:
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"worst_{start // per_sheet + 1}.png", dpi=80)
        plt.close(fig)


def figure(rows: list[dict], causes: dict, path: Path):
    """One example per cause: the tiny model's overlay."""
    by_name = {r["name"]: r for r in rows}
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.4))
    for ax, (cause, (_, name)) in zip(axes.flat, CAUSES.items()):
        r = by_name[name]
        image, gt, preds = panels(name, r["fold"])
        ax.imshow(overlay(image, gt, preds[TINY]))
        ax.set_title(f"{cause.capitalize()}\n{name}, ×{r['magnification']:,.0f}, Dice {r['tiny_dice']:.0f}", fontsize=8.5, color=INK)
        ax.axis("off")
    legend = axes.flat[-1]
    legend.axis("off")
    for i, (label, colour) in enumerate((("Labelled, missed", MISSED), ("Predicted, not labelled", EXTRA), ("Both", BOTH))):
        swatch = 0.55 * 0.3 + 0.45 * np.array(matplotlib.colors.to_rgb(colour))  # the overlay's blend over a dark pore
        legend.add_patch(plt.Rectangle((0.08, 0.7 - 0.18 * i), 0.12, 0.1, color=swatch, transform=legend.transAxes))
        legend.text(0.26, 0.75 - 0.18 * i, label, transform=legend.transAxes, va="center", fontsize=9, color=INK)
    legend.text(0.08, 0.15, "TinyNetD-FPN, seed 0,\nas a test image", transform=legend.transAxes, fontsize=8, color=MUTED)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(rows: list[dict], causes: dict) -> list[str]:
    col = lambda key, rs=rows: np.array([r[key] for r in rs])
    mean_dice = (col("tiny_dice") + col("heavy_dice")) / 2
    worst_of = lambda key: {r["name"] for r in sorted(rows, key=lambda r: r[key])[:WORST]}
    gap = col("heavy_dice") - col("tiny_dice")
    lines = ["# Failure analysis (Phase 6)", "",
             "Generated by `src/failure_analysis.py`. TinyNetD-FPN (native) and FPN-R50, seed-0 checkpoint of each cv5 fold, "
             f"on all {len(rows)} images as test images (Phase 4's masks). Dice: unfiltered mask, per image. "
             "Descriptive only: no decision rides on it, and the cause categories were named after looking at the images.", "",
             "## Both models fail on the same images", "",
             f"- Per-image Dice of the two models: Spearman ρ = {spearmanr(col('tiny_dice'), col('heavy_dice'))[0]:.2f}.",
             f"- {len(worst_of('tiny_dice') & worst_of('heavy_dice'))} of each model's {WORST} worst images are shared.",
             f"- FPN-R50 is more than 10 points better on {(gap > 10).sum()} images, the tiny model on {(gap < -10).sum()}.", "",
             "## Where", "",
             f"Mean per-image Dice tracks the labelled pore fraction (Spearman ρ = {spearmanr(mean_dice, col('label_porosity'))[0]:.2f}) "
             f"more than magnification (ρ = {spearmanr(mean_dice, col('magnification'))[0]:.2f}). Series, magnification and pore "
             "fraction are entangled, so the tables are descriptive.", "",
             "| Group | Images | Tiny Dice | FPN-R50 Dice | FPN-R50 − Tiny |", "|---|---|---|---|---|"]
    lp = col("label_porosity")
    cuts = np.quantile(lp, [1 / 3, 2 / 3])
    groups = [(band_name(lo, hi), [r for r in rows if lo <= r["magnification"] < hi]) for lo, hi in MAGNIFICATION_BANDS]
    groups += [(f"labelled pores < {cuts[0]:.0f}% of the image", [r for r in rows if r["label_porosity"] < cuts[0]]),
               (f"labelled pores {cuts[0]:.0f}–{cuts[1]:.0f}%", [r for r in rows if cuts[0] <= r["label_porosity"] < cuts[1]]),
               (f"labelled pores ≥ {cuts[1]:.0f}%", [r for r in rows if r["label_porosity"] >= cuts[1]])]
    groups += [(f"series {s}", [r for r in rows if r["series"] == s]) for s in ("W", "P", "mo", "plain")]
    for label, rs in groups:
        t, h = col("tiny_dice", rs).mean(), col("heavy_dice", rs).mean()
        lines.append(f"| {label} | {len(rs)} | {t:.1f} | {h:.1f} | {h - t:+.1f} |")
    lines += ["", "## What kind of error", ""]
    for model, key in MODELS.items():
        missed, extra = col(f"{key}_missed"), col(f"{key}_extra")
        share = lambda v: 100 * v.sum() / (missed + extra).sum()
        worst_share = 100 * (missed + extra)[np.argsort(mean_dice)[:WORST]].sum() / (missed + extra).sum()
        lines.append(f"- {model}: {share(extra):.0f}% of wrong pixels are predicted pores that are not labelled, {share(missed):.0f}% "
                     f"labelled pores missed. The {WORST} worst images hold {worst_share:.0f}% of the wrong pixels: low per-image Dice "
                     "comes mostly from images with few pores, while wrong pixels are spread over all images.")
    counts = {c: [n for n, (cause, _) in causes.items() if cause == c] for c in CAUSES}
    lines += ["", f"## Why: the {WORST} worst images", "",
              "| Cause | Images | What happens |", "|---|---|---|"]
    lines += [f"| {c} | {len(names)}: {', '.join(names)} | {CAUSES[c][0]} |" for c, names in counts.items() if names]
    lines += ["", "| Image | Magnification | Labelled pores (% / count) | Tiny Dice | FPN-R50 Dice | Cause | Note |",
              "|---|---|---|---|---|---|---|"]
    for r in rows[:WORST]:
        cause, note = causes.get(r["name"], ("not judged", ""))
        lines.append(f"| {r['name']} | ×{r['magnification']:,.0f} | {r['label_porosity']:.1f} / {r['label_pores']} | "
                     f"{r['tiny_dice']:.0f} | {r['heavy_dice']:.0f} | {cause} | {note} |")
    lines += ["", "## Figure", "", f"- `{FIGURE.relative_to(PROJECT_ROOT).as_posix()}`: one example per cause, the tiny model's overlay."]
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheets", type=Path, help="write contact sheets of the worst images here")
    args = parser.parse_args()
    rows = per_image()
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"wrote {OUT_CSV.relative_to(PROJECT_ROOT)}", flush=True)
    if args.sheets:
        sheets(rows, args.sheets)
        print(f"wrote contact sheets to {args.sheets}", flush=True)
    with open(CAUSES_CSV, newline="") as f:
        causes = {r["name"]: (r["cause"], r["note"]) for r in csv.DictReader(f)}
    unknown = {c for c, _ in causes.values()} - set(CAUSES)
    if unknown:
        raise ValueError(f"unknown causes in {CAUSES_CSV.name}: {unknown}")
    figure(rows, causes, FIGURE)
    OUT_MD.write_text("\n".join(report(rows, causes)) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD.relative_to(PROJECT_ROOT)} and {FIGURE.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()

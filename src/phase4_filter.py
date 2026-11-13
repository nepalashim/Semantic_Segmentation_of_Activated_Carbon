"""Phase 4, steps 1-2: pore instances and a speck filter chosen on validation images.

Every mask, from any model, goes through the same post-processing (src/pores.py):
  1. the resolvability floor (labels too)
  2. a speck filter, one of three families:
       floor   nothing more
       area    remove components smaller than A px            (Phase 1's filter)
       peak    remove components with no pixel of p >= t      (hysteresis: one confident pixel)
  3. instance separation at neck 0.5 (labels too)
In each fold, each family's parameter maximizes pooled pore F1 on the fold's validation images and is
then applied once to its test images. Pores match at IoU > 0.5. Pixel metrics (Dice, porosity) are
against the raw labels; pore metrics against the floored, split labels.

Writes results/phase4_filter.csv (one row per model and family, test images of all folds) and
results/phase4_filter.json (choices and per-image test counts, read by later Phase 4 steps).

Usage:  python -m src.phase4_filter [--models ...]
"""

import argparse
import csv
import json

import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from scipy import ndimage

from src.data import PROJECT_ROOT, list_samples, load_mask, pixel_sizes
from src.metrics import dice_iou
from src.pores import NECK, instance_areas, keep_components, match_instances, split_pores
from src.predict_probs import FOLDS, MODELS, folder
from src.splits import load_fold

RESULTS = PROJECT_ROOT / "results"
OUT_CSV, OUT_JSON = RESULTS / "phase4_filter.csv", RESULTS / "phase4_filter.json"
AREAS = (16, 64, 256, 1024)
PEAKS = (0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)
SETTINGS = [("floor", 0)] + [("area", a) for a in AREAS] + [("peak", t) for t in PEAKS]
FAMILIES = ("floor", "area", "peak")
SIZE_BINS = (0, 100, 1000, np.inf)  # true-pore area in px: < 100 (diameter < 11 px), 100-1000, >= 1000
# columns of a score row
COLS = ["pred", "gt", "matched", "pred_cc", "gt_cc", "matched_cc", "tp", "fp", "fn", "porosity_err",
        *[f"gt_bin{i}" for i in range(3)], *[f"matched_bin{i}" for i in range(3)]]
C = {c: i for i, c in enumerate(COLS)}


def labels_of(mask: np.ndarray, nm: float) -> dict:
    """Floored label mask, its instances, components and instance size bins."""
    floored = keep_components(mask, nm)
    inst, n = split_pores(floored)
    cc, n_cc = ndimage.label(floored)
    bins = np.digitize(instance_areas(inst, n), SIZE_BINS) - 1
    return {"raw": mask, "inst": inst, "n": n, "cc": cc, "n_cc": n_cc, "bins": bins}


def apply_filter(mask, prob, nm, family, value):
    if family == "area":
        return keep_components(mask, nm, min_area=value)
    if family == "peak":
        return keep_components(mask, nm, prob=prob, min_peak=value)
    return keep_components(mask, nm)


def score_image(mask_path, gt: dict, nm: float, settings=SETTINGS) -> np.ndarray:
    """One row of COLS per setting (default: every one in SETTINGS)."""
    mask = np.asarray(Image.open(mask_path)) > 0
    prob = np.asarray(Image.open(mask_path.with_name(mask_path.stem + "_p.png"))) / 256.0  # rounded down
    raw, rows = gt["raw"], []
    for family, value in settings:
        kept = apply_filter(mask, prob, nm, family, value)
        inst, n = split_pores(kept, NECK)
        hit_gt, _ = match_instances(inst, n, gt["inst"], gt["n"])
        cc, n_cc = ndimage.label(kept)
        hit_cc, _ = match_instances(cc, n_cc, gt["cc"], gt["n_cc"])
        rows.append([n, gt["n"], hit_gt.sum(), n_cc, gt["n_cc"], hit_cc.sum(),
                     (kept & raw).sum(), (kept & ~raw).sum(), (~kept & raw).sum(), kept.mean() - raw.mean(),
                     *[(gt["bins"] == b).sum() for b in range(3)], *[(hit_gt & (gt["bins"] == b)).sum() for b in range(3)]])
    return np.array(rows, float)


def f1(rows: np.ndarray, pred="pred", gt="gt", matched="matched") -> tuple[float, float, float]:
    """Pooled precision, recall and F1 from count rows (..., COLS) summed over the first axis."""
    m, p, g = rows[..., C[matched]].sum(0), rows[..., C[pred]].sum(0), rows[..., C[gt]].sum(0)
    precision, recall = m / np.maximum(p, 1), m / np.maximum(g, 1)
    return precision, recall, np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0.0)


def choose(val_rows: np.ndarray) -> dict[str, int]:
    """Index into SETTINGS of each family's best setting on validation (first one on ties), and of the
    best setting of any family ("any", the filter later Phase 4 steps use)."""
    score = f1(val_rows)[2]
    best = lambda indices: max(indices, key=lambda i: (score[i], -i))
    return {**{fam: best([i for i, s in enumerate(SETTINGS) if s[0] == fam]) for fam in FAMILIES},
            "any": best(range(len(SETTINGS)))}


def f1_interval(a: np.ndarray, b: np.ndarray | None, ids: np.ndarray, draws=10000, seed=0) -> list[float]:
    """95% interval of pooled pore F1 (a) or of F1(a) - F1(b), resampling whole zoom series.
    a, b: (images, COLS) count rows."""
    unique = np.unique(ids)
    sums = lambda r: np.stack([r[ids == g].sum(0) for g in unique])
    picks = np.random.default_rng(seed).integers(0, len(unique), (draws, len(unique)))
    value = f1(sums(a)[picks].transpose(1, 0, 2))[2]  # pooled F1 of each draw
    if b is not None:
        value = value - f1(sums(b)[picks].transpose(1, 0, 2))[2]
    return (100 * np.percentile(value, [2.5, 97.5])).round(1).tolist()


def summary(model: str, family: str, rows: np.ndarray, val_rows: np.ndarray, picks: list, ids: np.ndarray) -> dict:
    precision, recall, score = (100 * float(v) for v in f1(rows))
    _, _, score_cc = f1(rows, "pred_cc", "gt_cc", "matched_cc")
    dice = [dice_iou(*r[[C["tp"], C["fp"], C["fn"]]].astype(int))[0] for r in rows]
    bins = {f"recall_{lo:g}-{hi:g}px": round(100 * rows[:, C[f"matched_bin{i}"]].sum() / max(rows[:, C[f"gt_bin{i}"]].sum(), 1), 1)
            for i, (lo, hi) in enumerate(zip(SIZE_BINS[:-1], SIZE_BINS[1:]))}
    label = (lambda s: f"{s[0]}:{s[1]:g}") if family == "any" else (lambda s: f"{s[1]:g}")
    return {"model": model, "filter": family, "picks": " ".join(label(s) for s in picks),
            "val_pore_f1": round(100 * float(f1(val_rows)[2]), 1),
            "pore_f1": round(score, 1), "pore_f1_interval": f1_interval(rows, None, ids),
            "precision": round(precision, 1), "recall": round(recall, 1), **bins,
            "pore_f1_components": round(100 * float(score_cc), 1),
            "pred_per_image": round(rows[:, C["pred"]].mean(), 1), "gt_per_image": round(rows[:, C["gt"]].mean(), 1),
            "count_error": round(np.abs(rows[:, C["pred"]] - rows[:, C["gt"]]).mean(), 1),
            "dice": round(100 * float(np.mean(dice)), 1), "porosity_error_pp": round(100 * np.abs(rows[:, C["porosity_err"]]).mean(), 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS)
    args = parser.parse_args()
    nm = pixel_sizes()
    groups = json.loads((PROJECT_ROOT / "splits" / "groups.json").read_text())
    samples = list_samples()
    gts = dict(zip([s["name"] for s in samples],
                   Parallel(n_jobs=8)(delayed(labels_of)(load_mask(s["mask"]), nm[s["name"]]) for s in samples)))
    print(f"labels: {sum(g['n_cc'] for g in gts.values())} components, {sum(g['n'] for g in gts.values())} pores "
          f"after the floor and the split", flush=True)

    # with --models, the other models' earlier results are kept
    saved = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"models": {}}
    saved.update({"settings": SETTINGS, "cols": COLS, "neck": NECK})
    rows_out = []
    if OUT_CSV.exists():
        with open(OUT_CSV, newline="") as f:
            rows_out = [r for r in csv.DictReader(f) if r["model"] not in args.models]
    for model in args.models:
        families = (*FAMILIES, "any")
        test_rows, val_rows, test_names, choices = {f: [] for f in families}, {f: [] for f in families}, [], []
        for fold in FOLDS:
            parts = load_fold("cv5", fold)
            score = lambda role: np.stack(Parallel(n_jobs=8)(delayed(score_image)(
                folder(model, fold, role) / f"{n}.png", gts[n], nm[n]) for n in parts[role]))
            val, test = score("val"), score("test")
            picked = choose(val)
            choices.append({fam: SETTINGS[i] for fam, i in picked.items()})
            for fam, i in picked.items():
                test_rows[fam].append(test[:, i])
                val_rows[fam].append(val[:, i])
            test_names += parts["test"]
        ids = np.array([groups[n] for n in test_names])
        model_rows = {fam: np.concatenate(r) for fam, r in test_rows.items()}
        for fam in families:
            rows_out.append(summary(model, fam, model_rows[fam], np.concatenate(val_rows[fam]), [c[fam] for c in choices], ids))
            print(rows_out[-1], flush=True)
        rows_out[-2]["peak_minus_area"] = f1_interval(model_rows["peak"], model_rows["area"], ids)  # the peak row
        saved["models"][model] = {"choices": choices, "test_names": test_names,
                                  "test_rows": {fam: r.tolist() for fam, r in model_rows.items()},
                                  "val_rows": {fam: np.concatenate(r).tolist() for fam, r in val_rows.items()}}

    fields = list(dict.fromkeys(k for r in rows_out for k in r))
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows_out)
    OUT_JSON.write_text(json.dumps(saved))
    print(f"wrote {OUT_CSV.relative_to(PROJECT_ROOT)} and {OUT_JSON.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

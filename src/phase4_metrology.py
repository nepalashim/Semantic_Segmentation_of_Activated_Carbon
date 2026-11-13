"""Phase 4, steps 3-5: physical measurements from every model's masks, against the labels.

Each mask gets its fold's post-processing (src/phase4_filter.py: floor, the validation-chosen speck
filter of any family, split at neck 0.5); the labels get the floor and the split. Per image:
  porosity      pore area fraction (prediction after the filter; raw label)
  PSD           area-weighted pore-size distribution from local thickness (src/pores.py), in nm;
                distance to the label's: Wasserstein-1 of log10(diameter), in decades (a uniform
                2x size error = 0.30); d50 = area-weighted median diameter
  classes       IUPAC classes by local thickness: micro < 2 nm, meso 2-50 nm, macro > 50 nm, as
                fractions of the pore area; pore counts per class by equivalent diameter, and how
                many of them match a pore of the other mask (IoU > 0.5; recall and precision per class)
  floor         smallest measurable diameter in nm at the pixel size the model works at (native,
                1/2, 1/4, or D's band)
Validation and test images are both processed; only validation results make choices.

Writes results/phase4_metrology.json.

Usage:  python -m src.phase4_metrology [--models ...]
"""

import argparse
import json

import numpy as np
import torch
from joblib import Parallel, delayed
from PIL import Image
from scipy import stats

from src.data import PROJECT_ROOT, list_samples, load_mask, pixel_sizes
from src.models import band_factor, band_target, parse_name
from src.phase4_filter import OUT_JSON as FILTER_JSON
from src.phase4_filter import apply_filter
from src.pores import (NECK, RESOLUTION_NM, instance_areas, keep_components, local_thickness, match_instances,
                       min_diameter_px, split_pores)
from src.predict_probs import FOLDS, INT8, MODELS, folder
from src.splits import load_fold

OUT = PROJECT_ROOT / "results" / "phase4_metrology.json"
MESO, MACRO = 2.0, 50.0  # nm, IUPAC class limits
PSD_EDGES = np.round(np.arange(-0.5, 4.81, 0.1), 2)  # log10 nm: 0.3 nm to 65 um, for pooled PSD plots


def working_factor(model: str, nm: float) -> float:
    """Shrink factor at which the model sees an image (1 = native)."""
    base = model.removesuffix(INT8)
    if base == "rf":
        return 1.0
    target = band_target(base)
    if target is not None:
        return float(band_factor(torch.tensor([nm], dtype=torch.float32), target)[0])
    return parse_name(base)[1]


def measure(mask: np.ndarray, nm: float) -> dict:
    """Porosity, local-thickness levels (log10 nm) with pixel counts, pore instances and their diameters (nm)."""
    thickness = local_thickness(mask)
    values, counts = np.unique(thickness[mask], return_counts=True)
    inst, n = split_pores(mask, NECK)
    diameters = 2 * np.sqrt(instance_areas(inst, n) / np.pi) * nm
    return {"porosity": float(mask.mean()), "levels": np.log10(values * nm), "counts": counts, "diameters": diameters,
            "inst": inst, "n": n}


def size_class(diameters: np.ndarray) -> np.ndarray:
    """0 micro, 1 meso, 2 macro, by equivalent diameter in nm."""
    return np.digitize(diameters, (MESO, MACRO))


def weighted_median(levels, counts) -> float:
    if len(levels) == 0:
        return float("nan")
    cdf = np.cumsum(counts) / counts.sum()
    return float(levels[np.searchsorted(cdf, 0.5)])


def class_fractions(levels, counts) -> list[float]:
    """Area fractions of micro, meso and macro pores by local thickness."""
    nm = 10.0 ** levels
    total = max(counts.sum(), 1)
    return [float(counts[nm < MESO].sum() / total), float(counts[(nm >= MESO) & (nm < MACRO)].sum() / total),
            float(counts[nm >= MACRO].sum() / total)]


def compare(pred: dict, gt: dict, raw_porosity: float, nm: float, factor: float) -> dict:
    defined = len(pred["levels"]) > 0 and len(gt["levels"]) > 0
    w1 = float(stats.wasserstein_distance(pred["levels"], gt["levels"], pred["counts"], gt["counts"])) if defined else float("nan")
    hist = lambda m: np.histogram(m["levels"], PSD_EDGES, weights=m["counts"])[0].astype(int).tolist()
    count_classes = lambda d: np.bincount(size_class(d), minlength=3).astype(int).tolist()
    hit_gt, hit_pred = match_instances(pred["inst"], pred["n"], gt["inst"], gt["n"])
    matched = lambda d, hit: np.bincount(size_class(d)[hit], minlength=3).astype(int).tolist()
    return {"porosity_pred": pred["porosity"], "porosity_gt": raw_porosity, "psd_w1": w1,
            "matched_classes_gt": matched(gt["diameters"], hit_gt), "matched_classes_pred": matched(pred["diameters"], hit_pred),
            "d50_pred": weighted_median(pred["levels"], pred["counts"]), "d50_gt": weighted_median(gt["levels"], gt["counts"]),
            "classes_pred": class_fractions(pred["levels"], pred["counts"]), "classes_gt": class_fractions(gt["levels"], gt["counts"]),
            "count_classes_pred": count_classes(pred["diameters"]), "count_classes_gt": count_classes(gt["diameters"]),
            "psd_pred": hist(pred), "psd_gt": hist(gt), "factor": factor,
            "floor_nm": float(min_diameter_px(nm / factor) * nm / factor)}


def image_job(model, mask_path, choice, gt: dict, raw_porosity, nm) -> dict:
    mask = np.asarray(Image.open(mask_path)) > 0
    prob = np.asarray(Image.open(mask_path.with_name(mask_path.stem + "_p.png"))) / 256.0
    kept = apply_filter(mask, prob, nm, *choice)
    return compare(measure(kept, nm), gt, raw_porosity, nm, working_factor(model, nm))


def label_job(sample, nm) -> tuple[dict, float]:
    raw = load_mask(sample["mask"])
    return measure(keep_components(raw, nm), nm), float(raw.mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS)
    args = parser.parse_args()
    nm = pixel_sizes()
    filters = json.loads(FILTER_JSON.read_text())["models"]
    samples = list_samples()
    labels = dict(zip([s["name"] for s in samples],
                      Parallel(n_jobs=8)(delayed(label_job)(s, nm[s["name"]]) for s in samples)))
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out.update({"psd_edges": PSD_EDGES.tolist(), "resolution_nm": RESOLUTION_NM, "neck": NECK,
                "labels": {n: {"porosity": p, "d50": weighted_median(m["levels"], m["counts"]),
                               "classes": class_fractions(m["levels"], m["counts"]),
                               "diameters_nm": m["diameters"].round(2).tolist()} for n, (m, p) in labels.items()}})
    out.setdefault("models", {})
    for model in args.models:
        entry = {"val": {}, "test": {}}
        for fold in FOLDS:
            choice = filters[model]["choices"][fold]["any"]
            parts = load_fold("cv5", fold)
            for role in ("val", "test"):
                names = parts[role]
                results = Parallel(n_jobs=8)(delayed(image_job)(model, folder(model, fold, role) / f"{n}.png", choice,
                                                                labels[n][0], labels[n][1], nm[n]) for n in names)
                entry[role].update({n: {"fold": fold, **r} for n, r in zip(names, results)})
        out["models"][model] = entry
        test = entry["test"].values()
        print(f"{model}: porosity MAE {100 * np.mean([abs(r['porosity_pred'] - r['porosity_gt']) for r in test]):.2f} pp, "
              f"PSD W1 {np.nanmean([r['psd_w1'] for r in test]):.3f} dec (test)", flush=True)
        OUT.write_text(json.dumps(out))
    print(f"wrote {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

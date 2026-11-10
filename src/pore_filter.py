"""Effect of removing small predicted components on pore-level metrics.

Native-resolution predictions contain many tiny false pores, and pore F1 and count error weigh each
one like a real pore. This re-scores the saved cv5 test predictions with a minimum component area.
Each fold's area is the one maximizing pooled pore F1 on the other folds' test images, so no image
influences its own threshold. Writes results/pore_filter.csv.

Usage:  python -m src.pore_filter
"""

import csv

import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from scipy import ndimage

from src.data import PROJECT_ROOT, list_samples, load_mask
from src.metrics import dice_iou, match_pores

RESULTS = PROJECT_ROOT / "results"
OUT = RESULTS / "pore_filter.csv"
MIN_AREAS = (0, 16, 64, 256, 1024, 4096)
CLASSICAL = ("otsu", "adaptive", "watershed", "rf")
PRED, GT, MATCHED, DICE, COUNT_ERROR, POROSITY_ERROR = range(6)


def remove_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Keep only the connected components of at least `min_area` pixels."""
    labels, n = ndimage.label(mask)
    keep = np.bincount(labels.ravel(), minlength=n + 1) >= min_area
    keep[0] = False
    return keep[labels]


def score_image(pred_path, gt: np.ndarray, min_areas=MIN_AREAS) -> np.ndarray:
    """One row per minimum area: pores predicted, true and matched, Dice, count and porosity errors."""
    pred = np.asarray(Image.open(pred_path)) > 0
    rows = []
    for area in min_areas:
        kept = remove_small(pred, area)
        pores = match_pores(kept, gt)
        dice = dice_iou(int((kept & gt).sum()), int((kept & ~gt).sum()), int((~kept & gt).sum()))[0]
        rows.append((pores["pores_pred"], pores["pores_gt"], pores["pores_matched"], dice,
                     abs(pores["pores_pred"] - pores["pores_gt"]), 100 * abs(kept.mean() - gt.mean())))
    return np.array(rows, float)


def pooled_f1(scores: np.ndarray) -> float:
    """Pore F1 from counts summed over images; `scores` has shape (images, columns)."""
    precision = scores[:, MATCHED].sum() / max(scores[:, PRED].sum(), 1)
    recall = scores[:, MATCHED].sum() / max(scores[:, GT].sum(), 1)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def cross_fit(scores: np.ndarray, folds: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Scores with each fold filtered at the area index chosen on the other folds.

    `scores` has shape (images, areas, columns). Returns the held-out rows and the chosen indices.
    """
    held, picks = [], []
    for fold in np.unique(folds):
        best = int(np.argmax([pooled_f1(scores[folds != fold, a]) for a in range(scores.shape[1])]))
        picks.append(best)
        held.append(scores[folds == fold, best])
    return np.concatenate(held), picks


def summary_row(method: str, min_area, scores: np.ndarray, picks="") -> dict:
    return {"method": method, "min_area": min_area, "pore_f1": round(100 * pooled_f1(scores), 2),
            "pred_per_image": round(scores[:, PRED].mean(), 2), "count_error": round(scores[:, COUNT_ERROR].mean(), 2),
            "dice": round(100 * scores[:, DICE].mean(), 2), "porosity_error_pp": round(scores[:, POROSITY_ERROR].mean(), 2),
            "picks": picks}


def main():
    masks = {s["name"]: load_mask(s["mask"]) for s in list_samples()}
    networks = sorted(p.parent.name for p in (RESULTS / "ours").glob("*/pred"))
    sources = [(m, RESULTS / "classical" / m / "pred") for m in CLASSICAL] + [(m, RESULTS / "ours" / m / "pred") for m in networks]
    rows = []
    for method, folder in sources:
        jobs = [(path, int(run.name[len("cv5-f")])) for run in sorted(folder.glob("cv5-f*")) for path in sorted(run.glob("*.png"))]
        if not jobs:
            continue
        scores = np.stack(Parallel(n_jobs=8)(delayed(score_image)(path, masks[path.stem]) for path, _ in jobs))
        folds = np.array([fold for _, fold in jobs])
        rows += [summary_row(method, area, scores[:, i]) for i, area in enumerate(MIN_AREAS)]
        held, picks = cross_fit(scores, folds)
        rows.append(summary_row(method, "cross-fitted", held, " ".join(str(MIN_AREAS[i]) for i in picks)))
        print(rows[-1], flush=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

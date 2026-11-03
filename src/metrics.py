"""Segmentation and pore-metrology metrics on binary masks.

`evaluate_pair` scores one image (boolean HxW prediction and ground truth) and returns a flat
dict. `aggregate` combines those dicts over a test set in two ways:
  per-image mean: average of per-image scores; every image counts equally
  pooled:         TP/FP/FN (or matched pores) summed over images first; every pixel counts equally
Both masks empty counts as perfect agreement (Dice = IoU = 1).
"""

import numpy as np
from scipy import ndimage, stats


def dice_iou(tp: int, fp: int, fn: int) -> tuple[float, float]:
    if tp + fp + fn == 0:
        return 1.0, 1.0
    return 2 * tp / (2 * tp + fp + fn), tp / (tp + fp + fn)


def _boundary(mask: np.ndarray) -> np.ndarray:
    # border_value=1 so the image edge itself is not treated as a pore boundary
    return mask & ~ndimage.binary_erosion(mask, border_value=1)


def boundary_f1(pred: np.ndarray, gt: np.ndarray, tolerance: float = 2.0) -> float:
    """F1 of boundary pixels lying within `tolerance` px of the other mask's boundary."""
    bp, bg = _boundary(pred), _boundary(gt)
    if not bp.any() and not bg.any():
        return 1.0
    if not bp.any() or not bg.any():
        return 0.0
    precision = (ndimage.distance_transform_edt(~bg)[bp] <= tolerance).mean()
    recall = (ndimage.distance_transform_edt(~bp)[bg] <= tolerance).mean()
    return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))


def match_pores(pred: np.ndarray, gt: np.ndarray, iou_threshold: float = 0.5) -> dict:
    """Count predicted and true pores (connected components) and matches with IoU > threshold.

    With a threshold >= 0.5 a pore can have at most one partner, so no assignment step is needed.
    """
    if iou_threshold < 0.5:
        raise ValueError("thresholds below 0.5 need an explicit one-to-one assignment")
    lp, n_pred = ndimage.label(pred)
    lg, n_gt = ndimage.label(gt)
    matched = 0
    if n_pred and n_gt:
        joint = np.bincount(lp.ravel().astype(np.int64) * (n_gt + 1) + lg.ravel(),
                            minlength=(n_pred + 1) * (n_gt + 1)).reshape(n_pred + 1, n_gt + 1)
        inter = joint[1:, 1:]
        area_p, area_g = joint[1:].sum(axis=1), joint[:, 1:].sum(axis=0)
        iou = inter / (area_p[:, None] + area_g[None, :] - inter)
        matched = int((iou > iou_threshold).sum())
    return {"pores_pred": n_pred, "pores_gt": n_gt, "pores_matched": matched}


def pore_diameters(mask: np.ndarray, nm_per_px: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Equivalent circular diameters (nm) and areas (px) of all pores."""
    labels, n = ndimage.label(mask)
    areas = np.bincount(labels.ravel(), minlength=n + 1)[1:].astype(float)
    return 2 * np.sqrt(areas / np.pi) * nm_per_px, areas


def psd_distance(pred: np.ndarray, gt: np.ndarray) -> float:
    """Wasserstein-1 distance between area-weighted pore-size distributions, in decades.

    Uses log10(diameter), so the value is independent of magnification: a uniform 2x size error
    gives log10(2) = 0.30. Area weighting follows porosimetry (pore area fraction per size) and
    keeps speck-sized false positives from dominating. NaN if either mask has no pores.
    """
    dp, ap = pore_diameters(pred)
    dg, ag = pore_diameters(gt)
    if len(dp) == 0 or len(dg) == 0:
        return float("nan")
    return float(stats.wasserstein_distance(np.log10(dp), np.log10(dg), ap, ag))


def evaluate_pair(pred: np.ndarray, gt: np.ndarray, boundary_tolerance: float = 2.0) -> dict:
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    dice, iou = dice_iou(tp, fp, fn)
    return {
        "tp": tp, "fp": fp, "fn": fn, "dice": dice, "iou": iou,
        "boundary_f1": boundary_f1(pred, gt, boundary_tolerance),
        **match_pores(pred, gt),
        "porosity_pred": float(pred.mean()), "porosity_gt": float(gt.mean()),
        "psd_w1": psd_distance(pred, gt),
    }


def aggregate(rows: list[dict]) -> dict:
    """Summary over per-image results from `evaluate_pair`."""
    col = lambda key: np.array([r[key] for r in rows], dtype=float)
    tp, fp, fn = col("tp").sum(), col("fp").sum(), col("fn").sum()
    pooled_dice, pooled_iou = dice_iou(tp, fp, fn)
    matched, n_pred, n_gt = col("pores_matched").sum(), col("pores_pred").sum(), col("pores_gt").sum()
    pore_p = matched / n_pred if n_pred else float(n_gt == 0)
    pore_r = matched / n_gt if n_gt else 1.0
    psd = col("psd_w1")
    return {
        "n_images": len(rows),
        "dice_mean": col("dice").mean(), "dice_std": col("dice").std(),
        "iou_mean": col("iou").mean(),
        "dice_pooled": pooled_dice, "iou_pooled": pooled_iou,
        "boundary_f1_mean": col("boundary_f1").mean(),
        "pore_precision": pore_p, "pore_recall": pore_r,
        "pore_f1": 0.0 if pore_p + pore_r == 0 else 2 * pore_p * pore_r / (pore_p + pore_r),
        "porosity_abs_err_pp": 100 * np.abs(col("porosity_pred") - col("porosity_gt")).mean(),
        "psd_w1_mean": float(np.nanmean(psd)) if np.isfinite(psd).any() else float("nan"),
        "psd_w1_undefined": int(np.isnan(psd).sum()),
    }

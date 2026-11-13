"""Pore-level post-processing shared by every model (Phase 4): resolvability floor, confidence and
area filters, instance separation and instance matching.

Resolvability floor. A pore is measurable only if it spans at least two pixels and at least two
instrument resolution elements (sampling theorem). Every image comes from a Hitachi S-4800 at
10 kV (data/metadata.csv), whose rated resolution is 1.0 nm at 15 kV and 4 mm working distance, so
1.0 nm is a best case for these images. The smallest measurable equivalent diameter is therefore
2 * max(nm_per_px, 1.0 nm): 2 px from 0.5 nm/px upward, 16.7 px at the finest pixel size (0.12 nm/px).
The floor applies to labels and predictions alike; it removes the 1-3 px specks in 12 masks.

Instance separation. Connected components merge touching pores (e.g. image 46), so pore counts and
per-pore sizes need a split. Pores are split with a marker-controlled watershed of the distance transform
(the usual pore-network approach, e.g. SNOW, Gostick 2017). A distance-transform maximum starts its
own pore only if the neck to every larger pore is narrower than `neck` times its own inscribed radius:
h-maxima of log(distance) with h = -log(neck). The criterion is scale-free, so the same value means
the same shape at every magnification.
"""

import math

import numpy as np
from scipy import ndimage
from skimage.morphology import local_maxima, reconstruction
from skimage.segmentation import watershed

RESOLUTION_NM = 1.0  # Hitachi S-4800 rated SE resolution (15 kV, WD 4 mm); our images: 10 kV, WD 8-11 mm
NECK = 0.5


def min_diameter_px(nm_per_px: float, resolution_nm: float = RESOLUTION_NM) -> float:
    """Smallest measurable equivalent diameter in pixels: two pixels and two resolution elements."""
    return 2 * max(1.0, resolution_nm / nm_per_px)


def component_stats(mask: np.ndarray, prob: np.ndarray | None = None):
    """Connected components (4-connectivity) with their areas (px) and maximum probability."""
    labels, n = ndimage.label(mask)
    areas = np.bincount(labels.ravel(), minlength=n + 1)
    peak = None
    if prob is not None:
        peak = np.zeros(n + 1)
        np.maximum.at(peak, labels.ravel(), prob.ravel())
    return labels, n, areas, peak


def keep_components(mask: np.ndarray, nm_per_px: float, prob: np.ndarray | None = None,
                    min_area: float = 0, min_peak: float = 0.0) -> np.ndarray:
    """Remove components below the resolvability floor, smaller than `min_area` px, or whose highest
    probability is below `min_peak` (hysteresis: a pore must contain one confident pixel)."""
    labels, n, areas, peak = component_stats(mask, prob if min_peak > 0 else None)
    floor_area = math.pi / 4 * min_diameter_px(nm_per_px) ** 2
    keep = areas >= max(floor_area, min_area)
    if min_peak > 0:
        keep &= peak >= min_peak
    keep[0] = False
    return keep[labels]


def split_pores(mask: np.ndarray, neck: float = NECK) -> tuple[np.ndarray, int]:
    """Instance labels (1..n) of the pores in a boolean mask; background is 0."""
    if not mask.any():
        return np.zeros(mask.shape, np.int32), 0
    dist = ndimage.distance_transform_edt(mask)
    # inside the mask dist >= 1, so relief >= 0; the background lies far below, so that every pore,
    # even a one-pixel-thin one, keeps its own dome
    relief = np.where(mask, np.log(np.maximum(dist, 1.0)), -100.0)
    # h-dome reconstruction, then its regional maxima: one marker per dome. (skimage's h_maxima marks
    # each equally high top of a dome separately, which split a slit pore with two equal centres.)
    # 8-connectivity throughout: dome tops, their labels and the flooding. (With 4-connected flooding,
    # a pore touching another only at a corner lost its top to the neighbour's higher one.)
    domes = reconstruction(relief + math.log(neck), relief, method="dilation")
    markers, n = ndimage.label(local_maxima(domes, connectivity=2) & mask, structure=np.ones((3, 3)))
    labels = watershed(-relief, markers, mask=mask, connectivity=2)
    return labels.astype(np.int32), n


def match_instances(lp: np.ndarray, n_pred: int, lg: np.ndarray, n_gt: int, iou_threshold: float = 0.5):
    """Indices (0-based) of matched true pores and the IoU matrix rows/cols that match (IoU > threshold).

    With a threshold >= 0.5 every pore has at most one partner, so no assignment step is needed.
    Returns (matched_gt, matched_pred), both boolean arrays.
    """
    if iou_threshold < 0.5:
        raise ValueError("thresholds below 0.5 need an explicit one-to-one assignment")
    matched_gt, matched_pred = np.zeros(n_gt, bool), np.zeros(n_pred, bool)
    if n_pred and n_gt:
        joint = np.bincount(lp.ravel().astype(np.int64) * (n_gt + 1) + lg.ravel(),
                            minlength=(n_pred + 1) * (n_gt + 1)).reshape(n_pred + 1, n_gt + 1)
        inter = joint[1:, 1:]
        area_p, area_g = joint[1:].sum(axis=1), joint[:, 1:].sum(axis=0)
        hit = inter / (area_p[:, None] + area_g[None, :] - inter) > iou_threshold
        matched_pred, matched_gt = hit.any(axis=1), hit.any(axis=0)
    return matched_gt, matched_pred


def instance_areas(labels: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(labels.ravel(), minlength=n + 1)[1:]


def local_thickness(mask: np.ndarray, steps_per_octave: int = 8) -> np.ndarray:
    """Local thickness (px) of every pore pixel: the diameter of the largest disk inside the pore that
    covers it (Hildebrand & Ruegsegger 1997), on a log grid of radii with `steps_per_octave` steps per
    doubling; 0 outside pores. Its area-weighted histogram is the pore-size distribution, defined
    without splitting pores. Pores cut by the image border continue beyond it (the border is not
    treated as a wall)."""
    # A disk inside the mask is 4-connected, so it lies in one component: each component is done alone
    # in its bounding box plus a one-pixel background ring (exact, and fast for many small pores).
    thickness = np.zeros(mask.shape)
    labels, _ = ndimage.label(mask)
    h, w = mask.shape
    for i, box in enumerate(ndimage.find_objects(labels), start=1):
        y0, y1 = max(box[0].start - 1, 0), min(box[0].stop + 1, h)
        x0, x1 = max(box[1].start - 1, 0), min(box[1].stop + 1, w)
        one = labels[y0:y1, x0:x1] == i
        thickness[y0:y1, x0:x1][one] = _thickness(one, steps_per_octave)[one]
    return thickness


def _thickness(mask: np.ndarray, steps_per_octave: int) -> np.ndarray:
    thickness = np.zeros(mask.shape)
    dist = ndimage.distance_transform_edt(mask)
    radii = 2.0 ** (np.arange(0, math.log2(dist.max()) * steps_per_octave + 1) / steps_per_octave)
    h, w = mask.shape
    for r in radii:  # ascending, so a larger fitting disk overwrites a smaller one
        centres = dist >= r
        rows, cols = np.flatnonzero(centres.any(axis=1)), np.flatnonzero(centres.any(axis=0))
        if len(rows) == 0:  # the grid's last radius can exceed the largest inscribed radius
            break
        # only pixels within r of the centres' bounding box can be covered: exact, and much faster for large r
        pad = int(math.ceil(r)) + 1
        y0, y1, x0, x1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, h), max(cols[0] - pad, 0), min(cols[-1] + pad + 1, w)
        covered = ndimage.distance_transform_edt(~centres[y0:y1, x0:x1]) <= r
        thickness[y0:y1, x0:x1][covered & mask[y0:y1, x0:x1]] = 2 * r
    return thickness

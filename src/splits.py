"""Train/val/test splits.

- paper_seed42: the baseline paper's split, reproduced exactly from its code
  (sorted glob + random.seed(42) + random.shuffle; first 25 test, next 25 val, rest train).
- cv5: 5-fold CV stratified by series. Images that show overlapping sample regions are kept
  in the same fold. Overlap = SIFT matches consistent with one similarity transform whose
  scale equals the ratio of the two magnifications (read from the databar), so it also finds
  zoom series and rejects chance texture matches. Fold k is test, fold k+1 is validation,
  the other three train.
- loso: leave-one-series-out, for generalisation to an unseen series.

Run as a script to write splits/*.json and data/overlap_pairs.csv:  python -m src.splits
"""

import csv
import itertools
import json
import random

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

from src.data import DUPLICATES, PROJECT_ROOT, list_samples, load_image
from src.metadata import load_metadata

SPLIT_DIR = PROJECT_ROOT / "splits"
# Scale-consistent inliers needed to call two images overlapping. Cross-series pairs (different
# samples, so never truly overlapping) reach at most 6; same-series zoom pairs reach up to ~800.
MIN_INLIERS = 10
SCALE_TOLERANCE = 0.05  # fitted scale must be within 5% of the magnification ratio


def load_fold(split: str, fold: int = 0) -> dict[str, list[str]]:
    """Train/val/test names of one fold of splits/<split>.json (single-split files ignore `fold`)."""
    folds = json.loads((SPLIT_DIR / f"{split}.json").read_text())
    return folds[fold] if isinstance(folds, list) else folds


def leaked_test_images(split: dict[str, list[str]], min_inliers=MIN_INLIERS) -> set[str]:
    """Test images that duplicate or overlap (data/overlap_pairs.csv) at least one training image."""
    train, test = set(split["train"]), set(split["test"])
    leaked = {t for t in test if DUPLICATES.get(t) in train or any(DUPLICATES.get(n) == t for n in train)}
    with open(PROJECT_ROOT / "data" / "overlap_pairs.csv", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["inliers"]) < min_inliers:
                continue
            for t, other in ((row["a"], row["b"]), (row["b"], row["a"])):
                if t in test and (other in train or DUPLICATES.get(other) in train):
                    leaked.add(t)
    return leaked


def paper_split() -> dict[str, list[str]]:
    names = [s["name"] for s in list_samples(drop_duplicates=False)]
    random.seed(42)
    random.shuffle(names)
    return {"train": names[50:], "val": names[25:50], "test": names[:25]}


def _features(samples, n_features=2000):
    sift = cv2.SIFT_create(nfeatures=n_features)
    return [sift.detectAndCompute(load_image(s["image"]), None) for s in samples]


def overlap_inliers(samples) -> list[tuple[str, str, int, float, float]]:
    """For every image pair: (a, b, inliers, fitted scale, magnification ratio).

    inliers counts SIFT matches consistent with one similarity transform, and is set to 0
    when that transform's scale disagrees with the magnification ratio (a chance match).
    """
    meta = load_metadata()
    mags = [float(meta[s["name"]]["magnification"]) for s in samples]
    feats = _features(samples)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = []
    for i, j in itertools.combinations(range(len(samples)), 2):
        (kp_i, des_i), (kp_j, des_j) = feats[i], feats[j]
        good = [m for m, n in matcher.knnMatch(des_i, des_j, k=2) if m.distance < 0.75 * n.distance]
        inliers, scale, expected = 0, 0.0, mags[j] / mags[i]
        if len(good) >= 8:
            src = np.float32([kp_i[m.queryIdx].pt for m in good])
            dst = np.float32([kp_j[m.trainIdx].pt for m in good])
            transform, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                          ransacReprojThreshold=5.0)
            if transform is not None:
                scale = float(np.hypot(transform[0, 0], transform[0, 1]))
                if abs(scale / expected - 1) <= SCALE_TOLERANCE:
                    inliers = int(mask.sum())
        pairs.append((samples[i]["name"], samples[j]["name"], inliers, scale, expected))
    return pairs


def overlap_groups(names: list[str], pairs, min_inliers=MIN_INLIERS) -> np.ndarray:
    """Connected components of the 'overlaps with' graph; one group id per name."""
    index = {n: k for k, n in enumerate(names)}
    edges = [(index[a], index[b]) for a, b, inl, *_ in pairs if inl >= min_inliers]
    rows, cols = (np.array(x, dtype=int) for x in zip(*edges)) if edges else (np.array([], int),) * 2
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(names),) * 2)
    return connected_components(graph, directed=False)[1]


def cv_splits(names, series, groups, k=5, seed=0) -> list[dict[str, list[str]]]:
    folds = [test for _, test in
             StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(names, series, groups)]
    splits = []
    for f in range(k):
        test, val = folds[f], folds[(f + 1) % k]
        train = [i for i in range(len(names)) if i not in set(test) | set(val)]
        splits.append({part: sorted(names[i] for i in idx)
                       for part, idx in (("train", train), ("val", val), ("test", test))})
    return splits


def loso_splits(names, series, groups, seed=0) -> list[dict[str, list[str]]]:
    splits = []
    for held_out in sorted(set(series)):
        rest = [i for i, s in enumerate(series) if s != held_out]
        _, val = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(
            rest, [series[i] for i in rest], [groups[i] for i in rest]))
        val = {rest[i] for i in val}
        splits.append({
            "held_out_series": held_out,
            "train": sorted(names[i] for i in rest if i not in val),
            "val": sorted(names[i] for i in val),
            "test": sorted(names[i] for i, s in enumerate(series) if s == held_out),
        })
    return splits


def main():
    samples = list_samples()  # duplicate img_79 excluded
    names, series = [s["name"] for s in samples], [s["series"] for s in samples]

    pairs = overlap_inliers(samples)
    (PROJECT_ROOT / "data").mkdir(exist_ok=True)
    with open(PROJECT_ROOT / "data" / "overlap_pairs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["a", "b", "inliers", "fitted_scale", "magnification_ratio"])
        writer.writerows(sorted(((a, b, inl, round(s, 4), round(e, 4)) for a, b, inl, s, e in pairs
                                 if inl > 0), key=lambda p: -p[2]))
    groups = overlap_groups(names, pairs)

    SPLIT_DIR.mkdir(exist_ok=True)
    outputs = {
        "paper_seed42.json": paper_split(),
        "cv5.json": cv_splits(names, series, groups),
        "loso.json": loso_splits(names, series, groups),
        "groups.json": {n: int(g) for n, g in zip(names, groups)},
    }
    for filename, obj in outputs.items():
        (SPLIT_DIR / filename).write_text(json.dumps(obj, indent=1))

    inl = np.array([p[2] for p in pairs])
    print(f"{len(pairs)} pairs; scale-consistent inlier histogram:",
          {f"{lo}-{hi - 1}": int(((inl >= lo) & (inl < hi)).sum())
           for lo, hi in [(1, 10), (10, 15), (15, 30), (30, 60), (60, 100), (100, 10**6)]})
    sizes = np.bincount(groups)
    print(f"{len(sizes)} overlap groups; multi-image groups:",
          [sorted(n for n, g in zip(names, groups) if g == gid) for gid in np.flatnonzero(sizes > 1)])


if __name__ == "__main__":
    main()

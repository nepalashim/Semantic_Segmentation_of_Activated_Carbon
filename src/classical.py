"""Classical (non-deep) baselines, evaluated on the same folds and metrics as the networks.

  otsu       global Otsu threshold; pores are darker than the surface. No parameters.
  adaptive   a pixel is pore if it is darker than its local Gaussian-weighted mean by `offset`,
             then morphological opening and closing with a disk of `radius` (0 = none).
  watershed  marker-controlled watershed on the gradient of the smoothed image: the darkest
             `pore_pct` percent of pixels seed pores, those above the `solid_pct` percentile seed
             the surface, and flooding assigns the rest.
  rf         Ilastik-style random forest on a multi-scale filter bank (raw intensity plus Gaussian,
             LoG, gradient magnitude, DoG, structure-tensor and Hessian eigenvalues at 6 scales:
             49 features). Fitted on pixels sampled from the train images (2,000 pore + 2,000
             background per image); probability threshold chosen on the val images.

The adaptive and watershed parameters are chosen on the fold's train+val images by mean per-image
Dice. All methods see databar-cropped, native-resolution images. Test folds are scored once.

Usage:  python -m src.classical --methods otsu adaptive watershed rf --folds 0 1 2 3 4
"""

import argparse
import functools
import itertools
import json
import pickle
import time

import cv2
import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from scipy import ndimage
from skimage.feature import hessian_matrix, hessian_matrix_eigvals, structure_tensor, structure_tensor_eigenvalues
from skimage.filters import sobel, threshold_otsu
from skimage.segmentation import watershed
from sklearn.ensemble import RandomForestClassifier

from src.data import PROJECT_ROOT, list_samples, load_image, load_mask
from src.metrics import aggregate, dice_iou, evaluate_pair
from src.provenance import code_version
from src.splits import load_fold

cv2.setNumThreads(1)  # grid search parallelizes over images; timed predictions stay single-threaded

RESULTS_DIR = PROJECT_ROOT / "results" / "classical"
# Widened after a first run chose values at the old edges (adaptive: sigma 128, radius 8 in every fold).
ADAPTIVE_GRID = {"sigma": (4, 8, 16, 32, 64, 128, 256, 512), "offset": (-8, -4, 0, 4, 8, 12, 16, 24, 32),
                 "radius": (0, 1, 2, 4, 8, 16, 32)}
WATERSHED_GRID = {"sigma": (0.5, 1, 2, 4, 8, 16), "pore_pct": (0.5, 1, 2, 5, 10, 20), "solid_pct": (30, 50, 70, 90)}
RF_SIGMAS = (0.7, 1.0, 1.6, 3.5, 5.0, 10.0)
RF_THRESHOLDS = np.round(np.arange(0.1, 0.91, 0.05), 2)
PIXELS_PER_CLASS = 2000


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    return dice_iou(int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum()))[0]


def filter_bank(image: np.ndarray) -> np.ndarray:
    """HxWx49 float32 features."""
    img = image.astype(np.float32)
    features = [img]
    for s in RF_SIGMAS:
        smooth = ndimage.gaussian_filter(img, s)
        features += [smooth, ndimage.gaussian_laplace(img, s), ndimage.gaussian_gradient_magnitude(img, s),
                     smooth - ndimage.gaussian_filter(img, 0.66 * s)]
        features += list(structure_tensor_eigenvalues(structure_tensor(img, sigma=s, mode="reflect", order="rc")))
        features += list(hessian_matrix_eigvals(hessian_matrix(img, sigma=s, mode="reflect", order="rc",
                                                               use_gaussian_derivatives=True)))
    return np.stack(features, axis=-1).astype(np.float32)


def sample_pixels(sample: dict, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    features = filter_bank(load_image(sample["image"])).reshape(-1, 1 + 8 * len(RF_SIGMAS))
    labels = load_mask(sample["mask"]).ravel()
    rng = np.random.default_rng(seed)
    picked = [rng.choice(np.flatnonzero(labels == c), min(PIXELS_PER_CLASS, int((labels == c).sum())), replace=False)
              for c in (True, False)]
    idx = np.concatenate(picked)
    return features[idx], labels[idx]


def rf_probability(forest, image: np.ndarray, stride: int = 1) -> np.ndarray:
    features = filter_bank(image)[::stride, ::stride]
    flat = features.reshape(-1, features.shape[-1])
    prob = np.concatenate([forest.predict_proba(chunk)[:, 1] for chunk in np.array_split(flat, 8)])
    return prob.reshape(features.shape[:2])


def save(method: str, split: str, fold: int, rows: list[dict], preds: dict, extra: dict):
    tag = f"{split}-f{fold}"
    pred_dir = RESULTS_DIR / method / "pred" / tag
    pred_dir.mkdir(parents=True, exist_ok=True)
    for name, pred in preds.items():
        Image.fromarray(pred).save(pred_dir / f"{name}.png")
    result = {"method": method, "split": split, "fold": fold, "code": code_version(), **extra,
              "test": aggregate(rows), "per_image": rows}
    (RESULTS_DIR / method / f"{tag}.json").write_text(json.dumps(result, indent=1))
    t = result["test"]
    print(f"{method} {tag}: Dice mean {100 * t['dice_mean']:.2f} pooled {100 * t['dice_pooled']:.2f} "
          f"pore F1 {100 * t['pore_f1']:.2f} porosity err {t['porosity_abs_err_pp']:.2f} pp | {extra}", flush=True)


def run_otsu(split, folds, by_name):
    for fold, parts in folds.items():
        rows, preds, seconds = [], {}, []
        for name in parts["test"]:
            image, gt = load_image(by_name[name]["image"]), load_mask(by_name[name]["mask"])
            start = time.perf_counter()
            preds[name] = image < threshold_otsu(image)
            seconds.append(time.perf_counter() - start)
            rows.append({"name": name, **evaluate_pair(preds[name], gt)})
        save("otsu", split, fold, rows, preds, {"cpu_ms_per_image": 1000 * float(np.mean(seconds))})


def open_close(mask: np.ndarray, radius: int) -> np.ndarray:
    """Morphological opening (removes specks) then closing (fills thin gaps) with a disk."""
    if radius == 0:
        return mask
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disk)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, disk).astype(bool)


def adaptive_predict(image: np.ndarray, sigma: float, offset: float, radius: int) -> np.ndarray:
    image = image.astype(np.float32)
    return open_close(image < ndimage.gaussian_filter(image, sigma) - offset, radius)


def adaptive_scores(sample: dict, combos: list[tuple]) -> dict:
    """Dice of every combo on one image, computing each blur once."""
    image, gt = load_image(sample["image"]).astype(np.float32), load_mask(sample["mask"])
    blurred = {sigma: ndimage.gaussian_filter(image, sigma) for sigma in ADAPTIVE_GRID["sigma"]}
    return {(sg, off, r): dice(open_close(image < blurred[sg] - off, r), gt) for sg, off, r in combos}


def watershed_predict(image: np.ndarray, sigma: float, pore_pct: float, solid_pct: float) -> np.ndarray:
    smooth = ndimage.gaussian_filter(image.astype(np.float32), sigma)
    low, high = np.percentile(smooth, [pore_pct, solid_pct])
    markers = np.zeros(smooth.shape, np.int32)
    markers[smooth >= high] = 1
    markers[smooth <= low] = 2
    return watershed(sobel(smooth), markers) == 2


def watershed_scores(sample: dict, combos: list[tuple]) -> dict:
    image, gt = load_image(sample["image"]), load_mask(sample["mask"])
    return {c: dice(watershed_predict(image, *c), gt) for c in combos}


def run_tuned(method, scorer, predict, grid, split, folds, by_name):
    """Grid search on each fold's train+val images, using per-image scores shared by all folds."""
    combos = list(itertools.product(*grid.values()))
    names = list(by_name)
    start = time.perf_counter()
    scores = dict(zip(names, Parallel(n_jobs=8)(delayed(scorer)(by_name[n], combos) for n in names)))
    tune_seconds = time.perf_counter() - start
    for fold, parts in folds.items():
        tuning = parts["train"] + parts["val"]
        best = max(combos, key=lambda c: np.mean([scores[n][c] for n in tuning]))
        rows, preds, seconds = [], {}, []
        for name in parts["test"]:
            image, gt = load_image(by_name[name]["image"]), load_mask(by_name[name]["mask"])
            start = time.perf_counter()
            preds[name] = predict(image, *best)
            seconds.append(time.perf_counter() - start)
            rows.append({"name": name, **evaluate_pair(preds[name], gt)})
        save(method, split, fold, rows, preds,
             {**dict(zip(grid, best)), "cpu_ms_per_image": 1000 * float(np.mean(seconds)),
              "tune_seconds": tune_seconds, "tune_combos": len(combos)})


def sample_all(by_name: dict) -> dict:
    names = sorted(by_name)
    return dict(zip(names, Parallel(n_jobs=4)(delayed(sample_pixels)(by_name[n]) for n in names)))


def fit_forest(sampled: dict, train_names: list[str], n_jobs: int = 8) -> RandomForestClassifier:
    """The fold's forest; fixed seeds, so refitting gives the same forest (src/predict_probs.py)."""
    x = np.concatenate([sampled[n][0] for n in train_names])
    y = np.concatenate([sampled[n][1] for n in train_names])
    forest = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=n_jobs, random_state=0)
    return forest.fit(x, y)


def run_rf(split, folds, by_name, n_jobs=8):
    sampled = sample_all(by_name)
    for fold, parts in folds.items():
        start = time.perf_counter()
        forest = fit_forest(sampled, parts["train"], n_jobs)
        fit_seconds = time.perf_counter() - start
        y = np.concatenate([sampled[n][1] for n in parts["train"]])

        # Threshold choice on val images, on a stride-4 pixel grid to keep it cheap.
        val = [(rf_probability(forest, load_image(by_name[n]["image"]), stride=4), load_mask(by_name[n]["mask"])[::4, ::4])
               for n in parts["val"]]
        threshold = float(max(RF_THRESHOLDS, key=lambda t: np.mean([dice(p > t, g) for p, g in val])))

        rows, preds, seconds = [], {}, []
        for name in parts["test"]:
            image, gt = load_image(by_name[name]["image"]), load_mask(by_name[name]["mask"])
            start = time.perf_counter()
            preds[name] = rf_probability(forest, image) > threshold
            seconds.append(time.perf_counter() - start)
            rows.append({"name": name, **evaluate_pair(preds[name], gt)})
        save("rf", split, fold, rows, preds,
             {"threshold": threshold, "fit_seconds": fit_seconds, "train_pixels": len(y),
              "cpu_s_per_image": float(np.mean(seconds)), "rf_jobs": n_jobs,
              "model_mb": len(pickle.dumps(forest)) / 2**20})


RUNNERS = {
    "otsu": run_otsu,
    "adaptive": functools.partial(run_tuned, "adaptive", adaptive_scores, adaptive_predict, ADAPTIVE_GRID),
    "watershed": functools.partial(run_tuned, "watershed", watershed_scores, watershed_predict, WATERSHED_GRID),
    "rf": run_rf,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=list(RUNNERS), choices=list(RUNNERS))
    parser.add_argument("--split", default="cv5")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    code_version()  # fingerprint the code now, before any later edits on disk
    by_name = {s["name"]: s for s in list_samples()}
    folds = {k: load_fold(args.split, k) for k in args.folds}
    for method in args.methods:
        (RESULTS_DIR / method).mkdir(parents=True, exist_ok=True)
        RUNNERS[method](args.split, folds, by_name)


if __name__ == "__main__":
    main()

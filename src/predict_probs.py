"""Masks and probability maps of the validation and test images of every cv5 fold (Phase 4).

Training saved only binary test masks. Phase 4 needs the validation images too, so that every
post-processing choice is made without test images, and the probability behind each mask, for the
confidence filter. Networks use the seed-0 checkpoint of each fold, the only seed with checkpoints
for most models, so each image is predicted once as a test image. The random forest is refitted per
fold as in src/classical.py; its seeds are fixed, so it is the same forest with the same threshold.
A name ending in ".int8" runs the deployed INT8 ONNX Runtime pipeline of src/deploy_int8.py on CPU.

Written under results/phase4/pred/<model>/cv5-f<k>/<val|test>/ (git-ignored):
  <name>.png     the model's mask, exactly as the model decides it (p > 0.5; forest: p > its threshold)
  <name>_p.png   uint8 min(floor(256 p), 255)
The test masks are then compared with the ones saved during training, and the comparison is printed.

Usage:  python -m src.keep_awake .venv/Scripts/python.exe -m src.predict_probs [--models ...]
"""

import argparse
import json

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.classical import RESULTS_DIR as CLASSICAL_DIR
from src.classical import fit_forest, rf_probability, sample_all
from src.data import PROJECT_ROOT, FullImageDataset, list_samples, load_image, samples_by_name
from src.models import build_model
from src.splits import load_fold
from src.train import CHECKPOINT_DIR, RESULTS_DIR

OUT = PROJECT_ROOT / "results" / "phase4" / "pred"
SPLIT, SEED, FOLDS = "cv5", 0, range(5)
INT8 = ".int8"  # suffix: the model's INT8 ONNX Runtime file from src/deploy_int8.py, run as deployed
MODELS = ["FPN-R50", "TinyNetD-FPN", "TinyNetD-FPN@0.5", "TinyNetD-FPN@0.25", "TinyNetD-FPN+film+band40",
          "TinyNetD-FPN+film+band40" + INT8, "TinyNetD-FPN" + INT8, "rf"]


def folder(model: str, fold: int, role: str):
    return OUT / model / f"{SPLIT}-f{fold}" / role


def save(path_dir, name: str, prob: np.ndarray, mask: np.ndarray):
    path_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(path_dir / f"{name}.png")
    Image.fromarray(np.minimum(np.floor(256 * prob), 255).astype(np.uint8)).save(path_dir / f"{name}_p.png")


@torch.inference_mode()
def predict_network(model_name: str):
    for fold in FOLDS:
        model = build_model(model_name, pretrained=False).cuda().eval()
        state = CHECKPOINT_DIR / model_name / f"{SPLIT}-f{fold}_seed{SEED}.pt"
        model.load_state_dict(torch.load(state, map_location="cuda", weights_only=True))
        parts = load_fold(SPLIT, fold)
        for role in ("val", "test"):
            for image, _, name, scale in DataLoader(FullImageDataset(samples_by_name(parts[role])), batch_size=1):
                prob = model(image.cuda(), scale.cuda()).sigmoid()[0, 0].cpu().numpy()
                save(folder(model_name, fold, role), name[0], prob, prob > 0.5)
        print(f"{model_name} fold {fold} done", flush=True)


@torch.inference_mode()
def predict_int8(model_name: str):
    """The deployed pipeline (src/deploy_int8.py): PyTorch resampling around the INT8 ONNX network."""
    from src.deploy_int8 import ONNX_DIR, Core, load, ort_runner, pipeline, policy, session
    base = model_name.removesuffix(INT8)
    for fold in FOLDS:
        model = load(base, fold, SEED)
        core, decide = Core(model).eval(), policy(model)
        run = ort_runner(session(ONNX_DIR / f"{base}_{SPLIT}-f{fold}_seed{SEED}.int8.onnx", None))
        parts = load_fold(SPLIT, fold)
        for role in ("val", "test"):
            for image, _, name, scale in DataLoader(FullImageDataset(samples_by_name(parts[role])), batch_size=1):
                nm = float(scale[0, 0])
                prob = pipeline(run, image, nm, *decide(nm), core.uses_scale).float().sigmoid()[0, 0].numpy()
                save(folder(model_name, fold, role), name[0], prob, prob > 0.5)
        print(f"{model_name} fold {fold} done", flush=True)


def predict_forest():
    by_name = {s["name"]: s for s in list_samples()}
    sampled = sample_all(by_name)
    for fold in FOLDS:
        parts = load_fold(SPLIT, fold)
        forest = fit_forest(sampled, parts["train"])
        threshold = json.loads((CLASSICAL_DIR / "rf" / f"{SPLIT}-f{fold}.json").read_text())["threshold"]
        for role in ("val", "test"):
            for name in parts[role]:
                prob = rf_probability(forest, load_image(by_name[name]["image"]))
                save(folder("rf", fold, role), name, prob, prob > threshold)
        print(f"rf fold {fold} done (threshold {threshold})", flush=True)


def compare_with_training(model: str):
    """Pixels where a regenerated test mask differs from the one saved during training (for an INT8
    model: from the fp32 model's regenerated mask)."""
    differ, total, images = 0, 0, 0
    for fold in FOLDS:
        if model == "rf":
            old_dir = CLASSICAL_DIR / "rf" / "pred" / f"{SPLIT}-f{fold}"
        elif model.endswith(INT8):
            old_dir = folder(model.removesuffix(INT8), fold, "test")
        else:
            old_dir = RESULTS_DIR / model / "pred" / f"{SPLIT}-f{fold}_seed{SEED}"
        for path in sorted(folder(model, fold, "test").glob("*.png")):
            if path.stem.endswith("_p"):
                continue
            new, old = np.asarray(Image.open(path)) > 0, np.asarray(Image.open(old_dir / path.name)) > 0
            differ, total, images = differ + int((new != old).sum()), total + new.size, images + 1
    print(f"{model}: {images} test masks, {differ} of {total} pixels differ from training ({differ / total:.2e})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS)
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    for model in args.models:
        if model == "rf":
            predict_forest()
        elif model.endswith(INT8):
            predict_int8(model)
        else:
            predict_network(model)
        compare_with_training(model)


if __name__ == "__main__":
    main()

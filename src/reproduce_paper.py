"""Train and evaluate a model under the baseline paper's own protocol, as implemented in its released code.

Protocol (github.com/sem-segmentation/sem-segmentation, configs/config.yaml + src/*.py):
  data    PIL RGB; Resize((256, 256)) bilinear on image AND mask (so masks become soft), databar
          included; ToTensor; no augmentation, no normalisation
  model   smp model with ImageNet ResNet-50 encoder, or the MONAI U-Net behind the name "UNet"
  train   MONAI GeneralizedDiceLoss(sigmoid=True); Adam lr 1e-3; batch 8; ReduceLROnPlateau
          (factor 0.5, patience 5, threshold 1e-3) and early stopping (patience 20) on val loss;
          max 100 epochs
  test    MONAI per-image Dice/IoU of sigmoid().round() against the soft masks, averaged over
          images, on the FINAL weights (main.py calls trainer.test(model, ...) without ckpt_path)

The split is a parameter: `paper_seed42` is the paper's own split (25 test images, 14 of them
overlapping training images); `cv5` runs the same recipe on our leak-free folds.

Beyond the paper we also report: the best-validation checkpoint; test Dice on leaked vs clean
test images; and all src/metrics.py metrics at native resolution (256x256 probabilities upsampled
to 1280x960, thresholded at 0.5, databar cropped), so this recipe can be compared with ours.

Usage:  python -m src.reproduce_paper --models FPN-R50 --split paper_seed42 --seeds 42 0 1
        python -m src.reproduce_paper --models FPN-R50 --split cv5 --folds 0 1 2 3 4 --seeds 0
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # MONAI imports TensorFlow if installed

import argparse
import copy
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
from monai.losses import GeneralizedDiceLoss
from monai.metrics import compute_dice, compute_iou
from PIL import Image

from src.data import DATABAR_ROWS, PROJECT_ROOT, load_mask, samples_by_name
from src.metrics import aggregate, evaluate_pair
from src.models import build_model
from src.provenance import code_version
from src.resources import count_params, gpu_energy
from src.splits import leaked_test_images, load_fold

RESULTS_DIR = PROJECT_ROOT / "results" / "paper_protocol"
IMAGE_SIZE, BATCH_SIZE, LR, MAX_EPOCHS = 256, 8, 1e-3, 100
SCHEDULER_PATIENCE, EARLY_STOP_PATIENCE = 5, 20


def load_split_tensors(names: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    size = (IMAGE_SIZE, IMAGE_SIZE)
    samples = samples_by_name(names)
    images = [np.asarray(Image.open(s["image"]).convert("RGB").resize(size, Image.BILINEAR)) for s in samples]
    masks = [np.asarray(Image.open(s["mask"]).convert("L").resize(size, Image.BILINEAR)) for s in samples]
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
    y = torch.from_numpy(np.stack(masks))[:, None].float() / 255
    return x, y


def batches(x, y, shuffle: bool, generator=None):
    order = torch.randperm(len(x), generator=generator) if shuffle else torch.arange(len(x))
    for i in range(0, len(x), BATCH_SIZE):
        idx = order[i:i + BATCH_SIZE]
        yield x[idx].cuda(), y[idx].cuda()


@torch.no_grad()
def evaluate(model, x, y, loss_fn) -> tuple[float, np.ndarray, np.ndarray, torch.Tensor]:
    """Batch-size-weighted mean loss (as Lightning logs it), per-image Dice/IoU, and logits."""
    model.eval()
    total, dice, iou, logits_all = 0.0, [], [], []
    for xb, yb in batches(x, y, shuffle=False):
        logits = model(xb)
        total += loss_fn(logits, yb).item() * len(xb)
        pred = logits.sigmoid().round()
        dice.append(compute_dice(pred, yb, include_background=True).cpu())
        iou.append(compute_iou(pred, yb, include_background=True).cpu())
        logits_all.append(logits.cpu())
    return total / len(x), torch.cat(dice).numpy().ravel(), torch.cat(iou).numpy().ravel(), torch.cat(logits_all)


def native_resolution_rows(logits: torch.Tensor, names: list[str]) -> list[dict]:
    """Upsample 256x256 logits to the original 1280x960 frame, crop the databar, score at full resolution."""
    rows = []
    for logit, sample in zip(logits, samples_by_name(names)):
        full = F.interpolate(logit[None], size=(960, 1280), mode="bilinear", align_corners=False)
        pred = (full[0, 0].sigmoid() > 0.5).numpy()[:-DATABAR_ROWS]
        rows.append({"name": sample["name"], **evaluate_pair(pred, load_mask(sample["mask"]))})
    return rows


def run(model_name: str, split: str, fold: int, seed: int) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    parts = load_fold(split, fold)
    (xtr, ytr), (xva, yva), (xte, yte) = (load_split_tensors(parts[p]) for p in ("train", "val", "test"))

    model = build_model(model_name, in_channels=3, normalize=False).cuda()
    loss_fn = GeneralizedDiceLoss(sigmoid=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=SCHEDULER_PATIENCE, threshold=1e-3)
    generator = torch.Generator().manual_seed(seed)

    history, best_loss, best_state, best_epoch, bad_epochs = [], float("inf"), None, -1, 0
    with gpu_energy() as energy:
        for epoch in range(MAX_EPOCHS):
            model.train()
            train_losses = []
            for xb, yb in batches(xtr, ytr, shuffle=True, generator=generator):
                loss = loss_fn(model(xb), yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())
            val_loss, val_dice, _, _ = evaluate(model, xva, yva, loss_fn)
            history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss,
                            "val_dice": float(val_dice.mean()), "lr": optimizer.param_groups[0]["lr"]})
            scheduler.step(val_loss)
            if val_loss < best_loss:
                best_loss, best_epoch, bad_epochs = val_loss, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad_epochs += 1
                if bad_epochs >= EARLY_STOP_PATIENCE:
                    break

    leaked = leaked_test_images(parts)
    is_leaked = np.array([n in leaked for n in parts["test"]])
    result = {"model": model_name, "split": split, "fold": fold, "seed": seed, "code": code_version(),
              "params": count_params(model), "stopped_epoch": epoch, "best_epoch": best_epoch,
              "train_seconds": energy["seconds"], "train_wh": energy["wh"],
              "leaked_test_images": sorted(leaked), "history": history}
    for label, state in (("final", None), ("best_val", best_state)):
        if state is not None:
            model.load_state_dict(state)
        _, dice, iou, logits = evaluate(model, xte, yte, loss_fn)
        rows = native_resolution_rows(logits, parts["test"])
        result[label] = {
            "paper_metric": {"test_dice": float(dice.mean()), "test_iou": float(iou.mean()),
                             "test_dice_leaked": float(dice[is_leaked].mean()) if is_leaked.any() else None,
                             "test_dice_clean": float(dice[~is_leaked].mean()) if (~is_leaked).any() else None,
                             "per_image_dice": dict(zip(parts["test"], map(float, dice)))},
            "native_resolution": aggregate(rows),
            "native_resolution_per_image": rows,
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["FPN-R50"])
    parser.add_argument("--split", default="paper_seed42")
    parser.add_argument("--folds", type=int, nargs="+", default=[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--overwrite", action="store_true", help="re-run even if the result file exists")
    args = parser.parse_args()
    code_version()  # fingerprint the code now, before any later edits on disk

    for seed in args.seeds:
        for model_name in args.models:
            for fold in args.folds:
                tag = args.split if args.split == "paper_seed42" else f"{args.split}-f{fold}"
                out = RESULTS_DIR / model_name / f"{tag}_seed{seed}.json"
                if out.exists() and not args.overwrite:
                    print(f"skip {out.relative_to(PROJECT_ROOT)} (exists)")
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                r = run(model_name, args.split, fold, seed)
                out.write_text(json.dumps(r, indent=1))
                f, n = r["final"]["paper_metric"], r["final"]["native_resolution"]
                leak = (f" | leaked {100 * f['test_dice_leaked']:.2f} clean {100 * f['test_dice_clean']:.2f}"
                        if f["test_dice_leaked"] is not None else "")
                print(f"{model_name} {tag} seed {seed}: epochs {r['stopped_epoch'] + 1}, {r['train_seconds']:.0f} s, "
                      f"{r['train_wh'] or float('nan'):.2f} Wh | paper metric Dice {100 * f['test_dice']:.2f}{leak} | "
                      f"native-res Dice mean {100 * n['dice_mean']:.2f} pooled {100 * n['dice_pooled']:.2f}", flush=True)


if __name__ == "__main__":
    main()

"""Re-run a model under the baseline paper's own protocol, as implemented in its released code.

Protocol (github.com/sem-segmentation/sem-segmentation, configs/config.yaml + src/*.py):
  data    seed-42 split including the duplicate img_79; PIL RGB; Resize((256, 256)) bilinear on
          image AND mask (so masks become soft); ToTensor; no augmentation, no normalisation
  model   smp model with ImageNet ResNet-50 encoder (or the MONAI U-Net behind the name "UNet")
  train   MONAI GeneralizedDiceLoss(sigmoid=True); Adam lr 1e-3; batch 8; ReduceLROnPlateau
          (factor 0.5, patience 5, threshold 1e-3) and early stopping (patience 20) on val loss;
          max 100 epochs
  test    MONAI per-image Dice/IoU of sigmoid().round() against the soft masks, averaged over
          images, on the FINAL weights (main.py calls trainer.test(model, ...) without ckpt_path)

Beyond the paper we also report the best-validation checkpoint, and split the test set into
images that overlap a training image and those that don't.

Usage:  python -m src.reproduce_paper --model FPN --seeds 42 0 1
"""

import argparse
import copy
import json
import random

import numpy as np
import segmentation_models_pytorch as smp
import torch
from monai.losses import GeneralizedDiceLoss
from monai.metrics import compute_dice, compute_iou
from monai.networks.nets import UNet
from PIL import Image

from src.data import PROJECT_ROOT, list_samples
from src.resources import gpu_energy
from src.splits import SPLIT_DIR, leaked_test_images

RESULTS_DIR = PROJECT_ROOT / "results" / "reproduce_paper"
IMAGE_SIZE, BATCH_SIZE, LR, MAX_EPOCHS = 256, 8, 1e-3, 100
SCHEDULER_PATIENCE, EARLY_STOP_PATIENCE = 5, 20


def build_model(name: str) -> torch.nn.Module:
    if name == "UNet":  # what the paper's factory actually builds for "UNet"
        return UNet(spatial_dims=2, in_channels=3, out_channels=1, channels=(16, 32, 64, 128, 256),
                    strides=(2, 2, 2, 2), num_res_units=2)
    smp_names = {"FPN": smp.FPN, "DeepLabV3": smp.DeepLabV3, "DeepLabV3Plus": smp.DeepLabV3Plus,
                 "SmpResUNet": smp.Unet}
    return smp_names[name](encoder_name="resnet50", encoder_weights="imagenet", classes=1)


def load_split_tensors(names: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    paths = {s["name"]: s for s in list_samples(drop_duplicates=False)}
    size = (IMAGE_SIZE, IMAGE_SIZE)
    images = [np.asarray(Image.open(paths[n]["image"]).convert("RGB").resize(size, Image.BILINEAR)) for n in names]
    masks = [np.asarray(Image.open(paths[n]["mask"]).convert("L").resize(size, Image.BILINEAR)) for n in names]
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
    y = torch.from_numpy(np.stack(masks))[:, None].float() / 255
    return x, y


def batches(x, y, shuffle: bool, generator=None):
    order = torch.randperm(len(x), generator=generator) if shuffle else torch.arange(len(x))
    for i in range(0, len(x), BATCH_SIZE):
        idx = order[i:i + BATCH_SIZE]
        yield x[idx].cuda(), y[idx].cuda()


@torch.no_grad()
def evaluate(model, x, y, loss_fn) -> tuple[float, np.ndarray, np.ndarray]:
    """Batch-size-weighted mean loss (as Lightning logs it) and per-image Dice/IoU."""
    model.eval()
    total, dice, iou = 0.0, [], []
    for xb, yb in batches(x, y, shuffle=False):
        logits = model(xb)
        total += loss_fn(logits, yb).item() * len(xb)
        pred = logits.sigmoid().round()
        dice.append(compute_dice(pred, yb, include_background=True).cpu())
        iou.append(compute_iou(pred, yb, include_background=True).cpu())
    return total / len(x), torch.cat(dice).numpy().ravel(), torch.cat(iou).numpy().ravel()


def run(model_name: str, seed: int) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    split = json.loads((SPLIT_DIR / "paper_seed42.json").read_text())
    (xtr, ytr), (xva, yva), (xte, yte) = (load_split_tensors(split[p]) for p in ("train", "val", "test"))

    model = build_model(model_name).cuda()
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
            val_loss, val_dice, _ = evaluate(model, xva, yva, loss_fn)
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

    leaked = leaked_test_images(split)
    is_leaked = np.array([n in leaked for n in split["test"]])
    result = {"model": model_name, "seed": seed, "stopped_epoch": epoch, "best_epoch": best_epoch,
              "train_seconds": energy["seconds"], "train_wh": energy["wh"],
              "leaked_test_images": sorted(leaked), "history": history}
    for label, state in (("final", None), ("best_val", best_state)):
        if state is not None:
            model.load_state_dict(state)
        _, dice, iou = evaluate(model, xte, yte, loss_fn)
        result[label] = {"test_dice": float(dice.mean()), "test_iou": float(iou.mean()),
                         "test_dice_leaked": float(dice[is_leaked].mean()),
                         "test_dice_clean": float(dice[~is_leaked].mean()),
                         "per_image_dice": dict(zip(split["test"], map(float, dice)))}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="FPN")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        r = run(args.model, seed)
        (RESULTS_DIR / f"{args.model}_seed{seed}.json").write_text(json.dumps(r, indent=1))
        f, b = r["final"], r["best_val"]
        print(f"{args.model} seed {seed}: stopped at epoch {r['stopped_epoch']} (best val epoch {r['best_epoch']}), "
              f"{r['train_seconds']:.0f} s, {r['train_wh'] or float('nan'):.2f} Wh\n"
              f"  final weights   : test Dice {100 * f['test_dice']:.2f}  IoU {100 * f['test_iou']:.2f}  "
              f"| leaked {len(r['leaked_test_images'])} imgs {100 * f['test_dice_leaked']:.2f}  "
              f"clean {100 * f['test_dice_clean']:.2f}\n"
              f"  best-val weights: test Dice {100 * b['test_dice']:.2f}  IoU {100 * b['test_iou']:.2f}  "
              f"| leaked {100 * b['test_dice_leaked']:.2f}  clean {100 * b['test_dice_clean']:.2f}", flush=True)


if __name__ == "__main__":
    main()

"""Train and evaluate models on split folds under our protocol.

Protocol (identical for every model):
  data    512x512 random tiles from databar-cropped images, 4 per image per epoch; random scale
          (x0.5-2), rot90/flip (CPU) and gamma/contrast/brightness/noise (GPU)
  train   BCE + soft Dice loss; AdamW (lr 5e-4, weight decay 1e-4); linear warm-up for 5 epochs,
          then cosine decay to 0; 100 epochs; batch 8; bf16 autocast
  select  every 5 epochs, mean per-image Dice on the validation images (whole images, native
          resolution, threshold 0.5); the best checkpoint is kept
  test    the selected checkpoint, once, on the test fold, with all metrics from src/metrics.py

Phase 3 modifiers (src/models.py) keep this protocol. "+band<T>" models get batches whose tiles share
a shrink factor (`BandBatchSampler`). "+kd" adds BCE(student logits, teacher probabilities) to the
loss, with the teacher's seed-0 checkpoint for the same fold and split (`DISTILL`), run on the same
augmented batch.

Phase 5 (src/learning_curve.py) trains on a subset of a fold's training images (`train_names`) for
the same number of steps as the full set (config "epoch_tiles").

Usage:  python -m src.train --models FPN-R50 MONAI-UNet --split cv5 --folds 0 1 2 3 4 --seeds 0
"""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from src.data import PROJECT_ROOT, BandBatchSampler, FullImageDataset, TileDataset, augment_intensity, samples_by_name
from src.metrics import aggregate, dice_iou, evaluate_pair
from src.models import band_factor, band_target, build_model, parse_mods
from src.provenance import code_version
from src.resources import count_params, gpu_energy, on_ac_power, wait_for_ac_power
from src.splits import load_fold

RESULTS_DIR = PROJECT_ROOT / "results" / "ours"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CONFIG = {"tile": 512, "tiles_per_image": 4, "scale_jitter": (0.5, 2.0), "batch_size": 8, "epochs": 100,
          "lr": 5e-4, "weight_decay": 1e-4, "warmup_epochs": 5, "val_every": 5, "threshold": 0.5}
DISTILL = {"teacher": "MobileNetV3L-FPN256", "teacher_seed": 0, "weight": 1.0}


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    p = logits.sigmoid()
    soft_dice = (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + 1 - soft_dice


@torch.no_grad()
def predict(model, samples: list[dict], threshold: float):
    """Yield (name, predicted bool mask, true bool mask) for whole images."""
    model.eval()
    for image, mask, name, scale in DataLoader(FullImageDataset(samples), batch_size=1):
        prob = model(image.cuda(), scale.cuda()).sigmoid()
        yield name[0], (prob[0, 0] > threshold).cpu().numpy(), mask[0, 0].numpy()


def mean_dice(model, samples, threshold) -> float:
    return float(np.mean([dice_iou(int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum()))[0]
                          for _, p, g in predict(model, samples, threshold)]))


def run(model_name: str, split: str, fold: int, seed: int, config: dict, save_checkpoint: bool,
        results_dir=RESULTS_DIR, train_names: list[str] | None = None, tag: str | None = None,
        keep: dict | None = None) -> dict:
    """One training run. `train_names` replaces the fold's training images; `tag` names the run's
    prediction folder and checkpoint (default "<split>-f<fold>_seed<seed>"); a `keep` dict receives
    the model (holding the selected weights) and the "best" and "final" state dicts."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    parts = load_fold(split, fold)
    train_set = TileDataset(samples_by_name(parts["train"] if train_names is None else train_names), config["tile"],
                            config["tiles_per_image"], scale_jitter=config["scale_jitter"],
                            epoch_tiles=config.get("epoch_tiles"))
    target = band_target(model_name)
    if target is None:
        loader = DataLoader(train_set, batch_size=config["batch_size"], shuffle=True, drop_last=True)
    else:
        factors = band_factor(torch.tensor(train_set.nm), target).tolist()
        bands = [factors[train_set.image_of(i)] for i in range(len(train_set))]
        loader = DataLoader(train_set, batch_sampler=BandBatchSampler(bands, config["batch_size"]))
    val_samples, test_samples = samples_by_name(parts["val"]), samples_by_name(parts["test"])

    model = build_model(model_name).cuda()
    teacher = None
    if "kd" in parse_mods(model_name)[1]:
        config = {**config, "distill": DISTILL}
        teacher = build_model(DISTILL["teacher"]).cuda().eval()
        state = CHECKPOINT_DIR / DISTILL["teacher"] / f"{split}-f{fold}_seed{DISTILL['teacher_seed']}.pt"
        teacher.load_state_dict(torch.load(state, map_location="cuda", weights_only=True))
        teacher.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    total, warmup = config["epochs"] * len(loader), config["warmup_epochs"] * len(loader)
    schedule = lambda i: (i + 1) / warmup if i < warmup else 0.5 * (1 + math.cos(math.pi * (i - warmup) / (total - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)

    torch.cuda.reset_peak_memory_stats()
    history, best_dice, best_epoch, best_state = [], -1.0, -1, None
    ac_at_start = on_ac_power()
    with gpu_energy() as energy:
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            losses = []
            for x, y, scale in loader:
                x, y = augment_intensity(x.cuda(non_blocking=True)), y.cuda(non_blocking=True)
                scale = scale.cuda(non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x, scale)
                    if teacher is not None:
                        with torch.no_grad():
                            soft = teacher(x).float().sigmoid()
                loss = loss_fn(logits, y)
                if teacher is not None:
                    loss = loss + DISTILL["weight"] * F.binary_cross_entropy_with_logits(logits.float(), soft)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                losses.append(loss.detach())
            entry = {"epoch": epoch, "train_loss": torch.stack(losses).mean().item()}
            if epoch % config["val_every"] == 0 or epoch == config["epochs"]:
                entry["val_dice"] = mean_dice(model, val_samples, config["threshold"])
                if entry["val_dice"] > best_dice:
                    best_dice, best_epoch, best_state = entry["val_dice"], epoch, copy.deepcopy(model.state_dict())
                print(f"    epoch {epoch:3d}  loss {entry['train_loss']:.4f}  val Dice {100 * entry['val_dice']:.2f}",
                      flush=True)
            history.append(entry)
    train_peak_mb = torch.cuda.max_memory_allocated() / 2**20
    ac_power = {"start": ac_at_start, "end": on_ac_power()}  # a run unplugged midway has distorted costs

    if keep is not None:
        keep.update(model=model, best=best_state, final=copy.deepcopy(model.state_dict()))
    model.load_state_dict(best_state)
    tag = tag or f"{split}-f{fold}_seed{seed}"
    pred_dir = results_dir / model_name / "pred" / tag
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, pred, gt in predict(model, test_samples, config["threshold"]):
        Image.fromarray(pred).save(pred_dir / f"{name}.png")
        rows.append({"name": name, **evaluate_pair(pred, gt)})
    if save_checkpoint:
        (CHECKPOINT_DIR / model_name).mkdir(parents=True, exist_ok=True)
        torch.save(best_state, CHECKPOINT_DIR / model_name / f"{tag}.pt")

    return {"model": model_name, "split": split, "fold": fold, "seed": seed, "config": config,
            "code": code_version(), "params": count_params(model), "best_epoch": best_epoch,
            "best_val_dice": best_dice, "train_seconds": energy["seconds"], "train_wh": energy["wh"],
            "train_peak_gpu_mb": train_peak_mb, "ac_power": ac_power, "test": aggregate(rows), "per_image": rows,
            "history": history}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--split", default="cv5")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, help="override for quick tests")
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="re-run even if the result file exists")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    code_version()  # fingerprint the code now, before any later edits on disk
    config = {**CONFIG, **({"epochs": args.epochs} if args.epochs else {})}
    torch.backends.cudnn.benchmark = True

    for seed in args.seeds:
        for model_name in args.models:
            for fold in args.folds:
                out = args.results_dir / model_name / f"{args.split}-f{fold}_seed{seed}.json"
                if out.exists() and not args.overwrite:
                    print(f"skip {out} (exists)")
                    continue
                wait_for_ac_power()
                print(f"{model_name} {args.split} fold {fold} seed {seed}", flush=True)
                r = run(model_name, args.split, fold, seed, config, args.save_checkpoint, args.results_dir)
                out.write_text(json.dumps(r, indent=1))
                t = r["test"]
                print(f"  -> best epoch {r['best_epoch']}  test Dice mean {100 * t['dice_mean']:.2f}  "
                      f"pooled {100 * t['dice_pooled']:.2f}  pore F1 {100 * t['pore_f1']:.2f}  "
                      f"porosity err {t['porosity_abs_err_pp']:.2f} pp  | {r['train_seconds'] / 60:.1f} min  "
                      f"{r['train_wh'] or float('nan'):.1f} Wh  peak {r['train_peak_gpu_mb']:.0f} MB", flush=True)


if __name__ == "__main__":
    main()

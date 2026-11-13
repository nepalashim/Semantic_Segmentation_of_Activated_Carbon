"""Phase 5: learning curves, test quality against the number of labelled training images (RQ5).

Design (RESEARCH_PLAN.md, Phase 5, fixed 2026-11-13 before any run):
  subsets   in each cv5 fold, draw d orders the fold's training images by whole zoom series
            (splits/groups.json) in random order, the images of a series in random order, and takes
            the first n (n = 5, 10, 20, 40). A draw's subsets are therefore nested, and every model gets
            the same subsets. Draw d trains with seed d. "all" is the fold's whole training set in its
            usual order: Phase 2's run with seed d again, this time with both read-outs kept.
  training  Phase 1's protocol (src/train.py) with the same number of steps as the full set
            (epoch_tiles = 4 x the fold's training images), so a small set is not trained for less.
  read-outs labels-only   the final weights (epoch 100), so no labels are used beyond the n images
            +validation   the weights with the best validation Dice, as in Phases 1-4 (25 more images)
            The speck filters and scores are in src/summarize_phase5.py.

Writes results/phase5/<model>/cv5-f<k>_n<n|all>_d<d>.json (src/train.py's record plus the subset), and
probability maps (src/predict_probs.py's format) under results/phase5/<model>/pred/<tag>/ (git-ignored):
best/val, best/test and final/test.

Usage:  python -m src.keep_awake .venv/Scripts/python.exe -m src.learning_curve [--models ...] [--sizes ...]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import PROJECT_ROOT, FullImageDataset, samples_by_name
from src.predict_probs import save
from src.provenance import code_version
from src.resources import wait_for_ac_power
from src.splits import SPLIT_DIR, load_fold
from src.train import CONFIG, run

OUT = PROJECT_ROOT / "results" / "phase5"
SPLIT, FOLDS, DRAWS = "cv5", (0, 1, 2, 3, 4), (0, 1, 2)
ALL = 0  # size meaning the whole training set
# FPN-R50 skips 40 images: it is there to check whether the tiny model falls behind when labels are scarce
MODELS = {"TinyNetD-FPN": (5, 10, 20, 40, ALL), "FPN-R50": (5, 10, 20, ALL)}
READOUTS = {"best": ("val", "test"), "final": ("test",)}


def subset(train: list[str], groups: dict[str, int], n: int, fold: int, draw: int) -> list[str]:
    """The first n training images of draw `draw` in fold `fold`, ordered by whole zoom series."""
    if n == ALL:
        return list(train)
    if not 0 < n <= len(train):
        raise ValueError(f"cannot draw {n} of {len(train)} images")
    rng = np.random.default_rng([fold, draw])
    series = {}
    for name in sorted(train):
        series.setdefault(groups[name], []).append(name)
    order = []
    for key in rng.permutation(sorted(series)):
        order += list(rng.permutation(series[key]))
    return [str(name) for name in order[:n]]


def tag_of(fold: int, n: int, draw: int) -> str:
    return f"{SPLIT}-f{fold}_n{n or 'all'}_d{draw}"


@torch.inference_mode()
def export(keep: dict, fold: int, root: Path):
    """Probability maps of each read-out's weights (READOUTS) on whole images."""
    model, parts = keep["model"].eval(), load_fold(SPLIT, fold)
    for state, roles in READOUTS.items():
        model.load_state_dict(keep[state])
        for role in roles:
            for image, _, name, scale in DataLoader(FullImageDataset(samples_by_name(parts[role])), batch_size=1):
                prob = model(image.cuda(), scale.cuda()).sigmoid()[0, 0].cpu().numpy()
                save(root / state / role, name[0], prob, prob > 0.5)


def train_one(model_name: str, fold: int, n: int, draw: int, groups: dict, epochs: int | None, out: Path):
    tag = tag_of(fold, n, draw)
    path = out / model_name / f"{tag}.json"
    if path.exists():
        print(f"skip {path} (exists)", flush=True)
        return
    train = load_fold(SPLIT, fold)["train"]
    names = subset(train, groups, n, fold, draw)
    config = {**CONFIG, **({"epochs": epochs} if epochs else {})}
    if n != ALL:
        config["epoch_tiles"] = CONFIG["tiles_per_image"] * len(train)
    wait_for_ac_power()
    print(f"{model_name} {tag} ({len(names)} images)", flush=True)
    keep = {}
    r = run(model_name, SPLIT, fold, draw, config, False, out, train_names=names, tag=tag, keep=keep)
    export(keep, fold, out / model_name / "pred" / tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**r, "size": n or "all", "draw": draw, "train_names": names}, indent=1))
    t = r["test"]
    print(f"  -> best epoch {r['best_epoch']}  test Dice mean {100 * t['dice_mean']:.2f}  "
          f"| {r['train_seconds'] / 60:.1f} min  {r['train_wh'] or float('nan'):.1f} Wh", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--sizes", type=int, nargs="+", help=f"default: each model's sizes; {ALL} = all")
    parser.add_argument("--folds", type=int, nargs="+", default=list(FOLDS))
    parser.add_argument("--draws", type=int, nargs="+", default=list(DRAWS))
    parser.add_argument("--epochs", type=int, help="override for quick tests")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    code_version()  # fingerprint the code now, before any later edits on disk
    torch.backends.cudnn.benchmark = True
    groups = json.loads((SPLIT_DIR / "groups.json").read_text())
    # draw-major, so an interrupted queue still has every size and fold of the finished draws
    for model_name in args.models:
        for draw in args.draws:
            for n in args.sizes or MODELS[model_name]:
                for fold in args.folds:
                    train_one(model_name, fold, n, draw, groups, args.epochs, args.out)


if __name__ == "__main__":
    main()

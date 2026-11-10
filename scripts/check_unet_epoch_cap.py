"""Audit item A8: which U-Net do the paper's numbers come from?

The paper reports its U-Net at epoch 110 (test Dice 60.20, IoU 49.51), but the released config caps
training at 100 epochs. This re-runs the MONAI U-Net on the paper's split with the cap at 150, using
the paper recipe otherwise. It prints its results and saves no result files.

Usage:  python -m scripts.check_unet_epoch_cap
"""
import numpy as np

import src.reproduce_paper as paper

paper.MAX_EPOCHS = 150
finals = []
for seed in (42, 0, 1):
    r = paper.run("MONAI-UNet", "paper_seed42", 0, seed)
    f = r["final"]["paper_metric"]
    finals.append(f["test_dice"])
    print(f"MONAI-UNet seed {seed}: stopped at epoch {r['stopped_epoch'] + 1}, best val-loss epoch {r['best_epoch'] + 1}, "
          f"final Dice {100 * f['test_dice']:.2f} IoU {100 * f['test_iou']:.2f}, {r['train_seconds']:.0f} s", flush=True)
print(f"MONAI-UNet, cap 150: Dice {100 * np.mean(finals):.1f} ± {100 * np.std(finals, ddof=1):.1f}")

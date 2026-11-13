# Phase 1 summary

Dice values in %. Paper metric = MONAI per-image mean Dice at 256×256 against resized soft masks, final weights. Native = our metrics at 1280×896 (src/metrics.py), per-image mean unless stated. ± = std across runs (seeds for the paper split, folds × seeds for cv5).

## RQ1: split and recipe, same metric (native Dice)

| Model | Paper split · paper recipe | Paper split · our recipe | cv5 · paper recipe | cv5 · our recipe |
|---|---|---|---|---|
| DeepLabV3Plus-R50 | 66.2 ± 0.9 | 69.5 ± 1.0 | 60.5 ± 8.9 | 65.4 ± 9.9 |
| FPN-R50 | 66.3 ± 2.4 | 68.0 ± 1.6 | 60.0 ± 6.9 | 66.7 ± 6.7 |
| MONAI-UNet | 58.1 ± 0.7 | 64.9 ± 1.3 | 56.7 ± 8.1 | 58.8 ± 7.2 |
| UNet-R50 | 66.8 ± 2.9 | 64.2 ± 3.7 | 60.4 ± 7.1 | 64.3 ± 6.1 |

## RQ1: leakage on the paper's split (14 leaked test images, native Dice)

| Model | Paper recipe: leaked | Paper recipe: clean | Our recipe: leaked | Our recipe: clean |
|---|---|---|---|---|
| DeepLabV3Plus-R50 | 74.6 ± 0.6 | 55.4 ± 1.4 | 73.3 ± 1.1 | 64.6 ± 3.1 |
| FPN-R50 | 72.3 ± 1.6 | 58.6 ± 5.1 | 72.6 ± 3.2 | 62.2 ± 2.1 |
| MONAI-UNet | 60.7 ± 1.0 | 54.8 ± 2.0 | 66.8 ± 1.4 | 62.3 ± 1.1 |
| UNet-R50 | 72.2 ± 2.5 | 60.0 ± 3.4 | 68.4 ± 3.9 | 58.7 ± 3.7 |

## RQ1: leakage on the same images, paper recipe, native Dice

Each test image of the paper's split is scored twice: with its zoom-series partners in training (paper split) and without them (cv5). This removes image difficulty from the comparison. The duplicate `img_79` has no cv5 score. Differences are paper split − cv5.

| Model | Leaked images | Paper split | cv5 | Mean difference | Median difference | p (Wilcoxon) | Clean images: mean difference |
|---|---|---|---|---|---|---|---|
| DeepLabV3Plus-R50 | 13 | 73.1 | 63.3 | +9.7 | +1.5 | 0.19 | -1.0 |
| FPN-R50 | 13 | 70.6 | 60.9 | +9.6 | +2.7 | 0.19 | -0.8 |
| MONAI-UNet | 13 | 57.8 | 57.6 | +0.2 | -0.6 | 0.95 | +1.2 |
| UNet-R50 | 13 | 70.5 | 62.5 | +8.0 | +5.5 | 0.27 | -0.2 |
| Mean of the heavy models | 13 | 71.4 | 62.3 | +9.1 | +2.2 | 0.13 | -0.6 |

## RQ1: the paper's own metric, paper recipe

| Model | Paper split | Leaked test images | Clean test images | Leak-free cv5 |
|---|---|---|---|---|
| DeepLabV3Plus-R50 | 64.2 ± 1.4 | 72.5 ± 1.1 | 53.7 ± 1.8 | 59.3 ± 8.2 |
| FPN-R50 | 64.6 ± 2.5 | 71.1 ± 1.9 | 56.4 ± 5.0 | 58.9 ± 6.6 |
| MONAI-UNet | 54.6 ± 0.3 | 57.6 ± 1.0 | 50.9 ± 1.8 | 53.8 ± 8.5 |
| UNet-R50 | 63.7 ± 2.8 | 69.6 ± 2.2 | 56.0 ± 3.5 | 58.3 ± 6.9 |

## Paired Wilcoxon tests on per-image native Dice, cv5

| Comparison | Mean difference (points) | 95% interval, by zoom series | Images | p (Holm) | Zoom-series units | p (Holm) |
|---|---|---|---|---|---|---|
| DeepLabV3Plus-R50: our recipe − paper recipe | +4.91 | +1.62 to +7.96 | 127 | 0.0021 | 55 | 0.012 |
| FPN-R50: our recipe − paper recipe | +6.74 | +4.33 to +9.10 | 127 | 1.3e-05 | 55 | 0.0028 |
| MONAI-UNet: our recipe − paper recipe | +2.14 | -0.44 to +4.68 | 127 | 0.087 | 55 | 0.14 |
| UNet-R50: our recipe − paper recipe | +3.89 | +0.13 to +7.68 | 127 | 0.068 | 55 | 0.13 |
| Our recipe: FPN-R50 − DeepLabV3Plus-R50 | +1.33 | -0.68 to +3.56 | 127 | 0.11 | 55 | 0.12 |
| Our recipe: FPN-R50 − MONAI-UNet | +7.91 | +4.19 to +11.60 | 127 | 2.1e-06 | 55 | 0.0063 |
| Our recipe: FPN-R50 − UNet-R50 | +2.44 | +0.37 to +4.66 | 127 | 0.047 | 55 | 0.045 |
| FPN-R50 (our recipe) − adaptive | +18.78 | +14.81 to +23.04 | 127 | 1.8e-14 | 55 | 2.1e-07 |
| FPN-R50 (our recipe) − otsu | +36.94 | +32.47 to +41.50 | 127 | 2.7e-20 | 55 | 6.5e-09 |
| FPN-R50 (our recipe) − rf | +25.50 | +21.61 to +29.14 | 127 | 6.8e-18 | 55 | 2.4e-08 |
| FPN-R50 (our recipe) − watershed | +19.13 | +13.86 to +24.68 | 127 | 2.4e-13 | 55 | 1.4e-06 |

Architecture gap, paper recipe, cv5, best − worst: 0.4 points among heavy models, 3.7 with MONAI-UNet.

Architecture gap, our recipe, cv5, best − worst: 2.4 points among heavy models, 7.9 with MONAI-UNet.

Best heavy model under our recipe: FPN-R50, Dice 66.7. The 97% success criterion means Dice ≥ 64.7.

## Leak-free 5-fold CV, native resolution

| Method | Dice (per-image mean) | Dice (pooled) | Boundary F1 | Pore F1 | Pore count error | Porosity error (pp) | PSD W1 (decades) | Params (M) | GFLOPs | CPU ms (1 thread / all) | GPU ms | GPU peak MB | Train min | Train Wh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adaptive (classical) | 48.0 ± 9.1 | 51.6 ± 9.9 | 17.2 ± 3.0 | 25.7 ± 6.9 | 12.6 ± 7.1 | 11.33 ± 3.57 | 0.27 ± 0.07 | 0 | – | 1904 ± 472 | – | – | 6.7 (grid search) | – |
| otsu (classical) | 29.9 ± 7.4 | 31.4 ± 6.9 | 3.2 ± 1.1 | 0.0 ± 0.0 | 16239.5 ± 4618.7 | 48.97 ± 6.27 | 0.64 ± 0.11 | 0 | – | 8 ± 1 | – | – | 0 | 0 |
| rf (classical) | 41.3 ± 4.7 | 45.0 ± 4.4 | 9.5 ± 3.3 | 0.5 ± 0.2 | 2838.0 ± 552.3 | 13.84 ± 2.53 | 0.41 ± 0.09 | – | – | 6596 ± 44 (8 threads) | – | – | 0.7 ± 0.0 | – |
| watershed (classical) | 47.6 ± 9.5 | 53.6 ± 10.6 | 22.6 ± 3.6 | 31.9 ± 10.2 | 18.6 ± 15.8 | 9.42 ± 2.16 | 0.26 ± 0.06 | 0 | – | 370 ± 13 | – | – | 25.4 (grid search) | – |
| DeepLabV3Plus-R50 · paper recipe | 60.5 ± 8.9 | 70.4 ± 7.6 | 15.0 ± 2.6 | 30.6 ± 4.2 | 8.2 ± 2.8 | 4.76 ± 1.87 | 0.14 ± 0.04 | 26.68 | 18.3 | 184 / 68 | 9.6 | 139 | 1.3 ± 0.2 | 1.72 ± 0.35 |
| DeepLabV3Plus-R50 · our recipe | 65.4 ± 9.9 | 72.9 ± 10.0 | 28.3 ± 6.7 | 30.2 ± 6.1 | 23.0 ± 11.2 | 4.87 ± 2.42 | 0.14 ± 0.05 | 26.67 | 316.3 | 3242 / 922 | 50.1 | 663 | 13.2 ± 0.4 | 14.20 ± 1.31 |
| FPN-R50 · paper recipe | 60.0 ± 6.9 | 68.9 ± 6.8 | 13.1 ± 2.5 | 31.0 ± 3.8 | 7.4 ± 3.7 | 4.93 ± 1.78 | 0.15 ± 0.04 | 26.12 | 15.6 | 173 / 58 | 14.5 | 138 | 1.1 ± 0.2 | 1.50 ± 0.30 |
| FPN-R50 · our recipe | 66.7 ± 6.7 | 74.9 ± 6.5 | 29.0 ± 4.3 | 39.5 ± 4.7 | 13.9 ± 2.3 | 4.83 ± 1.54 | 0.14 ± 0.04 | 26.11 | 268.9 | 2818 / 731 | 44.1 | 720 | 11.6 ± 0.6 | 12.00 ± 1.20 |
| MONAI-UNet · paper recipe | 56.7 ± 8.1 | 65.3 ± 6.5 | 12.8 ± 2.6 | 24.4 ± 6.0 | 11.9 ± 4.3 | 5.95 ± 1.04 | 0.18 ± 0.04 | 1.63 | 1.5 | 22 / 10 | 4.0 | 13 | 0.4 ± 0.0 | 0.44 ± 0.02 |
| MONAI-UNet · our recipe | 58.8 ± 7.2 | 69.0 ± 7.5 | 17.2 ± 2.7 | 1.2 ± 0.6 | 1583.4 ± 1037.8 | 6.56 ± 1.74 | 0.22 ± 0.05 | 1.62 | 26.4 | 364 / 109 | 11.5 | 123 | 2.9 ± 0.1 | 3.50 ± 0.15 |
| UNet-R50 · paper recipe | 60.4 ± 7.1 | 67.2 ± 7.8 | 24.3 ± 4.0 | 40.5 ± 4.5 | 6.6 ± 2.7 | 5.54 ± 2.27 | 0.15 ± 0.04 | 32.52 | 21.3 | 213 / 67 | 6.8 | 176 | 1.8 ± 0.4 | 2.43 ± 0.52 |
| UNet-R50 · our recipe | 64.3 ± 6.1 | 69.5 ± 6.0 | 31.9 ± 3.9 | 29.6 ± 8.2 | 32.2 ± 10.8 | 5.82 ± 1.39 | 0.15 ± 0.04 | 32.51 | 368.5 | 3426 / 1022 | 57.8 | 792 | 16.9 ± 0.2 | 15.72 ± 0.73 |

Paper-recipe training cost comes from seeds 1 and 2 only; the seed 0 runs fell in an unexplained system slowdown. Between comparable runs GPU energy varies by up to ±15% (the laptop alternates between about 55 W and 70 W) and training time by about ±4%.

## Pore-level metrics after removing small predicted components, cv5

Minimum area per fold chosen on the other folds' test images (src/pore_filter.py). Pooled over runs. Paper-recipe predictions were not saved, so that recipe has no filtered values; it has few specks because it upsamples from 256 px.

| Method | Pore F1: raw | filtered | Predicted pores per image: raw | filtered | Count error: raw | filtered | Dice: raw | filtered | Minimum area per fold (px) |
|---|---|---|---|---|---|---|---|---|---|
| otsu | 0.1 | 19.4 | 16240.5 | 13.3 | 16226.6 | 10.4 | 29.9 | 32.0 | 1024 1024 1024 1024 1024 |
| adaptive | 25.1 | 28.5 | 15.6 | 10.9 | 12.6 | 9.1 | 48.1 | 48.3 | 1024 1024 1024 1024 1024 |
| watershed | 28.8 | 28.3 | 23.2 | 16.0 | 18.7 | 14.6 | 47.7 | 47.3 | 256 256 64 256 1024 |
| rf | 0.5 | 25.1 | 2851.4 | 19.8 | 2837.5 | 13.2 | 41.4 | 41.8 | 1024 1024 1024 1024 1024 |
| DeepLabV3Plus-R50 | 29.1 | 45.5 | 35.6 | 14.4 | 23.0 | 7.1 | 65.5 | 65.4 | 256 256 256 256 256 |
| FPN-R50 | 40.1 | 50.9 | 26.8 | 14.9 | 13.9 | 6.5 | 66.9 | 66.8 | 256 256 256 256 256 |
| MONAI-UNet | 1.0 | 40.0 | 1586.3 | 14.3 | 1572.4 | 9.6 | 59.0 | 59.1 | 1024 1024 256 1024 1024 |
| UNet-R50 | 29.6 | 50.2 | 45.7 | 16.0 | 32.1 | 7.0 | 64.4 | 64.3 | 256 256 256 256 256 |

## Dice by magnification, our recipe, cv5

| Magnification | Images | DeepLabV3Plus-R50 | FPN-R50 | MONAI-UNet | UNet-R50 | FPN-R50 − MONAI-UNet |
|---|---|---|---|---|---|---|
| below ×2,000 | 7 | 50.0 | 45.4 | 26.7 | 40.5 | +18.7 |
| ×2,000–10,000 | 44 | 58.4 | 61.8 | 50.0 | 59.0 | +11.8 |
| ×10,000–50,000 | 48 | 72.7 | 73.5 | 67.9 | 70.5 | +5.6 |
| ×50,000 and above | 28 | 68.2 | 68.8 | 65.8 | 68.6 | +3.0 |

## Recipe gain by series, cv5 (our recipe − paper recipe, native Dice)

| Series | Images | DeepLabV3Plus-R50 | FPN-R50 | MONAI-UNet | UNet-R50 |
|---|---|---|---|---|---|
| P | 33 | -2.1 | +1.7 | -0.9 | -3.8 |
| W | 13 | +12.0 | +11.3 | +0.1 | +7.1 |
| mo | 35 | +7.3 | +7.3 | +7.3 | +8.2 |
| plain | 46 | +6.1 | +8.6 | +1.0 | +5.3 |

## Generalization: leave-one-series-out, our recipe, native Dice

| Model | Held out P | Held out W | Held out mo | Held out plain | Mean over series | cv5 (same model) |
|---|---|---|---|---|---|---|
| DeepLabV3Plus-R50 | 56.0 | 63.6 | 62.8 | 64.9 | 61.8 ± 3.9 | 65.4 ± 9.9 |
| FPN-R50 | 63.1 | 50.9 | 65.2 | 65.6 | 61.2 ± 6.9 | 66.7 ± 6.7 |
| MONAI-UNet | 60.8 | 50.7 | 57.8 | 53.2 | 55.6 ± 4.5 | 58.8 ± 7.2 |
| UNet-R50 | 59.4 | 59.6 | 59.1 | 55.6 | 58.4 ± 1.9 | 64.3 ± 6.1 |

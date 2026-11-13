# Phase 3 summary

Leak-free cv5, our recipe, 3 seeds (15 runs per model); ± = std across runs. Design and selection rules: RESEARCH_PLAN.md, Phase 3; selection used validation Dice only (results/phase3_choices.json), test Dice decides nothing. CPU ms = expected one-thread time per 1280×896 image on the laptop CPU, averaged over all 127 images at each image's band (FiLM costed as its base model). Δ test = paired difference to the plain model on per-image test Dice, 95% interval bootstrapped over zoom series; p = Wilcoxon over series means, Holm-corrected across the rows. Δ val = difference in mean validation Dice (the selection quantity). Train min = median over runs; training time and energy use only runs on AC power from start to end (excluded: TinyNetD-FPN+band20 1).

| Model | Params (M) | CPU ms | Test Dice | Val Dice | Δ val | Δ test (95% CI) | p | Pore F1 filtered | Porosity err (pp) | Train min | Train Wh |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TinyNetD-FPN | 0.949 | 248 | 66.0 ± 7.4 | 68.0 ± 5.7 | – | – | – | 48.1 | 4.46 ± 1.34 | 5.5 | 5.45 ± 0.16 |
| TinyNetD-FPN@0.5 | 0.949 | 63 | 65.6 ± 8.6 | 67.8 ± 5.8 | -0.19 | -0.4 (-1.7 to +0.9) | 1 | 42.2 | 3.70 ± 1.23 | 4.5 | 1.38 ± 0.04 |
| TinyNetD-FPN@0.25 | 0.949 | 24 | 62.9 ± 7.7 | 63.7 ± 6.9 | -4.29 | -3.1 (-6.1 to -0.0) | 1 | 37.3 | 4.67 ± 0.81 | 4.7 | 1.03 ± 0.07 |
| TinyNetD-FPN+band10 | 0.949 | 149 | 66.2 ± 6.7 | 67.8 ± 6.2 | -0.16 | +0.2 (-1.6 to +1.9) | 1 | 41.0 | 4.14 ± 1.57 | 5.4 | 4.02 ± 0.13 |
| TinyNetD-FPN+band20 | 0.949 | 106 | 65.8 ± 7.6 | 68.4 ± 6.3 | +0.47 | -0.2 (-2.2 to +1.8) | 1 | 39.8 | 3.54 ± 1.41 | 5.1 | 3.17 ± 0.20 |
| TinyNetD-FPN+band40 | 0.949 | 67 | 66.3 ± 8.1 | 68.6 ± 6.8 | +0.67 | +0.3 (-1.9 to +2.5) | 1 | 37.2 | 3.20 ± 1.21 | 4.8 | 2.00 ± 0.18 |
| TinyNetD-FPN+film | 0.950 | 248 | 66.4 ± 7.6 | 68.6 ± 5.3 | +0.60 | +0.4 (-1.2 to +2.2) | 1 | 48.4 | 4.64 ± 1.56 | 5.5 | 5.33 ± 0.08 |
| TinyNetD-FPN+film+band40 | 0.950 | 67 | 64.6 ± 8.3 | 69.5 ± 6.1 | +1.56 | -1.4 (-4.0 to +0.9) | 1 | 37.0 | 3.81 ± 1.29 | 5.4 | 2.03 ± 0.14 |
| TinyNetD-FPN+kd | 0.949 | 248 | 66.0 ± 7.0 | 67.2 ± 6.6 | -0.73 | +0.0 (-1.4 to +1.5) | 1 | 47.5 | 4.67 ± 1.62 | 7.0 | 7.90 ± 0.10 |
| FPN-R50 | 26.110 | 2818 | 66.7 ± 6.7 | 68.8 ± 5.0 | – | – | – | 50.9 | 4.83 ± 1.54 | 11.4 | 12.00 ± 1.20 |
| FPN-R50+band40 | 26.110 | 716 | 67.0 ± 7.0 | 68.6 ± 7.4 | -0.17 | +0.2 (-2.6 to +2.9) | 1 | 43.0 | 3.91 ± 1.20 | 7.0 | 6.44 ± 0.29 |
| FPN-R50+film | 26.114 | 2818 | 67.4 ± 5.9 | 68.8 ± 5.2 | -0.05 | +0.7 (-0.8 to +2.2) | 1 | 50.3 | 4.76 ± 1.34 | 11.7 | 14.28 ± 1.46 |
| MobileNetV3L-FPN256 (teacher) | 4.887 | 948 | 68.9 ± 5.8 | 70.5 ± 6.3 | – | – | – | 51.7 | 4.40 ± 1.52 | 6.9 | 8.35 ± 0.92 |

## Pre-registered choices (validation Dice)

- Keep FiLM / distillation if validation Dice ≥ 67.97 + 0.5 = 68.47: film 68.57 → kept, kd 67.25 → dropped.
- T* (best band on TinyNetD-FPN): T = 10: 67.81, T = 20: 68.44, T = 40: 68.64 → **T* = 40**, so FPN-R50 ran with +band40.
- Resolution policy: cheapest within 0.5 of the best (68.64, so ≥ 68.14): native 67.97 at 248 ms, @0.5 67.78 at 63 ms, +band10 67.81 at 149 ms, +band20 68.44 at 106 ms, +band40 68.64 at 67 ms → **+band40**. Combined model D = **TinyNetD-FPN+film+band40**.

## Dice vs CPU: TinyNetD-FPN at each resolution policy

Share of images at full / ½ / ¼ scale for each band; uniform policies put every image at one scale.

| Policy | Images at 1 / ½ / ¼ | CPU ms | Val Dice | Test Dice |
|---|---|---|---|---|
| native | 100% / 0% / 0% | 248 | 68.0 | 66.0 |
| +band10 | 54% / 14% / 32% | 149 | 67.8 | 66.2 |
| +band20 | 33% / 20% / 46% | 106 | 68.4 | 65.8 |
| @0.5 | 0% / 100% / 0% | 63 | 67.8 | 65.6 |
| +band40 | 17% / 17% / 67% | 67 | 68.6 | 66.3 |
| @0.25 | 0% / 0% / 100% | 24 | 63.7 | 62.9 |

## Bands vs uniform scaling and native, paired on test images

| Comparison | CPU ms | Δ test (95% CI) | p |
|---|---|---|---|
| +band40 − @0.5 | 67 vs 63 | +0.7 (-1.7 to +3.1) | 1 |
| +band20 − @0.5 | 106 vs 63 | +0.2 (-1.8 to +2.1) | 1 |
| +band20 − native | 106 vs 248 | -0.2 (-2.2 to +1.8) | 1 |
| +band40 − native | 67 vs 248 | +0.3 (-1.9 to +2.5) | 1 |

## RQ3: does pixel-size information help the tiny model more than the heavy one?

Per test image: (Dice gain of the change on TinyNetD-FPN) − (its gain on FPN-R50), Dice points. Supported if the 95% interval, bootstrapped over zoom series, lies above 0. p = Wilcoxon over series means of the difference, Holm-corrected over the two changes.

| Change | Images (series) | Gain on TinyNetD-FPN | Gain on FPN-R50 | Difference (95% CI) | p | Supported |
|---|---|---|---|---|---|---|
| +film | 127 (55) | +0.4 | +0.7 | -0.2 (-2.2 to +2.0) | 1 | no |
| +band40 | 127 (55) | +0.3 | +0.2 | +0.1 (-2.8 to +3.1) | 1 | no |

## Gains by magnification (test Dice points, mean over images)

Phase 1 found FPN-R50's lead over small models largest at low magnification. Columns: gain on TinyNetD-FPN / gain on FPN-R50.

| Magnification | Images | +film | +band40 | FPN-R50 − TinyNetD-FPN |
|---|---|---|---|---|
| below ×2,000 | 7 | +3.3 / +5.4 | +2.4 / +8.1 | +6.2 |
| ×2,000–10,000 | 44 | +0.8 / +0.9 | +0.1 / +2.4 | +1.3 |
| ×10,000–50,000 | 48 | -1.2 / -1.3 | -1.8 / -0.7 | +0.2 |
| ×50,000 and above | 28 | +2.0 / +2.5 | +3.8 / -3.5 | -0.6 |

## E: CPU deployment with ONNX Runtime, fp32 and INT8

The network is exported to ONNX; resampling around it stays in PyTorch and is timed with it. INT8 = static quantization of Conv layers (QDQ, per-channel int8 weights, uint8 activations, MinMax calibration on 16 training images of the fold). Which conv groups become INT8 is decided on fold-0 validation images: a group is kept if quantizing it alone costs ≤ 0.5 Dice points.

### INT8 sensitivity (fold-0 validation images, Dice points vs ONNX fp32)

| Model | Quantized | Convs | Mean Δ | Worst image | INT8 |
|---|---|---|---|---|---|
| TinyNetD-FPN+film+band40 | conv_stem | 1 | -5.91 | -54.3 | no |
| TinyNetD-FPN+film+band40 | conv_dw | 11 | -21.16 | -92.3 | no |
| TinyNetD-FPN+film+band40 | conv_reduce | 11 | +0.24 | -0.8 | yes |
| TinyNetD-FPN+film+band40 | conv_expand | 11 | +0.27 | -0.6 | yes |
| TinyNetD-FPN+film+band40 | conv_pw | 11 | -12.83 | -62.2 | no |
| TinyNetD-FPN+film+band40 | conv_pwl | 10 | +0.40 | -1.1 | yes |
| TinyNetD-FPN+film+band40 | decoder+head | 12 | -0.02 | -1.1 | yes |
| TinyNetD-FPN+film+band40 | every layer | | -24.48 | -82.6 | |
| TinyNetD-FPN+film+band40 | every conv | | -22.11 | -64.0 | |
| TinyNetD-FPN+film+band40 | **recipe** | | +0.78 | -1.7 | |
| TinyNetD-FPN@0.5 | conv_stem | 1 | -6.59 | -24.7 | no |
| TinyNetD-FPN@0.5 | conv_dw | 11 | -35.66 | -85.9 | no |
| TinyNetD-FPN@0.5 | conv_reduce | 11 | +0.02 | -0.5 | yes |
| TinyNetD-FPN@0.5 | conv_expand | 11 | -0.01 | -0.8 | yes |
| TinyNetD-FPN@0.5 | conv_pw | 11 | -37.34 | -93.3 | no |
| TinyNetD-FPN@0.5 | conv_pwl | 10 | -0.33 | -1.9 | yes |
| TinyNetD-FPN@0.5 | decoder+head | 12 | -0.11 | -1.9 | yes |
| TinyNetD-FPN@0.5 | every layer | | -50.86 | -94.5 | |
| TinyNetD-FPN@0.5 | every conv | | -52.21 | -94.5 | |
| TinyNetD-FPN@0.5 | **recipe** | | -0.37 | -2.8 | |

### Test accuracy by runtime (all checkpoints; Δ paired per image, averaged over seeds)

| Model | Checkpoints | PyTorch fp32 | ONNX fp32 | ONNX INT8 | Δ INT8 − fp32 (95% CI) | Max per-image \|ONNX − PyTorch\| fp32 |
|---|---|---|---|---|---|---|
| TinyNetD-FPN+film+band40 | 15 | 64.56 | 64.56 | 64.35 | -0.2 (-0.5 to +0.0) | 0.150 |
| TinyNetD-FPN@0.5 | 5 | 64.07 | 64.07 | 63.51 | -0.5 (-1.1 to +0.1) | 0.174 |

### CPU time per 1280×896 image and model file size

Expected time = mean over the 127 images at each image's network input scale; per-scale columns are one-thread times, pinned to one performance core (logical CPU in results/deploy_int8.json; PyTorch times agree with results/resources.csv). 'all' = all threads: on this hybrid CPU, ONNX Runtime's default thread pool is slower than one thread, so one thread is the deployment setting.

| Model | Runtime | Expected ms, 1 thread | Expected ms, all | ×1 | ×½ | ×¼ | File MB |
|---|---|---|---|---|---|---|---|
| TinyNetD-FPN+film+band40 | PyTorch fp32 | 65 | 68 | 247 | 62 | 21 | – |
| TinyNetD-FPN+film+band40 | ONNX fp32 | 49 | 129 | 163 | 43 | 23 | 3.67 |
| TinyNetD-FPN+film+band40 | ONNX INT8 | 43 | 163 | 142 | 39 | 20 | 2.18 |
| TinyNetD-FPN@0.5 | PyTorch fp32 | 61 | 68 | – | 61 | – | – |
| TinyNetD-FPN@0.5 | ONNX fp32 | 43 | 157 | – | 43 | – | 3.67 |
| TinyNetD-FPN@0.5 | ONNX INT8 | 38 | 185 | – | 38 | – | 2.17 |

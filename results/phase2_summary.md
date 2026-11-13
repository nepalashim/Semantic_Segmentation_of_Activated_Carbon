# Phase 2 summary

Leak-free cv5, our recipe; ± = std across runs (folds × seeds). Costs at 1280×896 on the laptop CPU (one thread, and all 16 threads). Success criteria (RESEARCH_PLAN.md section 3): Dice ≥ 64.7 (97% of the best heavy model), ≤ 1 M params, < 1 s on one CPU thread, ≤ 4 min training. Δ = paired difference to FPN-R50 on per-image Dice, with a 95% interval bootstrapped over zoom series and Holm-corrected p over series. Front: on the Pareto front of Dice vs one-thread CPU time (L) or vs params (P).

| Model | Family | Params (M) | GFLOPs | CPU ms (1 / all) | CPU peak MB (rise) | Dice | Val Dice | Δ vs FPN-R50 | p | Pore F1 filtered | Porosity err (pp) | Train min | Train Wh | Runs | Meets | Front |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TinyNetD-FPN@0.25 | Input resolution | 0.949 | 0.6 | 24 / 18 | 658 (24) | 62.9 ± 7.7 | 63.7 ± 6.9 | -3.8 (-7.1 to -0.6) | 1 | 37.3 | 4.67 ± 0.81 | 4.8 ± 0.4 | 1.03 ± 0.07 | 15 | params, CPU | L |
| TinyNetD-FPN@0.5 | Input resolution | 0.949 | 2.1 | 63 / 32 | 683 (50) | 65.6 ± 8.6 | 67.8 ± 5.8 | -1.1 (-3.7 to +1.2) | 1 | 42.2 | 3.70 ± 1.23 | 4.7 ± 0.6 | 1.38 ± 0.04 | 15 | Dice, params, CPU | – |
| MobileNetV3L-FPN128@0.25 | Input resolution | 3.524 | 2.0 | 38 / 25 | 673 (21) | 65.8 ± 6.9 | 68.1 ± 6.4 | -0.9 (-3.7 to +1.7) | 1 | 41.0 | 4.25 ± 0.93 | 4.9 ± 0.2 | 1.07 ± 0.05 | 15 | Dice, CPU | L |
| MobileNetV3L-FPN128@0.5 | Input resolution | 3.524 | 6.9 | 118 / 54 | 726 (74) | 67.4 ± 7.8 | 70.1 ± 5.9 | +0.7 (-2.0 to +3.1) | 1 | 47.2 | 4.35 ± 1.64 | 4.9 ± 0.2 | 1.80 ± 0.05 | 15 | Dice, CPU | L |
| EfficientNetB0-FPN-MicroNet@0.25 | Input resolution | 4.141 | 1.5 | 44 / 31 | 694 (36) | 63.0 ± 6.1 | 65.2 ± 6.2 | -3.8 (-6.2 to -1.2) | 0.49 | 39.5 | 5.11 ± 1.37 | 5.9 ± 0.3 | 1.33 ± 0.05 | 15 | CPU | – |
| EfficientNetB0-FPN-MicroNet@0.5 | Input resolution | 4.141 | 5.2 | 133 / 60 | 796 (139) | 67.4 ± 8.1 | 70.0 ± 5.9 | +0.7 (-1.7 to +3.0) | 1 | 46.9 | 4.66 ± 2.08 | 6.2 ± 0.8 | 2.60 ± 0.13 | 15 | Dice, CPU | L |
| MobileNetV3L-FPN256@0.25 | Input resolution | 4.887 | 5.7 | 79 / 34 | 693 (32) | 66.0 ± 6.5 | 69.0 ± 6.3 | -0.8 (-3.4 to +1.7) | 1 | 41.6 | 4.37 ± 1.62 | 5.0 ± 0.5 | 1.17 ± 0.04 | 15 | Dice, CPU | L |
| MobileNetV3L-FPN256@0.5 | Input resolution | 4.887 | 19.9 | 244 / 85 | 793 (131) | 68.4 ± 6.8 | 69.8 ± 6.1 | +1.7 (-0.1 to +3.6) | 1 | 48.2 | 4.37 ± 1.55 | 5.3 ± 1.0 | 2.75 ± 0.20 | 15 | Dice, CPU | L |
| MONAI-UNet | Phase 1 reference | 1.625 | 26.4 | 364 / 109 | 1136 (157) | 58.8 ± 7.2 | 59.5 ± 6.9 | -7.9 (-11.6 to -4.2) | 0.032 | 40.0 | 6.56 ± 1.74 | 2.9 ± 0.1 | 3.50 ± 0.15 | 15 | CPU, train | – |
| FPN-R50 | Phase 1 reference | 26.110 | 268.9 | 2818 / 731 | 1446 (623) | 66.7 ± 6.7 | 68.8 ± 5.0 | – | – | 50.9 | 4.83 ± 1.54 | 11.6 ± 0.6 | 12.00 ± 1.20 | 15 | Dice | – |
| DeepLabV3Plus-R50 | Phase 1 reference | 26.671 | 316.3 | 3242 / 922 | 1496 (672) | 65.4 ± 9.9 | 67.0 ± 7.4 | -1.3 (-3.6 to +0.7) | 0.94 | 45.5 | 4.87 ± 2.42 | 13.2 ± 0.4 | 14.20 ± 1.31 | 15 | Dice | – |
| UNet-R50 | Phase 1 reference | 32.515 | 368.5 | 3426 / 1022 | 1652 (779) | 64.3 ± 6.1 | 63.5 ± 6.0 | -2.4 (-4.7 to -0.4) | 0.29 | 50.2 | 5.82 ± 1.39 | 16.9 ± 0.2 | 15.72 ± 0.73 | 15 | none | – |
| MONAI-UNet-w4 | Width-scaled U-Net, scratch | 0.102 | 1.7 | 59 / 25 | 1044 (77) | 57.8 ± 7.9 | 58.2 ± 7.3 | -9.0 (-12.9 to -4.9) | 0.0094 | 40.7 | 7.08 ± 2.42 | 3.1 ± 0.3 | 1.50 ± 0.04 | 5 | params, CPU, train | P |
| MONAI-UNet-w8 | Width-scaled U-Net, scratch | 0.407 | 6.7 | 133 / 41 | 1058 (90) | 58.5 ± 7.8 | 58.5 ± 7.1 | -8.3 (-11.9 to -4.5) | 0.014 | 40.7 | 6.78 ± 2.03 | 3.3 ± 0.1 | 2.82 ± 0.04 | 5 | params, CPU, train | – |
| MONAI-UNet-w32 | Width-scaled U-Net, scratch | 6.495 | 104.9 | 1141 / 306 | 1420 (409) | 58.6 ± 8.3 | 59.8 ± 7.0 | -8.2 (-11.9 to -4.5) | 0.0025 | 39.5 | 6.68 ± 1.41 | 5.1 ± 0.3 | 6.03 ± 0.73 | 5 | none | – |
| MobileNetV3L-FPN128 | Decoder variant | 3.524 | 27.6 | 457 / 182 | 942 (289) | 68.6 ± 6.5 | 69.9 ± 5.7 | +1.8 (-1.0 to +4.7) | 1 | 50.1 | 4.57 ± 1.57 | 6.1 ± 0.5 | 6.86 ± 0.17 | 15 | Dice, CPU | LP |
| MobileNetV3L-UNet | Decoder variant | 3.693 | 28.1 | 487 / 179 | 955 (302) | 68.1 ± 7.5 | 69.8 ± 5.7 | +1.3 (-0.6 to +3.3) | 1 | 50.4 | 4.83 ± 1.82 | 7.0 ± 0.2 | 8.88 ± 0.28 | 15 | Dice, CPU | – |
| MobileNetV3L-FPN256 | Decoder variant | 4.887 | 79.7 | 948 / 292 | 1118 (457) | 68.9 ± 5.8 | 70.5 ± 6.3 | +2.1 (-0.3 to +4.5) | 1 | 51.7 | 4.40 ± 1.52 | 7.0 ± 0.2 | 8.35 ± 0.92 | 15 | Dice, CPU | LP |
| EfficientNetB0-FPN-MicroNet | Pretraining variant | 4.141 | 21.0 | 535 / 221 | 1133 (476) | 67.8 ± 5.6 | 70.1 ± 5.6 | +1.0 (-1.2 to +3.2) | 1 | 50.7 | 4.79 ± 1.73 | 8.1 ± 0.7 | 9.60 ± 0.29 | 15 | Dice, CPU | – |
| EfficientNetB0-FPN-scratch | Pretraining variant | 4.141 | 21.0 | 531 / 210 | 1133 (476) | 62.2 ± 9.7 | 62.9 ± 7.1 | -4.5 (-7.1 to -1.9) | 0.052 | 40.7 | 7.13 ± 3.69 | 8.1 ± 0.1 | 9.55 ± 0.12 | 5 | CPU | – |
| MobileViTXXS-FPN | Mobile hybrid + slim FPN | 1.082 | 16.0 | 1192 / 364 | 838 (200) | 64.4 ± 7.9 | 67.3 ± 6.6 | -2.4 (-5.9 to +1.2) | 1 | 47.3 | 4.97 ± 1.56 | 8.6 ± 0.4 | 8.98 ± 0.12 | 5 | none | – |
| MobileViTv2-050-FPN | Mobile hybrid + slim FPN | 1.256 | 21.4 | 420 / 181 | 912 (274) | 62.5 ± 8.7 | 64.8 ± 7.1 | -4.2 (-6.9 to -1.5) | 0.092 | 40.0 | 5.24 ± 2.14 | 7.9 ± 0.7 | 7.98 ± 0.18 | 5 | CPU | – |
| MobileViTXS-FPN | Mobile hybrid + slim FPN | 2.072 | 36.6 | 1802 / 514 | 1189 (543) | 65.1 ± 8.3 | 68.4 ± 6.6 | -1.6 (-4.8 to +1.3) | 0.76 | 50.2 | 4.97 ± 1.77 | 10.0 ± 0.7 | 10.67 ± 0.99 | 15 | Dice | – |
| MobileViTv2-075-FPN | Mobile hybrid + slim FPN | 2.644 | 41.5 | 703 / 294 | 1053 (406) | 67.9 ± 7.2 | 69.1 ± 7.3 | +1.1 (-2.0 to +4.3) | 1 | 48.2 | 4.53 ± 1.93 | 8.4 ± 0.8 | 9.60 ± 0.36 | 5 | Dice, CPU | P |
| MobileViTS-FPN | Mobile hybrid + slim FPN | 5.099 | 68.9 | 2471 / 671 | 1171 (505) | 66.2 ± 9.2 | 68.0 ± 6.4 | -0.5 (-4.3 to +3.0) | 1 | 49.6 | 4.37 ± 1.58 | 15.9 ± 0.4 | 19.37 ± 1.19 | 5 | Dice | – |
| MobileNetV3S050-FPN | Mobile CNN + slim FPN | 0.396 | 5.3 | 129 / 50 | 783 (154) | 62.6 ± 7.1 | 64.4 ± 6.2 | -4.1 (-6.8 to -1.2) | 0.12 | 39.7 | 6.47 ± 3.52 | 4.8 ± 0.6 | 1.95 ± 0.12 | 15 | params, CPU | P |
| MobileNetV3S075-FPN | Mobile CNN + slim FPN | 0.708 | 6.3 | 143 / 57 | 793 (161) | 65.1 ± 6.3 | 65.9 ± 6.5 | -1.6 (-4.0 to +0.4) | 1 | 42.4 | 5.18 ± 2.07 | 5.0 ± 0.7 | 2.40 ± 0.19 | 15 | Dice, params, CPU | P |
| TinyNetD-FPN | Mobile CNN + slim FPN | 0.949 | 8.3 | 248 / 98 | 829 (195) | 66.0 ± 7.4 | 68.0 ± 5.7 | -0.7 (-3.1 to +1.4) | 1 | 48.1 | 4.46 ± 1.34 | 5.8 ± 0.7 | 5.45 ± 0.16 | 15 | Dice, params, CPU | P |
| MobileNetV3S100-FPN | Mobile CNN + slim FPN | 1.071 | 6.9 | 148 / 57 | 794 (158) | 65.4 ± 8.7 | 68.4 ± 7.1 | -1.3 (-4.3 to +1.5) | 1 | 47.4 | 4.34 ± 1.60 | 5.1 ± 0.4 | 2.47 ± 0.04 | 5 | Dice, CPU | – |
| MobileOneS0-FPN | Mobile CNN + slim FPN | 1.248 | 17.3 | 265 / 97 | 854 (182) | 66.4 ± 9.5 | 68.5 ± 6.5 | -0.3 (-2.5 to +1.8) | 1 | 49.2 | 5.03 ± 2.12 | 13.8 ± 0.3 | 16.03 ± 0.15 | 5 | Dice, CPU | P |
| MobileNetV3L-FPN | Mobile CNN + slim FPN | 3.146 | 14.3 | 285 / 123 | 853 (204) | 67.1 ± 7.9 | 69.8 ± 6.0 | +0.3 (-2.3 to +3.0) | 1 | 49.1 | 4.81 ± 1.78 | 6.2 ± 0.6 | 6.15 ± 0.17 | 15 | Dice, CPU | – |
| EfficientNetB0-FPN | Mobile CNN + slim FPN | 4.141 | 21.0 | 533 / 208 | 1133 (476) | 67.4 ± 7.0 | 69.9 ± 5.8 | +0.6 (-1.3 to +2.5) | 1 | 50.8 | 4.42 ± 1.52 | 7.8 ± 0.4 | 9.45 ± 0.55 | 15 | Dice, CPU | – |
| SegFormer-B0 | Efficient transformer | 3.711 | 98.2 | 2555 / 640 | 1578 (926) | 64.6 ± 8.2 | 66.5 ± 5.9 | -2.1 (-4.7 to +0.3) | 1 | 49.4 | 5.73 ± 2.14 | 8.9 ± 0.3 | 9.62 ± 0.37 | 5 | none | – |
| EGE-UNet | Purpose-built tiny | 0.053 | 2.2 | 242 / 105 | 788 (162) | 53.5 ± 11.4 | 55.5 ± 10.4 | -13.3 (-17.3 to -9.3) | 0.00014 | 31.6 | 8.19 ± 4.75 | 10.0 ± 1.0 | 7.24 ± 0.11 | 5 | params, CPU | P |
| UNeXt-S | Purpose-built tiny | 0.253 | 3.1 | 175 / 57 | 765 (139) | 53.6 ± 11.9 | 55.6 ± 9.1 | -13.1 (-17.4 to -8.8) | 5.5e-05 | 33.8 | 8.66 ± 3.44 | 4.0 ± 0.3 | 3.12 ± 0.09 | 5 | params, CPU, train | – |
| UNeXt | Purpose-built tiny | 1.472 | 19.0 | 489 / 141 | 902 (268) | 58.6 ± 9.8 | 58.4 ± 7.9 | -8.1 (-11.1 to -5.1) | 0.00056 | 38.9 | 8.26 ± 3.60 | 4.6 ± 0.4 | 5.51 ± 0.11 | 5 | CPU | – |
| LRASPP-MobileNetV3L | Purpose-built tiny | 3.218 | 17.0 | 292 / 112 | 869 (222) | 67.0 ± 7.6 | 68.6 ± 6.3 | +0.3 (-2.9 to +3.3) | 1 | 44.8 | 4.39 ± 0.90 | 5.6 ± 0.2 | 6.25 ± 0.09 | 5 | Dice, CPU | – |

## Classical methods (reference)

| Method | Dice | Pore F1 filtered | CPU ms (1 thread) | Front |
|---|---|---|---|---|
| adaptive | 48.0 ± 9.1 | 28.5 | 1904 | – |
| otsu | 29.9 ± 7.4 | 19.4 | 8 | L |
| rf | 41.3 ± 4.7 | 25.1 | 6596 | – |
| watershed | 47.6 ± 9.5 | 28.3 | 370 | – |

## Models with seeds 1 and 2 (chosen on seed-0 validation Dice)

The other Phase 2 models have one seed (5 runs), so their intervals are wider.

| Model | Params (M) |
|---|---|
| MobileNetV3L-FPN128 | 3.524 |
| MobileNetV3L-FPN | 3.146 |
| MobileNetV3L-FPN256 | 4.887 |
| EfficientNetB0-FPN-MicroNet | 4.141 |
| EfficientNetB0-FPN | 4.141 |
| MobileViTXS-FPN | 2.072 |
| MobileNetV3L-UNet | 3.693 |
| TinyNetD-FPN | 0.949 |
| MobileNetV3S075-FPN | 0.708 |
| MobileNetV3S050-FPN | 0.396 |

## Shortlist for the input-resolution sweep (validation Dice only)

| Model | Mean validation Dice | Params (M) |
|---|---|---|
| MobileNetV3L-FPN256 | 70.5 | 4.887 |
| EfficientNetB0-FPN-MicroNet | 70.1 | 4.141 |
| MobileNetV3L-FPN128 | 69.9 | 3.524 |
| TinyNetD-FPN | 68.0 | 0.949 |

## Input resolution: Dice and one-thread CPU time at each scale

| Model | 1 | 1/2 | 1/4 |
|---|---|---|---|
| EfficientNetB0-FPN-MicroNet | 67.8 · 535 ms | 67.4 · 133 ms | 63.0 · 44 ms |
| MobileNetV3L-FPN128 | 68.6 · 457 ms | 67.4 · 118 ms | 65.8 · 38 ms |
| MobileNetV3L-FPN256 | 68.9 · 948 ms | 68.4 · 244 ms | 66.0 · 79 ms |
| TinyNetD-FPN | 66.0 · 248 ms | 65.6 · 63 ms | 62.9 · 24 ms |

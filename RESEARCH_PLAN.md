# Research Plan: Lightweight, Minimal-Resource Pore Segmentation in SEM Images of Activated Carbon

**Working title:** *How small can a pore segmenter be? Scale-aware, resource-efficient segmentation of activated-carbon SEM images*

**Baseline paper:** Pokharel et al., "A Comparative Study of State-of-the-Art Deep Learning Models for Semantic Segmentation of Pores in SEM Images of Activated Carbon," *IEEE Access* 12 (2024), pp. 50217–50243, doi:10.1109/ACCESS.2024.3381523.
**Baseline code:** github.com/sem-segmentation/sem-segmentation, mirrored at github.com/bhimrazy/sem-segmentation (identical source, MIT license). Cloned locally in `sem-segmentation/`. The dataset is linked into it at `sem-segmentation/data/`.

**Central claim we aim to support:**
> A model with under 1 M parameters that uses free SEM magnification metadata matches heavy 24–67 M-parameter models at measuring pores, runs on a CPU, and trains in minutes. This is shown under a leak-free, cross-validated protocol and checked against classical tools and against physical pore measurements.

---

## 1. Evidence base (audit, 2026-11-02 / 03)

### 1.1 Dataset facts

| Fact | Detail |
|---|---|
| Size and format | 128 pairs, 1280×960, 8-bit grayscale (palette TIFF), masks {0,255}. Pore fraction: mean 11.8%, median 7.0%, range 0.23–66% |
| Duplicate | `img_78` ≡ `img_79` (identical pixels and masks), so **127 unique images** |
| Naming mismatch | `img_603P.tif` ↔ `mask_603.tif` |
| SEM databar | Bottom 64 rows of every image (Hitachi S-4800: kV, WD, magnification, scale bar). Usable field is 1280×896 |
| **Magnification / pixel size** | Read from every databar (`src/metadata.py` → `data/metadata.csv`). Magnification **×400 to ×800,000** (39 distinct values), so pixel size spans **0.12–248 nm/px, a ~2,000× range**. Pixel size from magnification (nm/px = 99,219 / mag, Hitachi 127 mm convention) agrees with the scale-bar measurement within **0.12% on all 128 images**. All at 10 kV; detectors SE(U) 93, SE(M) 35; WD 8.3–11.1 mm |
| **Pores** | 1,766 labeled pores in the 127 unique images (median 9.5 per image, max 85). Equivalent diameters **1 nm – 49 µm** (median 464 nm). IUPAC classes: **92.9% macro** (> 50 nm), **6.8% meso** (120 pores, 2–50 nm, all from high-magnification images), 0.3% < 2 nm (5 specks at or below the instrument's ~1 nm resolution, probably label noise) |
| **Zoom series** | SIFT matches whose fitted scale equals the magnification ratio (`src/splits.py`) reveal **28 groups of overlapping images covering 100 of 127 images**: the same sample region imaged at several zoom levels, always consecutive numbers within one series. Cross-series pairs reach ≤ 6 consistent matches (vs up to 792 within groups), so there are no false links |
| Series | `P` (33), `W` (13), `mo` (35), unsuffixed (47). Checked 2026-11-11 against the paper and the authors' synthesis papers [81–83]. **`W` = walnut and `P` = peach stone are well supported:** [81] codes its walnut carbons WSP-4/5/6 (ZnCl₂, 400/500/600 °C), and [82] labels its peach SEM images "P4-1, P4-2" (400 °C) and carbonizes at exactly 400/500/600/700 °C, matching `P`'s file numbers 4xx–7xx. The hundreds digit of three-digit names is therefore probably the activation temperature (`W` has only 4xx). **`mo` and unsuffixed are unresolved.** The paper's other materials are Rudraksha (no synthesis paper cited) and corncob ([83], activated with H₃PO₄). Unsuffixed names form two groups: 410–714, with the same hundreds pattern as `P`, and 43–79, which continue `mo1`–`mo42` without a single collision and may come from the same numbering run. **Only the authors can confirm** |
| Label completeness | Some visible pores are unlabeled (e.g. `707P`, `400W`) |

### 1.2 Evaluation problems in the baseline (A-items, all verified)

| ID | Problem | Evidence |
|---|---|---|
| **A1** | **Test-set leakage: 14 of 25 test images (56%) share content with training images.** `img_79` is identical to `img_78` (train), and 13 more directly overlap a training image (same sample region, often at another zoom; e.g. `614`↔`613` with 792 verified matches) | pixel/mask comparison; magnification-consistent SIFT matching (`data/overlap_pairs.csv`); split reproduced from `src/utils.py` |
| **A2** | The paper's stated 572×572 center crop never existed in the code. Every version resizes the full frame (databar included, aspect ratio distorted) to 256×256 | full git history: "572" appears only as a printed number in a deleted notebook; `CenterCrop` only inside model skip connections |
| **A3** | Settings chosen by looking at test scores: epoch budgets, LRs and batch sizes compared on the same 25 test images; best value (73.62%) reported. No CV, no repeated seeds, no error bars | paper §V-B–D, Tables 3–9 |
| **A4** | Tested weights are not the best checkpoint: `trainer.test(model, …)` without `ckpt_path` evaluates the final in-memory weights, typically ~20 epochs past the best validation loss under early stopping. **Phase 1: no practical effect.** On cv5, final weights score as well as or better than best-validation weights for the heavy models (60.0–60.5 vs 58.9–60.2) | `main.py`; no `ckpt_path` anywhere in history; `results/paper_protocol/` |
| **A5** | Internal inconsistencies: DeepLabV3 67.08% (results) vs 67.71% (conclusion); FPN 66.94% vs 67.15%; scheduler patience 20 (paper) vs 5 (code). The "optimal LRs" are 0.001 / 2ᵏ, i.e. artifacts of the halving schedule | paper text vs `src/model.py` |
| **A6** | Metric under-specified: MONAI per-image mean Dice at 256×256, against bilinearly resized (non-binary) masks | `src/model.py`, `src/dataset.py` |
| **A7** | Weak training setup: no augmentation on 78 images; ImageNet-pretrained encoders fed images without ImageNet normalization | `src/dataset.py`, full history |
| **A8** | Model identity unclear: the factory name `UNet` builds a MONAI U-Net (1.625 M params, verified), not a ResNet-50 U-Net (`SmpResUNet`). **Phase 1: the paper's numbers most likely come from the MONAI U-Net.** The paper's U-Net peaks at epoch 110 (Dice 60.20, IoU 49.51). The R50 U-Net stops by epoch 64 with IoU 51–56, while the MONAI U-Net runs to the 100-epoch cap. With the cap at 150, its runs reach Dice 53.9–59.9, and the highest has IoU 50.08. This is strong circumstantial evidence, not proof | `src/models/factory.py`; `scripts/check_unet_epoch_cap.py`, `results/logs/phase1_followup.log` |

**Consequence:** the baseline's reported numbers are not precise enough to beat by small margins. We re-run its best models under a corrected protocol and compare against that.

---

## 2. Research gaps and how we address them

| Gap | What the baseline leaves open | Our response | Priority |
|---|---|---|---|
| **G1. Cost never measured** | Claims to be "computationally cheap, fast, and relatively inexpensive" but reports no latency, FLOPs, hardware or training cost. Only heavy models tested (24–67 M params) | Resource-aware benchmark: accuracy vs params, FLOPs, CPU latency, memory, training time and energy, across a lightweight model sweep | **Core** |
| **G3. Scale ignored** | ~2,000× pixel-size range (0.12–248 nm/px) unused by paper and code; their 256×256 resize shrinks every image a further ~4× | **Main method idea:** physical-scale normalization (resample to a canonical nm/px) or metadata conditioning, so a tiny model does not need to learn the scale range | **Core** |
| **G2. No classical baselines** | Thresholding, watershed and Ilastik are argued to be inadequate but never tested | Otsu, adaptive threshold, watershed, Ilastik-style random forest as the zero/low-cost floor | **Core (supporting evidence)** |
| **A1–A8** | Evaluation problems (section 1.2) | Corrected, leak-free, cross-validated protocol; re-run the paper's best models under it | **Foundation** |
| **G4. No physical measurement** | Motivated by micro/meso/macropore measurement, but outputs only pixel masks. The labels are 93% macropores; mesopores appear only in high-magnification images; micropores (< 2 nm) are at or below the instrument's resolution | Porosity and pore-size distribution in physical units. State explicitly which pore classes are resolvable. Size-based pore classification (the paper's own future work) | Supporting |
| **G5. No instances** | Semantic masks merge touching pores, so no pore counts or per-pore sizes | Near-zero-cost instance separation (distance transform + watershed) on top of any model; pore-level metrics | Supporting |
| **G6. Annotation cost** | 45 min/image acknowledged; automated masking left as future work; no learning curve | Learning curves vs number of labeled images; optional SAM-assisted or sparse labeling | Supporting |
| **G7. Label reliability** | Single annotator, no agreement measured, some pores unlabeled | Optional re-labeling of 10–15 images to estimate the noise ceiling | Skipped (2026-11-14); stated as a limitation |
| **G8. Generalization** | Random split mixes materials and sessions | Grouped CV and leave-one-series-out evaluation | Comes free with the protocol |
| *New materials* | Paper's first future-work item | Out of scope unless SEM access is available | — |

---

## 3. Research questions

| # | Question | Gaps | Hypothesis |
|---|---|---|---|
| **RQ1** | How much of the baseline's performance comes from the model, and how much from the protocol? | A1–A8 | Full-resolution tiles + augmentation improve the paper's heavy baselines by more than the gaps between their architectures. **Supported for the heavy models (Phase 1)** |
| **RQ2** | How small can a model be before pore-measurement quality drops, and does it beat classical tools? | G1, G2 | A < 1 M-param model stays within 2–3 Dice points of the best heavy model and clearly beats the best classical method (Dice 48). The accuracy–size curve has a clear "knee". **Supported (Phase 2):** TinyNetD-FPN (0.95 M) 66.0 vs FPN-R50 66.7, no significant difference |
| **RQ3** *(core novelty)* | Can free SEM metadata replace model capacity? | G3 | Physical-scale normalization lets a tiny model match a large one, and helps small models more than large ones. **Not supported (Phase 3):** pixel-size bands and FiLM help TinyNetD-FPN no more than FPN-R50 (difference of gains +0.1 and −0.2 points, intervals ±2–3), and neither measurably improves either model. The tiny model already matches the heavy one without metadata (RQ2) |
| **RQ4** | Do Dice differences matter for physical measurement? | G4, G5 | Models 2–3 Dice points apart give porosity and pore-size-distribution errors within annotation noise. **Partly supported (Phase 4):** TinyNetD-FPN and FPN-R50 (Dice tie) have the same porosity error and size distributions within 0.025 decades, but FPN-R50 detects individual pores better (pore F1 +5.7, +2.5 to +8.9). Downscaling keeps Dice and porosity but loses pores. The annotation-noise ceiling is not measured |
| **RQ5** | How much annotation is needed? | G6, G7 | 20–30 labeled images get within ~3 Dice points of the full set. **Not supported (Phase 5):** 40 images (30 annotator hours) are still 4.4 Dice points short (2.5 to 6.6), and the curve is still rising at 76 images. The tiny model matches FPN-R50 in Dice at every size from 5 to 76 images, with a steady 5–6 point pore-F1 gap |

**Success criteria (calibrated 2026-11-05 against Phase 1, leak-free cv5):**

| Criterion | Target | Phase 1 reference |
|---|---|---|
| Dice | **≥ 64.7** (97% of FPN-R50's 66.7) | DeepLabV3+-R50 65.4, U-Net-R50 64.3, MONAI U-Net 58.8, best classical 48.0 |
| Parameters | **≤ 1 M** | FPN-R50 26.1 M, MONAI U-Net 1.62 M |
| CPU latency | **< 1 s per 1280×896 image on one thread** | FPN-R50 2.8 s (0.7 s on 16 threads), MONAI U-Net 0.36 s (one performance-core thread, re-timed 2026-11-12) |
| Training | **≤ 4 min and about ≤ 4 Wh on one laptop GPU** (one third of FPN-R50) | FPN-R50 11.6 min and 12.0 Wh, MONAI U-Net 2.9 min and 3.5 Wh |

Stretch goal: trainable on CPU. The provisional limits (< 1 s on a laptop CPU, < 15 min training) did not separate anything: every heavy model already takes under 1 s on 16 threads, and two of the three train in under 15 min. The latency target assumes a laptop CPU and should be revisited if the deployment target changes (section 8, item 3).

A candidate passes on its mean Dice, and every comparison also reports a 95% interval bootstrapped over zoom series. With 55 series, these intervals are about 4 points wide even between close models (FPN-R50 − DeepLabV3+-R50: −0.7 to +3.6), so the data cannot prove a 2-point margin. The write-up says "no significant difference", not "equivalent", unless the whole interval lies within ±2 points.

---

## 4. Evaluation protocol (fixes A1–A8)

**Data**
- Drop `img_79` *(A1)*. Crop the databar and keep native resolution, with no squashing *(A2)*.
- Pixel size per image from the databar magnification (`data/metadata.csv`, verified against the scale bar).

**Splits and selection**
- **Primary:** 5-fold CV stratified by series, with each zoom series (overlap group) kept inside one fold (`splits/cv5.json`; zero leakage) × 3 seeds. Fold k is test, fold k+1 validation, the rest train (≈ 60/20/20). Mean ± std; paired Wilcoxon tests on per-image scores *(A1, A3)*.
- **Generalization:** leave-one-series-out, 4 folds (`splits/loso.json`), one seed *(G8)*.
- **Secondary:** the paper's seed-42 split (`splits/paper_seed42.json`), used only for direct comparison with reported numbers. Its 11 non-leaked test images are also reported separately.
- All hyperparameter and checkpoint choices are made on validation data. Test folds are touched once. Evaluate the best-validation checkpoint *(A3, A4)*.
- One fixed recipe for all models (e.g. AdamW + cosine schedule, fixed epoch budget), so LR schedules don't confound comparisons *(A5)*.

**Accuracy metrics** *(A6)*: our own transparent metric code, cross-checked once against MONAI under the paper's settings.
- Pixel level: global (pooled) Dice/IoU and per-image mean Dice/IoU, at full resolution with binary masks.
- Boundary F1 (2-px tolerance).
- Pore level: precision, recall and F1 (IoU ≥ 0.5 matching); pore count error *(G5)*. Reported raw and after removing predicted components below a minimum area, chosen without using the scored images, because raw values at native resolution mostly count specks (Phase 1).
- Physical: absolute porosity error; Wasserstein distance between predicted and true area-weighted pore-size distributions on log10(diameter), in decades, which is the same in px or µm within an image *(G4)*.

**Resource metrics** *(G1)*: params; GFLOPs at 1280×896; model size (fp32 and INT8); GPU and CPU latency (1 and N threads); peak memory; training wall-clock and energy (Wh); number of labeled images. Phase 1 measures GPU peak memory and fp32 size follows from params. CPU peak memory is added with the Phase 2 sweep and re-measured for the heavy baselines; ONNX Runtime fp32 and INT8 latency and file size come from Phase 3 (E).

**Measurement discipline:** run one job at a time, on AC power, through `src.keep_awake`, so time and energy are not distorted by other jobs or by sleep. Inflated heavy-model costs would bias the comparison toward our lightweight models. Between comparable runs, GPU energy varies by up to ±15% (the laptop alternates between about 55 W and 70 W) and training time by about ±4%, so smaller differences are not meaningful. Training is not fully deterministic: the same seed gave different scores on repeat runs, so seeds measure spread, not an exact replay.

**Training hygiene** *(A7)*: flips/rot90, brightness/contrast/gamma/noise, scale jitter (log-uniform ×0.5–2, crop capped at the image height; disabled when testing scale normalization, to isolate its effect); ImageNet normalization for pretrained encoders.

**Headline figures:** (1) Pareto front of Dice vs params, FLOPs and CPU latency, with classical baselines included; (2) learning curves; (3) pore-size distributions, predicted vs ground truth, in µm.

---

## 5. Phases

### Phase 0 — Data and evaluation infrastructure (≈ 1 week) · *A1–A8*
- [x] Dataset audit and baseline code audit (section 1)
- [x] Clone baseline repo; link dataset
- [x] Magnification parser → `data/metadata.csv` (`src/metadata.py`; exact glyph matching, cross-checked against the scale bar)
- [x] Overlap detection + splits → `splits/cv5.json`, `splits/loso.json`, `splits/paper_seed42.json`, `splits/groups.json` (`src/splits.py`)
- [x] Data pipeline: random full-resolution tiles with augmentation; whole-image evaluation dataset (`src/data.py`)
- [x] Metrics module (pixel, boundary, pore-level, physical) with 9 unit tests incl. MONAI cross-check (`src/metrics.py`, `tests/`)
- [x] Resource profiler: params, FLOPs (torch built-in), CPU/GPU latency, GPU memory, GPU energy via NVML (`src/resources.py`)
- [x] Reproduce FPN-R50 under the paper's protocol (`src/reproduce_paper.py`, `results/reproduce_paper/`)
  - Test Dice (final weights, as the paper evaluates): **64.90 / 66.18 / 67.69** for seeds 42 / 0 / 1, i.e. **66.3 ± 1.4**; IoU 52.9–57.1. Matches the paper's Experiment 1 FPN result (66.94 Dice, 54.55 IoU). **Exit check passed.**
  - Training seed alone moves test Dice by 2.8 points on the same split.
  - The 14 leaked test images score **73.2** mean Dice vs **57.4** for the 11 clean ones (≈ 16 points). Suggestive only: the leaked images may also be easier. The leak-free CV in Phase 1 is the proper test, and it attributes about 9 points to leakage (see Phase 1).
  - Cost per run: ~85 s and ~1.6 Wh of GPU energy (256×256 inputs, early stop around epoch 46–50).
- **Exit check:** metric unit tests pass. Re-running FPN-R50 under the paper's own protocol gives roughly their reported Dice (~67–74%).

### Phase 1 — Baselines · *G2, RQ1* · **done 2026-11-05**
- Classical floor: Otsu, adaptive threshold + morphology, marker-controlled watershed, Ilastik-style random forest on a multi-scale filter bank (CPU only). Parameters are chosen on train+val images (`src/classical.py`).
- Heavy baselines: FPN-R50, DeepLabV3+-R50, U-Net-R50 and the MONAI U-Net *(A8)*, under (a) the paper's protocol (`src/reproduce_paper.py`) and (b) ours (`src/train.py`).
- [x] Code for all of the above, cost profiling, summary tables with paired Wilcoxon tests (`src/summarize.py`), wake-lock wrapper (`src/keep_awake.py`), resumable queue (`scripts/phase1.sh`)
- [x] Run the queue: 180 runs in 19 h 43 min, one job at a time, with no sleep or restart events. All runs of each job type share one code fingerprint
- [x] Follow-up after auditing the results, 42 min (`scripts/phase1_followup.sh`): wider grids for adaptive and watershed (these 10 runs have a newer code fingerprint), the U-Net epoch-cap check, the pore-level filter
- [x] Report RQ1 (below; every table is in `results/phase1_summary.md`)
- [x] Calibrate the success criteria in section 3

**Results on leak-free cv5** (127 images; networks use our recipe with 3 seeds):

| Method | Dice | Pore F1, filtered | Porosity error (pp) | Params (M) | CPU ms, 1 thread | Training |
|---|---|---|---|---|---|---|
| FPN-R50 | **66.7** | 50.9 | 4.83 | 26.1 | 2,818 | 11.6 min, 12.0 Wh |
| DeepLabV3+-R50 | 65.4 | 45.5 | 4.87 | 26.7 | 3,242 | 13.2 min, 14.2 Wh |
| U-Net-R50 | 64.3 | 50.2 | 5.82 | 32.5 | 3,426 | 16.9 min, 15.7 Wh |
| MONAI U-Net | 58.8 | 40.0 | 6.56 | 1.62 | 364 | 2.9 min, 3.5 Wh |
| Adaptive + morphology | 48.0 | 28.5 | 11.33 | 0 | 1,904 | 6.7 min grid search |
| Watershed | 47.6 | 28.3 | 9.42 | 0 | 370 | 25.4 min grid search |
| Random forest | 41.3 | 25.1 | 13.84 | – | 6,596 (8 threads) | 0.7 min fit |
| Otsu | 29.9 | 19.4 | 48.97 | 0 | 8 | none |

**RQ1 answer: for the heavy models, protocol choices move the score more than the choice of architecture.** Mean Dice of the three heavy models at each step:

| Step | Mean Dice | Change |
|---|---|---|
| Paper's metric, split and recipe | 64.2 | |
| Same, scored at native resolution | 66.4 | +2.2 |
| Same, on leak-free cv5 | 60.3 | −6.1 |
| Our recipe, on leak-free cv5 | 65.5 | +5.2 |

The gap between those three architectures is 0.4 points under the paper's recipe and 2.4 under ours.

- **Recipe gain:** FPN-R50 +6.7 (95% interval +4.3 to +9.1), DeepLabV3+-R50 +4.9 (+1.6 to +8.0), U-Net-R50 +3.9 (+0.1 to +7.7). Only the first two are significant in the Holm-corrected Wilcoxon tests. The MONAI U-Net gains +2.1 (−0.4 to +4.7), also not significant.
- **Limits of that answer:** the gain is absent on series P (−3.8 to +1.7) and large on W, mo and plain. The recipe is a bundle (tiles, scale jitter, augmentation, normalization, loss, optimizer), and its parts have not been separated. The checkpoint choice is not what drives it *(A4)*.
- **The gain is expensive:** for FPN-R50, 17× the FLOPs, 16× the single-thread CPU time, 10× the training time and 8× the energy. This is why Phase 2 now sweeps input resolution.
- **Leakage:** the same 13 overlapping images score 71.4 with their partners in training and 62.3 without, a 9.1-point difference for the heavy models, against −0.6 on the 11 clean images. That raises the paper's 25-image test mean by about 4.6 points (66.4 vs 61.8). Of the 13.4-point raw gap between leaked and clean images, about 3.7 is because the leaked images are easier anyway. **The effect is not statistically established:** six images drive it (median +2.2, p = 0.13), and the MONAI U-Net shows none (+0.2).
- **Reproduction:** on the paper's split and metric we get FPN-R50 64.6 ± 2.5 (paper: 66.94), DeepLabV3+-R50 64.2 ± 1.4 (paper: 68.68) and the MONAI U-Net 54.6 ± 0.3, or 56.0 ± 3.4 with the cap at 150 (paper: 60.20). All are 2–6 points below the reported values. Test-based selection *(A3)* could explain this, but we did not test that.
- **Classical floor *(G2)*:** measured for the first time on this data. FPN-R50 beats the best classical methods by about 19 points (adaptive +18.8, interval +14.8 to +23.0; watershed +19.1, +13.9 to +24.7). Adaptive still prefers the widest blur (sigma 256–512), which is close to one threshold for the whole image, so local adaptivity adds little. Its 1.9 s reflects that slow blur and could be reduced. Widening the grids added only 1.6 points to adaptive and changed no watershed choice.
- **Pore-level metrics:** raw values mostly count specks. The MONAI U-Net predicts 1,586 pores per image on average, against about 14 true ones (raw pore F1 1.0). Removing small components raises pore F1 to 40–51 for the networks and leaves Dice unchanged. The result is then better than the paper recipe's unfiltered 24–41, although that recipe's predictions were not saved and could not be filtered. The filter also discards real pores: 27% of labeled pores are below 256 px and 48% below 1,024 px, so it should not be used as is for size distributions (Phase 4).
- **Small-model deficit depends on magnification:** FPN-R50 leads the MONAI U-Net by 18.7 points below ×2,000 (only 7 images), 11.8 at ×2,000–10,000, 5.6 at ×10,000–50,000 and 3.0 above. This is early support for RQ3's premise, though image content changes with magnification too. Phase 3 tests it directly.
- **Physical measures barely separate the heavy models:** FPN-R50 and U-Net-R50 are 2.4 Dice points apart, with porosity errors of 4.83 and 5.82 pp and PSD distances of 0.14 and 0.15 decades. This is an early sign for RQ4, and annotation noise has not been measured yet.
- **Generalization *(G8)*:** holding out a whole series costs 3.2–5.9 points (mean over series 61.8, 61.2, 58.4 and 55.6, for DeepLabV3+-R50, FPN-R50, U-Net-R50 and the MONAI U-Net). This uses one seed, and W has 13 images, so individual cells such as FPN-R50's 50.9 on W should not be over-read.
- **Measurement notes:** from about 00:25 to 01:35 on 2026-11-05, runs were about 35–90% slower per epoch. No sleep or restart occurred and the cause is unconfirmed (shadow-copy and Defender activity appear in the event log). Accuracy is unaffected, and paper-recipe training cost is taken from the later seeds 1 and 2 only.

*History:* a first attempt (2026-11-03) was cut short when the laptop slept at 00:22 and a Windows Update restart at 03:43 killed the jobs. Its runs lacked scale jitter, watershed and morphology, and shared the machine with other jobs. They are kept in `results/superseded/`, along with the narrow-grid classical runs, and are not used.

### Phase 2 — Lightweight model sweep · *G1, RQ2* · **done 2026-11-12**

**Design (fixed 2026-11-10, before any Phase 2 result).** 25 configurations, all trained with Phase 1's recipe (`src/train.py`) on cv5, all ImageNet-pretrained unless stated. Every configuration gets seed 0 on all 5 folds. Seeds 1 and 2 run only for 10 of them, chosen on seed-0 validation Dice, at least 3 of which have ≤ 1 M params. This was the user's choice to bring the queue from about 56 h to about 38 h. The other 15 have 5 runs each, so their intervals are wider. "Slim FPN" is smp's FPN with 64 pyramid and 32 segmentation channels. The models are in `src/models.py` and the queue in `scripts/phase2.sh`.

| Family | Candidates (params with decoder) |
|---|---|
| Width-scaled U-Net, from scratch (control knob) | The MONAI U-Net at base width 4 / 8 / 32 (0.10 / 0.41 / 6.50 M). Width 16 is Phase 1's MONAI U-Net (1.62 M) |
| Mobile CNN encoders + slim FPN (smp/timm `tu-`) | MobileNetV3-Small ×0.5 / ×0.75 / ×1.0 (0.40 / 0.71 / 1.07 M), TinyNet-D (0.95 M), MobileNetV3-L (3.15 M), EfficientNet-B0 (4.14 M), MobileOne-S0 (4.46 M, reparameterized before timing) |
| Mobile hybrid CNN-transformer encoders + slim FPN | MobileViT-XXS / XS / S (1.08 / 2.07 / 5.10 M), MobileViTv2-050 / 075 (1.26 / 2.64 M) |
| Purpose-built tiny segmenters | LR-ASPP MobileNetV3-L (torchvision), UNeXt (1.47 M), UNeXt-S (0.25 M), EGE-UNet (0.053 M) |
| Efficient transformer | SegFormer-B0 (3.71 M) |
| Decoder width and type, on MobileNetV3-L | Slim FPN (3.15 M), FPN 128/64 (3.52 M), smp's default FPN 256/128 (4.89 M), slim U-Net with decoder channels 64…8 (3.69 M) |
| Pretraining source, on EfficientNet-B0 + slim FPN | ImageNet, ImageNet → MicroNet (Stuckner et al., 2022), from scratch |

Changes from the first draft of this plan:
- **MobileNetV3-Small and TinyNet-D added:** none of the drafted candidates with a pretrained encoder is under 1 M parameters, so without them the 1 M target could only be tested with models trained from scratch.
- **The width-scaled U-Net is the MONAI U-Net itself,** so its width-16 point is Phase 1's baseline.
- **MALUNet dropped:** its repository has no license. EGE-UNet is its successor from the same authors.
- **EGE-UNet loss:** it is trained without its auxiliary deep-supervision losses, so every model has the same loss. Its mask-guided bridges are kept (`src/tiny_models.py`).

**Decoder width is its own sweep dimension.** With tiny encoders, smp's default decoders hold most of the parameters (MobileViT-XXS: 0.95 M encoder → 3.09 M with the default U-Net decoder, 1.08 M with a slim FPN).

**Selection rules, fixed in advance and using validation Dice only:**
- **Seed set:** the 10 models with the highest mean validation Dice at seed 0. If fewer than 3 of them have ≤ 1 M params, the best small models replace the lowest-ranked large ones (`results/phase2_seed_set.txt`).
- **Resolution shortlist:** the three Phase 2 models with the highest mean validation Dice, plus the best one with ≤ 1 M params if it is not among them.
- **Knee model for Phase 3:** among models meeting the params, CPU and training criteria (section 3), the one with the highest mean validation Dice. If none meets all three, the model with the highest validation Dice among those under 1 s on one CPU thread.

Test Dice is reported for every model but decides nothing.

**Input resolution is also a sweep dimension (added after Phase 1).** Shortlisted models also run at ½ and ¼ scale, with the same recipe otherwise. The downscaling is part of the model: it averages the input down, runs the network, and upsamples the logits back. Its cost is therefore measured, and loss and metrics stay at native resolution. Phase 1 shows that resolution dominates cost: FPN-R50 at 256×256 needs 16× less single-thread CPU time than at native resolution. It cannot show how much Dice resolution itself buys, because that comparison also changes the rest of the recipe. For a tiny model, a lower resolution may be the cheapest way to enlarge the effective receptive field, and it also prepares the scale-normalization work in Phase 3.

**Pore metrics:** every model reports pore F1 and count error raw and after the small-component filter. As in Phase 1, the minimum area for each fold is chosen on the other folds' test images (`src/pore_filter.py`), so Phase 2 models and Phase 1 references are filtered the same way and no image picks its own threshold.

**Costs:** CPU peak memory is now measured for every model, and the Phase 1 models are re-profiled with it.

**Early measurement (2026-11-03, 1280×896, laptop CPU with 16 threads):** params, FLOPs and CPU latency rank models differently. MobileViT-XXS + slim FPN has the fewest params (1.08 M) but takes 577 ms. MobileNetV3-L + slim FPN has the fewest FLOPs (14 G) and takes 218 ms. The plain MONAI U-Net (1.62 M, 26 GFLOPs) is fastest at 110 ms. This supports G1: all cost axes must be reported.

Output: Pareto front and "knee" model.

- [x] Queue (`scripts/phase2.sh`): 345 runs from 2026-11-10 22:18 to 2026-11-12 12:55, one job at a time, every run on AC power at start and end
- [x] Re-timing (`src/retime_models.py`, below), then the final tables
- [x] Report RQ2 (below; every table is in `results/phase2_summary.md`)

**Results on leak-free cv5** (our recipe; 15 runs for the 10 seeded models, the resolution variants and the Phase 1 references, 5 for the others; CPU time = one performance-core thread at 1280×896):

| Model | Params (M) | CPU ms | Dice | Δ vs FPN-R50 (95% interval) | Pore F1, filtered | Training |
|---|---|---|---|---|---|---|
| FPN-R50 (Phase 1) | 26.1 | 2,818 | 66.7 | – | 50.9 | 11.6 min, 12.0 Wh |
| MobileNetV3L-FPN256 | 4.89 | 948 | **68.9** | +2.1 (−0.3 to +4.5) | 51.7 | 7.0 min, 8.4 Wh |
| MobileNetV3L-FPN128 | 3.52 | 457 | 68.6 | +1.8 (−1.0 to +4.7) | 50.1 | 6.1 min, 6.9 Wh |
| MobileNetV3L-FPN128 @½ | 3.52 | 118 | 67.4 | +0.7 (−2.0 to +3.1) | 47.2 | 4.9 min, 1.8 Wh |
| MobileNetV3L-FPN128 @¼ | 3.52 | 38 | 65.8 | −0.9 (−3.7 to +1.7) | 41.0 | 4.9 min, 1.1 Wh |
| **TinyNetD-FPN** | **0.95** | **248** | **66.0** | −0.7 (−3.1 to +1.4) | 48.1 | 5.8 min, 5.5 Wh |
| TinyNetD-FPN @½ | 0.95 | 63 | 65.6 | −1.1 (−3.7 to +1.2) | 42.2 | 4.7 min, 1.4 Wh |
| MobileNetV3S075-FPN | 0.71 | 143 | 65.1 | −1.6 (−4.0 to +0.4) | 42.4 | 5.0 min, 2.4 Wh |
| MONAI-UNet-w8 (scratch) | 0.41 | 133 | 58.5 | −8.3 (−11.9 to −4.5) | 40.7 | 3.3 min, 2.8 Wh |
| EGE-UNet (scratch) | 0.053 | 242 | 53.5 | −13.3 (−17.3 to −9.3) | 31.6 | 10.0 min, 7.2 Wh |
| Adaptive threshold (best classical) | 0 | 1,904 | 48.0 | | 28.5 | |

**RQ2 answer: supported.** TinyNetD-FPN has 27× fewer parameters than FPN-R50 and runs 11× faster on one core, and the two are not significantly different (−0.7, interval −3.1 to +1.4). The interval exceeds ±2, so the write-up says "no significant difference", not "equivalent". It beats the best classical method by 18 points.

- **No light model differs significantly from FPN-R50** after Holm correction. The best ones are numerically ahead (+1.8 to +2.1), so the heavy encoder buys nothing on this data.
- **Pretraining matters, size does not.** Models trained from scratch plateau at 53–59 Dice from 0.05 to 6.5 M params (MONAI U-Net widths 4/8/16/32: 57.8 / 58.5 / 58.8 / 58.6). EfficientNet-B0 from scratch loses 4.5 points (−7.1 to −1.9) against ImageNet weights. MicroNet's microscopy pretraining adds 0.4 (not significant).
- **Input resolution is the cheapest knob.** Half resolution costs 0.4–1.2 Dice for 4× less CPU time, a quarter 2.6–4.8. The Dice-vs-CPU Pareto front is made of MobileNetV3-L + FPN at ¼, ½ and full resolution: MobileNetV3L-FPN128 @¼ scores 65.8 in 38 ms, 74× faster than FPN-R50.
- **Decoder width helps a little:** slim, 128 and 256-channel FPN on MobileNetV3-L give 67.1, 68.6 and 68.9. The slim U-Net decoder gives 68.1.
- **Training time has a floor.** No pretrained model trains in under 4 min, not even at ¼ resolution (4.7–5.9 min) where the network does ~14× less arithmetic. Time goes to data loading and per-layer overhead. Energy does fall: 1.0–1.4 Wh at ¼, against 12 Wh for FPN-R50. The "≤ 4 min" part of the training criterion is out of reach for any pretrained encoder in this pipeline; the energy part is met.
- **Cost axes disagree (G1):** MobileViT-XXS (1.08 M params, 16 GFLOPs) takes 1.19 s, MobileNetV3-L + FPN (3.15 M, 14 GFLOPs) 0.28 s, and EGE-UNet (0.05 M) is as slow as TinyNetD-FPN (0.95 M). Hybrid transformers and SegFormer-B0 bring no accuracy gain and are slow on CPU (MobileViT-S 2.5 s, SegFormer-B0 2.6 s).
- **One seed misleads:** at seed 0, MobileNetV3L-FPN128 led FPN-R50 by +3.2; with three seeds the lead is +1.8 and not significant.
- **Knee model:** the pre-registered rule selects MONAI-UNet-w8 (58.5 Dice), because only the scratch U-Nets and UNeXt-S train in ≤ 4 min. **Deviation (user decision, 2026-11-12):** Phase 3 uses TinyNetD-FPN, the ≤ 1 M model with the best validation Dice (68.0) among those meeting the Dice, params and CPU criteria. The rule's pick is reported alongside.
- **CPU timing (measurement note):** the laptop's Core Ultra 9 185H has performance, efficiency and low-power cores; a fixed convolution takes 2.5, 6 and 9.5 ms on them. Unpinned one-thread timings jumped up to 2.5× depending on where Windows placed the thread: the profile of 2026-11-10 had FPN-R50 at 7.3 s. One-thread runs are now pinned to the fastest core and every row is re-timed in 3 passes in different orders, keeping the median (`src/retime_models.py`; pinned passes agree within 4%, worst 26%). The Phase 1 numbers moved by at most 5% (FPN-R50 2,947 → 2,818 ms). All-core times stay noisy on this CPU (up to 3.7× between passes) and are secondary. Efficiency cores are ~2.4× slower than the reported times. The unpinned passes are in `results/superseded/timing_unpinned/`.
- **Training time (measurement note):** each model's first run in a queue process includes a one-time GPU warm-up (mostly cuDNN autotuning of new layer shapes), 0.5–2.5 min longer than its later runs. It inflates the mean training times above by 0.1–0.5 min. Without it, pretrained mobile models still need 4.4–6 min, so the floor stands. From Phase 3 on, training time is reported as the median over runs.

### Phase 3 — Pixel-size-aware tiny segmenter · *G3, RQ3* · **done 2026-11-13**

**Design (fixed 2026-11-12, before any Phase 3 result).** Student: TinyNetD-FPN. Heavy reference: FPN-R50. Same recipe as Phases 1–2 (`src/train.py`), cv5 with seeds 0–2, so the Phase 1–2 runs of both models are the baselines (the code path for plain models is unchanged). One change at a time.

**Data check that fixed the design** (labels of all 127 images, used only to choose the design, nothing tuned). Area-weighted pore diameter in pixels falls with the pixel size with a log-log slope of only −0.26 (r = −0.44; −0.20 to −0.32 within each fold's training images). A slope of −1 would mean pores of fixed physical size; instead the operator mostly zoomed until pores filled the frame. Consequences:
- Full normalization to one nm/px would *widen* the spread of pore sizes in pixels (standard deviation of log₁₀ size 0.36 → 0.56), so it is not run.
- Shrink-only bands narrow it slightly (to 0.31–0.34) while cutting the average CPU cost to 25–73% of full resolution. Their value is mainly cost: **at an equal CPU budget, does letting the databar's pixel size decide how far each image is shrunk beat shrinking every image equally?**

| Variant | Change | Params added | Runs |
|---|---|---|---|
| **A** `+band{T}` | Each image is shrunk by f = 2^round(log₂(nm/px ÷ T)), clipped to [¼, 1] (never enlarged), using the image's own pixel size. The network runs on the shrunk image and its logits are upsampled back, as in `Rescaled`, so loss and metrics stay at native resolution. Training batches are grouped by band; scale jitter is unchanged. T = 10, 20, 40 nm/px (average cost 0.59, 0.41 and 0.25 of full resolution; T = 40 costs the same as uniform ½) | 0 | TinyNetD: 3 × 15. FPN-R50: T* × 15 |
| **B** `+film` | FiLM: z = log₁₀(nm/px of the network's input) − 1, after scale jitter and banding; an MLP 1→16→2C with a zero-initialized last layer scales and shifts the C decoder channels before the segmentation head | 1,120 (TinyNetD), 4,384 (FPN-R50) | both × 15 |
| **C** `+kd` | Distillation: loss + BCE(student logits, teacher probabilities), weight 1. Teacher: MobileNetV3L-FPN256 (best Phase 2 validation Dice, 70.5), its seed-0 checkpoint for the same fold, so the teacher never saw the student's validation or test images | 0 | TinyNetD × 15 |
| **D** combined | TinyNetD-FPN + B and C if kept + the resolution policy below | | 15 |
| **E** deployment | INT8 post-training quantization + ONNX Runtime on CPU for D | | no training |

**Rules, using validation Dice only:**
- B and C are kept if their mean validation Dice is at least 0.5 above TinyNetD-FPN's (68.0).
- T* for FPN-R50 is the T with the best mean validation Dice on TinyNetD-FPN.
- Resolution policy for D: among native, uniform ½ (Phase 2) and the three bands, the cheapest (expected one-thread time over the images) whose mean validation Dice is within 0.5 of the best of them.
- **RQ3 counts as supported** if B, or A at T*, gains more on TinyNetD-FPN than on FPN-R50: the difference of the two paired per-image gains, with a 95% interval bootstrapped over zoom series. A is also judged on the Dice-vs-CPU curve against uniform downscaling.
- The cost of a banded model is the mean over test images of the one-thread time at each image's band (the `@0.5` and `@0.25` rows). Test Dice is reported for everything and decides nothing.

- [x] Code (2026-11-12): pixel size in the data pipeline (`src/data.py`), `ScaleBands`, `FiLMDecoder` and `+` modifiers (`src/models.py`), band-grouped batches and distillation (`src/train.py`), the selection rules (`src/select_phase3.py`), queue (`scripts/phase3.sh`); 44 tests pass; every variant smoke-tested for 2–3 epochs on the GPU
- [x] Queue (2026-11-12 22:59 – 2026-11-13 12:51, 13.9 h): all 120 runs. One run (band20, fold 1, seed 0) ended on battery after a 7-minute unplug; its accuracy counts, its training cost is excluded
- [x] Summary and RQ3 (`src/summarize_phase3.py` → `results/phase3_summary.md`; the queue's choices in `results/phase3_choices.json`), then E (`src/deploy_int8.py` → `results/deploy_int8.json`); 47 tests pass

**Results (2026-11-13).** Δ = paired per-image test difference to the plain model, 95% interval bootstrapped over zoom series; Holm-corrected p = 1 for every row. CPU = expected one-thread time per 1280×896 image, banded models averaged over each image's band. Training: median minutes / mean Wh. Test Dice decided nothing. Full tables: `results/phase3_summary.md`.

| Model | CPU ms | Test Dice | Val Dice | Δ test vs plain | Pore F1 filtered | Train min / Wh |
|---|---|---|---|---|---|---|
| TinyNetD-FPN | 248 | 66.0 | 68.0 | – | 48.1 | 5.5 / 5.5 |
| TinyNetD-FPN@0.5 (Phase 2) | 63 | 65.6 | 67.8 | −0.4 (−1.7 to +0.9) | 42.2 | 4.5 / 1.4 |
| +band10 | 149 | 66.2 | 67.8 | +0.2 (−1.6 to +1.9) | 41.0 | 5.4 / 4.0 |
| +band20 | 106 | 65.8 | 68.4 | −0.2 (−2.2 to +1.8) | 39.8 | 5.1 / 3.2 |
| +band40 | 67 | 66.3 | 68.6 | +0.3 (−1.9 to +2.5) | 37.2 | 4.8 / 2.0 |
| +film | 248 | 66.4 | 68.6 | +0.4 (−1.2 to +2.2) | 48.4 | 5.5 / 5.3 |
| +kd | 248 | 66.0 | 67.2 | +0.0 (−1.4 to +1.5) | 47.5 | 7.0 / 7.9 |
| **D** = +film+band40 | 67 | 64.6 | 69.5 | −1.4 (−4.0 to +0.9) | 37.0 | 5.4 / 2.0 |
| D, ONNX Runtime INT8 (E) | 43 | 64.4 | – | −0.2 vs D (−0.5 to +0.0) | – | – |
| FPN-R50 | 2,818 | 66.7 | 68.8 | – | 50.9 | 11.4 / 12.0 |
| FPN-R50+band40 | 716 | 67.0 | 68.6 | +0.2 (−2.6 to +2.9) | 43.0 | 7.0 / 6.4 |
| FPN-R50+film | 2,818 | 67.4 | 68.8 | +0.7 (−0.8 to +2.2) | 50.3 | 11.7 / 14.3 |

- **Choices**, applied inside the queue by `src/select_phase3.py`:
  - FiLM is kept (validation 68.57 ≥ 68.47); distillation is dropped (67.25).
  - T* = 40.
  - The resolution policy is band40, the best policy and also the cheapest within 0.5 of it.
  - So D = TinyNetD-FPN+film+band40.
- **No change measurably improves the tiny model.** Every interval includes 0.
  - D has the highest validation Dice (69.5) and the lowest test Dice (64.6, just under the 64.7 criterion; −1.4, not significant).
  - Checkpoint selection takes the best of 20 validation evaluations, which puts every model's validation Dice 1–2.5 points above its late-training validation Dice. The inflation is largest for the banded models (band40 2.4, D 2.5; plain 2.0; FPN-R50 1.1).
  - The 0.5-point keep and policy margins are smaller than this noise.
  - The rules were followed as fixed, and D is reported next to its parts. For later phases, selection margins must exceed the selection noise (about 2 points here).
- **Bands vs uniform scaling (A's equal-cost question).** band40 − uniform ½ at 67 vs 63 ms: +0.7 (−1.7 to +3.1). Using the databar to decide the shrink is not measurably better than shrinking every image by ½, which needs no metadata. This matches the data check: pore size in pixels barely depends on nm/px.
- **Lower resolution keeps Dice but loses small pores.**
  - With on average a quarter of the pixels, Dice holds (65.6–66.3 vs 66.0) and porosity error even falls (4.5 → 3.2–3.7 pp).
  - Filtered pore F1, however, drops from 48 to 37–42: small pores vanish. band40 shrinks 67% of the images by 4 and loses the most (37.2).
  - So Phase 4 must choose the resolution on pore-level and size-distribution metrics, not on Dice. (It chose native; see Phase 4.)
- **RQ3 not supported.**
  - Gain on TinyNetD-FPN minus gain on FPN-R50: FiLM −0.2 (−2.2 to +2.0), band40 +0.1 (−2.8 to +3.1).
  - By magnification, only below ×2,000 do both changes help both models, by 2–8 points. FPN-R50 leads the tiny model by 6.2 there, but there are only 7 images.
  - Once RQ2 holds, there is no tiny-vs-heavy gap left for metadata to close.
- **Distillation** from MobileNetV3L-FPN256 (test 68.9): no gain (66.0), and 27% more training time.
- **Training cost:** banding cuts training energy (5.5 → 2.0 Wh at band40), but the median time stays at 4.5–5.5 min. So the ≤ 4 min criterion still fails. The network's compute is not the floor: at ¼ scale the model still needs 4.7 min.
- **E: deployment** (`src/deploy_int8.py`; one thread pinned to one performance core; the whole pipeline, resampling included):
  - **ONNX Runtime fp32 alone** is 1.4–1.5× faster than PyTorch at full and ½ scale (163 vs 247 ms; 43 vs 62 ms). The masks are the same: the largest per-image Dice difference is 0.15 points, from GPU vs CPU arithmetic. D's expected time falls from 65 to 49 ms.
  - **INT8 of every layer breaks the model:** −24 Dice points on validation (−51 for uniform ½). In a trial timing it was also slower than ONNX fp32 (210 vs 183 ms at full scale): int8 depthwise kernels and the conversions around them cost more than they save.
  - **The sensitivity rule:** each conv group is quantized alone on fold-0 validation images and kept in INT8 if it costs ≤ 0.5 points. Squeeze-excitation, projection, decoder and head convs become INT8. The encoder's stem, depthwise and expansion convs stay fp32; these are the known weak spots of EfficientNet-style encoders under post-training quantization. The rule picked the same groups for both models.
  - **D in INT8:** 43 ms per image (−12% vs ONNX fp32, −34% vs PyTorch), test Dice −0.2 (−0.5 to +0.0), file size 3.67 → 2.18 MB. Uniform ½ in INT8: 38 ms, −0.5 (−1.1 to +0.1).
  - That is **65× less one-thread CPU time than FPN-R50 in PyTorch** (2,818 ms).
  - Full INT8 would need quantization-aware training, which was not done.
  - On this hybrid CPU, ONNX Runtime's default all-core thread pool is slower than one thread (D: 129–163 ms). One pinned thread is therefore the deployment setting.
- **CPU timing (measurement note):** `fastest_cpu()` picked a different performance core in different processes: 10 for the Phase 2 re-timing, 15 for the FPN-R50 ½ and ¼ rows, and 1 for E's first pass. CPUs 10 and 15 give the same times; CPU 1 (the sibling of CPU 0, which serves system interrupts) is about 35% slower. E was therefore re-timed on CPU 15 (`--cpu 15`; PyTorch 246.8 vs 247.5 ms in `resources.csv`). The CPU-1 pass is in `results/logs/deploy_int8.log`.

**Dropped:** the boundary-aware loss (generic, does not serve the minimal-resource claim; user decision 2026-11-12). The material and activation temperature hinted at by the file names (section 1.1) are not used as inputs until the authors confirm them.

### Phase 4 — Pore metrology and instances (≈ 1 week) · *G4, G5, RQ4* · **done 2026-11-13**

**Pre-registered rules (written 2026-11-13, before any Phase 4 result):**
- *Data:* the seed-0 checkpoint of each fold (the only seed with checkpoints for most models), re-run on each fold's validation and test images (`src/predict_probs.py`). Every post-processing choice uses validation images only.
- *Post-processing, identical for all models and for the labels:* resolvability floor (equivalent diameter ≥ 2 × max(pixel size, 1.0 nm), the S-4800's rated resolution), then a speck filter, then instance separation (distance-transform watershed, neck ratio 0.5). Per fold, the speck filter is the setting with the best pooled pore F1 (IoU > 0.5) on that fold's validation images, among: none, minimum area 16–1,024 px, minimum peak probability 0.6–0.99 (`src/phase4_filter.py`).
- *Deployment resolution* (Phase 3 left it open): among native, ½, ¼ and D (PyTorch fp32), keep those whose pooled validation pore F1 is within 2 points of the best and whose mean validation pore-size-distribution distance (local thickness, W1 in decades) is within 0.05 decades of the best. Then take the one with the lowest expected one-thread CPU time. The 2-point margin is Phase 3's selection noise.

- [x] Instance separation; pore counts and per-pore sizes; the fixed pixel-area speck filter replaced by a validation-chosen one (`src/pores.py`, `src/phase4_filter.py`)
- [x] Porosity and PSD agreement in physical units (Bland–Altman, PSD overlays) for heavy vs tiny vs random forest (`src/phase4_metrology.py`)
- [x] Resolution analysis: which pore classes each magnification can resolve
- [x] Size-based pore classification output (meso/macro per pore, with recall and precision per class)
- [x] Masks and probabilities of every validation and test image re-generated from the seed-0 checkpoints (`src/predict_probs.py`). They match the masks saved during training to within 0.002–0.009% of pixels (GPU arithmetic at p = 0.5); the random forest exactly. INT8 build of the chosen native model (`src/deploy_int8.py`). Queue `scripts/phase4.sh`, summary `src/summarize_phase4.py` → `results/phase4_summary.md`, figures `results/figures/phase4_*.png`; 56 tests pass

**Results (2026-11-13).** Seed-0 checkpoints, test images of all five folds, chosen filter. Intervals: 95% bootstrap over zoom series. Pore F1: pooled, pores matched at IoU > 0.5 after the split. PSD W1: distance of area-weighted local-thickness distributions in decades of diameter (0.30 = a uniform 2× size error). Full tables: `results/phase4_summary.md`.

| Model | CPU ms (1 thread) | Pore F1 | Porosity MAE (pp) | Porosity limits of agreement (pp) | PSD W1 | Meso recall | Macro recall |
|---|---|---|---|---|---|---|---|
| **Tiny (TinyNetD-FPN), native** | 248 | 51.2 | 4.96 | ±19.0 | 0.194 | 24% | 50% |
| Tiny, native, ONNX Runtime INT8 | 140 | 49.0 | 4.84 | ±18.6 | 0.188 | 26% | 47% |
| Tiny ½ | 63 | 46.8 | 3.69 | ±14.4 | 0.172 | 24% | 41% |
| Tiny ¼ | 24 | 40.9 | 4.27 | ±11.7 | 0.157 | 25% | 35% |
| D (+film+band40) | 67 | 39.3 | 3.88 | ±13.0 | 0.154 | 10% | 34% |
| D, INT8 | 43 | 40.0 | 3.76 | ±12.7 | 0.154 | 8% | 34% |
| FPN-R50 | 2,818 | 56.8 | 4.71 | ±16.6 | 0.162 | 33% | 55% |
| Random forest | 6,500 (8 threads) | 11.3 | 11.55 | ±33.2 | 0.497 | 20% | 36% |

- **Labels.**
  - The resolvability floor removes 39 specks of 1–3 px in 12 masks (1,766 → 1,727 components).
  - The split adds 36 pores in 23 images (1,754): the annotator mostly drew touching pores separately.
  - Labelled pore size follows pixels, not nanometres (Spearman ρ with log pixel size −0.27 in px, +0.64 in nm), so a pixel-based detection limit matches the labels.
  - Only 87 of the 1,754 labelled pores are mesopores, all at ≥ ×10k.
- **Speck filter.** The confidence filter (keep a component only if one pixel has p ≥ 0.9–0.99) replaces the area filter.
  - Validation chose it in every fold for every model (one fold of D INT8 excepted).
  - Test pore F1 gain over the validation-chosen area filter: FPN-R50 +11.9 (+8.4 to +15.7), Tiny +6.0 (+4.5 to +7.8); every model gains.
  - The gain comes from keeping mid-sized pores the area filter deletes. Recall of 100–1,000 px pores: FPN-R50 21% → 51%, Tiny ½ 6% → 16%.
  - Pores under 100 px (diameter < 11 px) are found by no model (≤ 3% recall with the filter, ≤ 7.5% without).
- **Deployment resolution (pre-registered rule): native.**
  - Validation pore F1: native 51.7, ½ 47.8, D 44.9, ¼ 40.0. Only native is within 2 points of the best, and its PSD distance (0.164) is within 0.05 decades of the best (D, 0.137).
  - On test, native − ½ = +4.4 (+1.5 to +6.8) and native − D = +11.8 (+6.5 to +16.8). Downscaling keeps Dice (Phase 3) but loses individual pores, as Phase 3's pore-F1 column hinted.
  - The native model in INT8 ONNX Runtime keeps the same layers in fp32 as D (the sensitivity rule picked the same groups).
    - Time: 140 ms per image on one pinned performance core, vs 240 ms in PyTorch and 161 ms in ONNX fp32.
    - File: 3.67 → 2.17 MB.
    - Accuracy: test Dice 64.4 → 64.9, but pore F1 −2.1 (−0.0 to +4.0).
    - That is 1/20 of FPN-R50's one-thread time, not the 1/65 of D.
- **RQ4 (Tiny vs FPN-R50, 0.7 Dice points apart and not significantly different).**
  - Porosity: no difference (|error| −0.24 pp, −1.16 to +0.84). The two models agree with each other (±14.0 pp) more closely than either agrees with the labels (±16.6, ±19.0).
  - Size distributions: FPN-R50 is closer to the labels by 0.025 decades (−0.043 to −0.010; Holm p = 0.041), a 6% size scale, small against the 0.16–0.19 decades between either model and the labels.
  - Individual pores: FPN-R50 finds them better, by +5.7 pore-F1 points (+2.5 to +8.9). The gap holds across seeds (unfiltered pore F1 34.1–34.6 for Tiny vs 39.8–40.5 for FPN-R50 over seeds 0–2), so it is not a seed-0 effect; seed 0 is, however, the tiny model's weakest seed on Dice (64.4 vs 67.7 and 66.2).
  - **So a Dice tie does carry over to porosity and size distributions, but hides a pore-detection gap.** The annotation-noise ceiling of the hypothesis is not measured (no re-labelling, section 8 item 4).
- **Resolution trade-off.** The downscaled models have *lower* porosity error and PSD distance than native (D: −1.07 pp, −0.039 decades; not significant after Holm), because they produce fewer false small pores. For porosity and size distributions alone, ½ or D at a quarter of the cost would serve. For pore counts and detection, native is needed.
- **What can be resolved.**
  - Micropores (< 2 nm) are below the floor in every image: the best floor is 2 nm (1 nm rated resolution, sampled twice).
  - Mesopores (2–50 nm) need ≥ ×10k at native resolution, matching where the labelled mesopores are. At ×2k–10k only 30 of 44 images could show them, and none has a labelled one.
  - D's shrinking removes the mesopore floor from 20 of the 48 images at ×10k–50k, and its meso recall drops to 10% (native 24%, FPN-R50 33%).
- **Random forest:** 40 pore-F1 points below the tiny model (11.3, with 72 predicted pores per image against 14 labelled), porosity error 2.3× larger, PSD distance 2.6× larger, and 46× slower even on 8 threads.

### Phase 5 — Annotation efficiency (≈ 1–2 weeks) · *G6, G7, RQ5* · **done 2026-11-15**

**Pre-registered rules (written 2026-11-13, before any Phase 5 run):**
- *Models:* TinyNetD-FPN native, the headline model, at 5, 10, 20, 40 and all training images (75–77 per fold). FPN-R50 at 5, 10, 20 and all, to see whether the tiny model falls further behind when labels are scarce (user decision 2026-11-13).
- *Subsets* (`src/learning_curve.py`): 3 draws per fold and size. A draw orders the fold's training images by whole zoom series (`splits/groups.json`) in random order, with the images of a series in random order, and takes the first n. So the subsets of a draw are nested, an annotator's series stay together, and both models get the same subsets. Draw d trains with seed d. "All" is Phase 2's run with seed d, repeated so that both read-outs exist.
- *Training:* Phase 1's recipe with the same number of steps as the full set (each epoch is 4 × the fold's full training-set size in tiles, spread evenly over the subset), so a small set is not also trained for less.
- *Two read-outs per run:*
  - **Labels-only (primary):** the final weights (epoch 100), with Phase 4's speck filter for that model and fold (chosen there with the full-label model on that fold's validation images). The model uses no labels beyond its n images. A 25-image validation set beside a 5-image training set is not realistic, and selecting on it flatters small sets (Oliver et al., NeurIPS 2018).
  - **+Validation (secondary):** the weights with the best validation Dice and a speck filter chosen on that run's validation images, as in Phases 1–4.
- *Test metrics:* Dice (mean per image, mask p > 0.5), pore F1 (Phase 4's pooled, filtered instances) and porosity error (filtered mask). Per-image values are averaged over the 3 draws. Intervals: 95% bootstrap over zoom series.
- *RQ5 decision:* the smallest n whose labels-only Dice deficit to "all" has an upper interval bound below 3 points. RQ5 is supported if that n ≤ 20, partly supported if it is 40, and not supported otherwise.
- *Tiny vs FPN-R50:* FPN-R50 − Tiny gaps in Dice and pore F1 at each shared size. The lightweight claim gets a label-scarcity caveat if, at some n ≤ 20, the Dice gap exceeds the gap at "all" by ≥ 3 points with an interval that excludes 0.
- *Labelling cost:* the authors' 45 min per image, converted to annotator hours.

- [x] Code (2026-11-13): subset runner with both read-outs (`src/learning_curve.py`), fixed-length epochs (`src/data.py`), subset option in `src/train.py`, summary (`src/summarize_phase5.py`); 61 tests pass; runner and summary tested end to end on 2-epoch runs
- [x] Queue (`scripts/phase5.sh`): all 135 runs, 2026-11-14 03:56 – 2026-11-15 01:36 (the queue waited on battery from 22:56 until the laptop was plugged in): TinyNetD-FPN 10.3 h, FPN-R50 11.3 h. Every run was on AC power at start and end
- [x] Summary and RQ5 (`src/summarize_phase5.py` → `results/phase5_summary.md`; scores cached in `results/phase5_scores.json`; figure `results/figures/phase5_learning_curves.png`). The split of the validation read-out's pore-F1 change into weights and filter was added after the results (exploratory)
- Optional: sparse labels or SAM/µSAM-assisted label drafting, timing annotation per image. **Not done** (needs the user's labelling time, like re-labelling).
- Optional: re-label 10–15 test images to estimate the annotation-noise ceiling. **Skipped (user decision 2026-11-14):** the single-annotator labels and the unmeasured noise ceiling go into the paper's limitations, and RQ4 stays partly supported.

**Results (2026-11-15).** Test images of all five folds, 3 draws per size, per image the mean over the draws; labels-only read-out unless stated. Intervals: 95% bootstrap over zoom series. Annotator hours at the authors' 45 min per image. Full tables: `results/phase5_summary.md`.

| Training images (annotator hours) | Tiny Dice | Tiny Dice deficit to all | Tiny pore F1 | Tiny porosity MAE (pp) | FPN-R50 Dice | FPN-R50 pore F1 |
|---|---|---|---|---|---|---|
| 5 (4 h) | 51.8 | 14.4 (11.5 to 17.2) | 35.9 | 8.01 | 50.1 | 41.1 |
| 10 (8 h) | 54.2 | 11.9 (8.8 to 15.4) | 43.3 | 7.30 | 54.4 | 48.7 |
| 20 (15 h) | 56.6 | 9.5 (6.2 to 13.2) | 45.7 | 6.71 | 57.6 | 51.9 |
| 40 (30 h) | 61.7 | 4.4 (2.5 to 6.6) | 49.6 | 5.40 | — | — |
| All, 75–77 (57 h) | 66.1 | — | 52.4 | 4.64 | 67.3 | 58.1 |

- **RQ5: not supported.** No subset comes within 3 Dice points of the full set. With 40 images (30 annotator hours) the tiny model is still 4.4 points short (2.5 to 6.6). The curve has not levelled off: from 10 images on, each doubling adds 2.4–5.1 Dice points (10→20 +2.4, 20→40 +5.1, 40→76 +4.4), so more labels would very likely still help. On this dataset, labels limit accuracy more than model size does.
- **Tiny vs FPN-R50 at every label budget.**
  - Dice is equal at every size: FPN-R50 − Tiny is between −1.7 and +1.2 points, and every interval includes 0.
  - The pore-F1 gap is a steady 5–6 points (+5.1, +5.3, +6.3 and +5.7 at 5, 10, 20 and all images).
  - **No label-scarcity caveat** under the pre-registered rule: the tiny model does not fall further behind when labels are scarce (Dice gap change vs all: −2.9, −1.0, −0.2 at 5, 10, 20 images).
  - With 5 images, the tiny model's Dice barely varies between draws (51.7–51.8); FPN-R50's ranges from 48.0 to 53.3.
- **Porosity:** the tiny model's error falls from 8.0 pp (5 images) to 4.6 pp (all), matching FPN-R50 at every size (7.5 → 4.5).
- **The validation set buys little, and selecting on it costs pores.**
  - Dice: the +validation read-out gains up to 2.5 points at 5–10 images (Tiny +1.4 and +2.5; FPN-R50 +2.7 and +0.8) and about 0 from 20 images on.
  - Pore F1 is *lower* with the validation read-out for the tiny model at 10–76 images (−1.1 to −5.9).
  - Exploratory split, added after the results: the loss comes from the weights, not the filter. Choosing the checkpoint by validation Dice picks early epochs (median 35 with 5–10 images, against 70 with all), which find fewer pores. For example, the tiny model with 20 images drops from 45.7 (final weights) to 39.2 (best-validation weights, same filter), and a validation-chosen filter recovers only 0.6.
  - Practical rule: train to the end, and spend labels on training images rather than on a validation set.
- **Cost:** every run has the same number of steps, so cost does not depend on subset size. Medians per run: tiny 7.9 min and 5.4 Wh, FPN-R50 11.0 min and 15.1 Wh. The tiny runs were slower than in Phase 2 (5.5 min) at identical settings, even with all images. The tiny model is limited by CPU data loading, so this reflects a busier or throttled CPU; FPN-R50's times match Phase 1. Phase 2's timings remain the cost reference.

### Phase 6 — Write-up and release (≈ 2 weeks)
Started 2026-11-16 (user go). Order: failure analysis, paper figures, paper draft (Markdown, venue-neutral), release preparation.

- [x] Failure analysis (2026-11-16; `src/failure_analysis.py` → `results/failure_analysis.md`, `results/failure_analysis.csv`, `results/figures/phase6_failures.png`; judgements in `data/failure_causes.csv`). Descriptive: TinyNetD-FPN and FPN-R50, seed-0 checkpoints, all 127 images as test images. The cause categories were named after looking at the 20 worst images.
  - **Both models fail on the same images:** per-image Dice correlates at Spearman ρ = 0.90, and 16 of each model's 20 worst images are shared.
  - **Low per-image Dice is mostly about sparse labels:** Dice tracks the labelled pore fraction (ρ = 0.58) more than magnification (ρ = 0.34).
  - **FPN-R50's per-image Dice lead sits in sparse and low-magnification images:** +6.0 points where pores cover < 4% of the image, +8.6 below ×2k and +4.6 at ×2k–10k. It is ≈ 0 from ×10k and for images with ≥ 4% pores. This matches Phase 4: the tiny model misses small pores.
  - **63% of wrong pixels are predicted pores that are not labelled** (both models). The 20 worst images hold only 21–23% of the wrong pixels.
  - **Causes of the 20 worst:**
    - dark background between particles or out-of-focus regions marked as pores (5);
    - large pores whose floor shows debris, missed because they are not dark (3);
    - shallow or grey-floored pores missed (3);
    - sparse tiny pores (3);
    - pore-like openings missing from the labels (2);
    - rough texture (2);
    - two blurred images at ×600,000 (410W, 411W) where neither model marks anything.
  - **For the paper:** both models rely on darkness. Dark non-pore regions and bright-floored pores are the main shared errors, which matches Phase 5's finding that labels limit accuracy more than model size does. Two causes point at the labels (the convention that space between particles is not pore, and unlabelled pores): questions for the professor (section 8 item 2).
- [x] Paper figures (2026-11-16; `src/paper_figures.py`): `results/figures/paper_pareto.png` (test Dice against parameters and one-thread CPU time for every model, the lower-resolution variants, the classical methods and the INT8 build, with the Pareto fronts) and `results/figures/paper_protocol.png` (leaked vs clean test images on the paper's split; the paper's recipe vs ours on cv5). With `phase4_psd.png`, `phase4_porosity_bland_altman.png`, `phase5_learning_curves.png` and `phase6_failures.png`, this is the full figure set.
- [x] Paper draft (2026-11-16; user request: written like the baseline IEEE Access paper): `paper/main.tex` (IEEEtran journal format with the baseline's section layout, from Introduction and Related Works to Key Research Challenges, Experiments and Discussion, Conclusion and Appendices), `paper/references.bib` (55 entries), `paper/tables/sweep.tex` (generated by `src/paper_tables.py`), figures copied by `scripts/build_paper.sh`, and `paper_overleaf.zip` for upload (git-ignored). New figures: `paper_dataset.png` and `paper_overlap.png` (`src/paper_figures.py`). Uses the proposed central claim of section 8 item 6, which still needs the user's approval. No LaTeX engine on the laptop, so it has not been compiled. Static checks pass: ASCII only, balanced environments and braces, every citation and reference resolved, every figure present. Before submission: author names and affiliations, data-availability statement, AI-use disclosure under IEEE policy, verify every reference against the publisher's record, move into the official IEEE Access template
- [ ] Release preparation: code, split files, `metadata.csv`, and the protocol as a reusable benchmark.
- Present A1–A8 as a factual "re-evaluation under a corrected protocol" section with evidence, not as a critique. The authors' open, MIT-licensed code is what made the check possible.
- Candidate venues: *Micron*, *Ultramicroscopy*, *Materials Characterization*, *Computational Materials Science*, *IEEE Access*, or the CVPR CV4MS workshop.

**Total: about 10–12 weeks part-time.** Phases 4 and 5 can overlap with Phase 3.

**Planned paper outline**

| Section | Content | Gaps |
|---|---|---|
| Introduction | Resource-aware pore metrology; contributions | — |
| Dataset & protocol | Audit, calibration (nm/px), corrected protocol | A1–A8, G8 |
| Baselines | Classical floor + heavy models re-evaluated | G2, RQ1 |
| Lightweight study | Pareto front, knee model | G1, RQ2 |
| Method | Scale normalization / conditioning, distillation, quantization | G3, RQ3 |
| Metrology | Porosity, PSD in µm, resolvable pore classes, instances | G4, G5, RQ4 |
| Label efficiency | Learning curves, noise ceiling | G6, G7, RQ5 |

---

## 6. Compute budget and environment
- **Hardware:** RTX 4070 Laptop (8 GB VRAM). Python 3.13, PyTorch 2.12 + CUDA 12.6 installed.
- **Per run (measured in Phase 1):** about 3 min for a 1.6 M-param model, 12–17 min for heavy baselines. Full sweep ≈ 5 folds × 3 seeds × ~20 configurations ≈ 25–40 GPU-hours.
- **Environment:** `.venv` in the project root, created with `--system-site-packages` so it reuses the system PyTorch. Added: `segmentation-models-pytorch` 0.6.0, `timm`, `scikit-image`, `nvidia-ml-py` (energy), MONAI (only for the cross-check and for reproducing the paper's U-Net and loss). Augmentation is our own code; FLOPs use torch's built-in counter. `onnxruntime` 1.26 and `onnx` 1.21 (Phase 3 E) come from the user site-packages.
- Plain PyTorch loop + CSV/JSON results; no W&B/MLflow requirement. Each result JSON stores its full config and a code fingerprint (`src/provenance.py`), so no separate config files are needed. The baseline repo's pinned requirements (e.g. `segmentation-models-pytorch==0.3.3`, `mlflow==2.4`) are not used.

**Layout**
```
src/        data.py  metadata.py  splits.py  metrics.py  resources.py  provenance.py  models.py  tiny_models.py
            train.py  reproduce_paper.py  classical.py  profile_models.py  retime_models.py  pore_filter.py  keep_awake.py  select_phase3.py
            deploy_int8.py  pores.py  predict_probs.py  phase4_filter.py  phase4_metrology.py  learning_curve.py
            failure_analysis.py  paper_figures.py  paper_tables.py
            summarize.py (Phase 1)  summarize_phase2.py  summarize_phase3.py  summarize_phase4.py  summarize_phase5.py
scripts/    phase1.sh  phase1_followup.sh  phase2.sh  phase3.sh  phase4.sh  phase5.sh  (queues)  build_paper.sh  check_unet_epoch_cap.py
tests/      test_metrics.py  test_classical_and_data.py  test_summarize.py  test_pore_filter.py  test_models.py  test_deploy.py
            test_pores.py  test_phase4.py  test_phase5.py  test_phase6.py
data/       metadata.csv  overlap_pairs.csv          (generated)   failure_causes.csv (judged by eye, Phase 6)
splits/     cv5.json  loso.json  paper_seed42.json  groups.json
paper/      main.tex  references.bib  tables/sweep.tex  figures/   (manuscript; scripts/build_paper.sh)
results/    per-run JSON, predictions, summary tables  (superseded/ holds runs not used)
```

---

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Small test folds → noisy rankings | Grouped 5-fold CV × 3 seeds, paired tests, confidence intervals |
| Label noise (missed pores) caps Dice and blurs differences | Pore-level and physical metrics; optional clean re-labeled subset |
| 2,000× scale range makes full scale normalization impractical | Bounded resampling or scale bands; metadata conditioning (FiLM) as the alternative; compare both |
| Series meaning unknown (material vs session) | Splits already rely on measured overlap, not on the series meaning; confirm with the user for the write-up |
| Scale normalization brings no gain | Report it honestly as a negative result. G1 + G2 (Pareto front vs classical floor) remain a complete contribution |
| Tiny model clearly worse than heavy ones | Distillation and scale normalization are the recovery levers. The Pareto front itself is still informative |
| Long runs interrupted by sleep, updates or a shutdown | `src.keep_awake` blocks idle sleep (not lid close). Queues skip finished runs, so an interruption costs at most the run in progress |

---

## 8. Open items needing input from the user
1. **References / strategy notes** ("Pasted text #1") have not arrived yet, and the shared claude.ai link can't be read from here. Paste the text to fold it into sections 2–5.
2. **Series meaning:** partly resolved (section 1.1). `W` = walnut and `P` = peach are well supported, and the hundreds digit is probably the activation temperature. `mo` and the unsuffixed images (Rudraksha? corncob? one or two materials?) need confirmation. **2026-11-16:** the dataset is the user's own, obtained from their university professor, so the user asks the professor directly (no email to the authors). The same questions cover whether the images may be released, and who labelled them and how. The failure analysis (Phase 6) adds two labelling questions: was the dark space between particles left unlabelled on purpose (the models' largest error), and were all visible pores labelled or only clear ones (mo7 and mo35 have pore-like openings without labels)?
3. **Deployment target (needed before Phase 2):** laptop CPU only, or a smaller device (e.g. Raspberry Pi)? Section 3 assumes a laptop CPU on one thread.
4. **Re-labeling:** resolved 2026-11-14, skipped for now (Phase 5). G7 becomes a stated limitation and can be revisited before submission.
5. **SEM access:** is new imaging possible (e.g. other materials, or the same samples at fixed magnification)?
6. **Central claim after Phases 3–4 (needed before the write-up):** the claim at the top says the < 1 M model *uses free SEM magnification metadata*, but Phase 3 found that metadata adds nothing measurable (RQ3 not supported), while the tiny model matches FPN-R50 without it. Phase 4's pre-registered rule then settled the headline model: **TinyNetD-FPN at native resolution**, because ½, ¼ and D lose 4–12 points of pore F1. Proposed revision, updated with Phase 4: *"A < 1 M-parameter model matches a 26 M-parameter model on pixel accuracy, porosity and pore-size distributions under a leak-free protocol, at 1/20 of the one-thread CPU time (140 ms per 1280×896 image with INT8 ONNX Runtime) and under half the training energy. It detects individual pores less well (pore F1 51 vs 57). Shrinking images to a quarter of the cost keeps porosity and size distributions but loses pores; magnification metadata and distillation do not help."* The metadata and downscaling results become reported findings, and the 1/65 figure belongs to D, which is not the headline model. **Phase 5 adds** that the Dice tie holds at every label budget from 5 to 76 images, while accuracy is still rising at 76, so labels limit accuracy more than model size does. Proposed extra sentence: *"The tie holds at every label budget from 5 to 76 labelled images; accuracy is limited by labels, not model capacity."*

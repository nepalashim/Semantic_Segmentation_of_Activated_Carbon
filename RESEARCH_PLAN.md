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
| Series | `P` (33), `W` (13), `mo` (35), unsuffixed (47). Probably material/session groups; **meaning to be confirmed by the user** |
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
| **G7. Label reliability** | Single annotator, no agreement measured, some pores unlabeled | Optional re-labeling of 10–15 images to estimate the noise ceiling | Optional |
| **G8. Generalization** | Random split mixes materials and sessions | Grouped CV and leave-one-series-out evaluation | Comes free with the protocol |
| *New materials* | Paper's first future-work item | Out of scope unless SEM access is available | — |

---

## 3. Research questions

| # | Question | Gaps | Hypothesis |
|---|---|---|---|
| **RQ1** | How much of the baseline's performance comes from the model, and how much from the protocol? | A1–A8 | Full-resolution tiles + augmentation improve the paper's heavy baselines by more than the gaps between their architectures. **Supported for the heavy models (Phase 1)** |
| **RQ2** | How small can a model be before pore-measurement quality drops, and does it beat classical tools? | G1, G2 | A < 1 M-param model stays within 2–3 Dice points of the best heavy model and clearly beats the best classical method (Dice 48). The accuracy–size curve has a clear "knee" |
| **RQ3** *(core novelty)* | Can free SEM metadata replace model capacity? | G3 | Physical-scale normalization lets a tiny model match a large one, and helps small models more than large ones |
| **RQ4** | Do Dice differences matter for physical measurement? | G4, G5 | Models 2–3 Dice points apart give porosity and pore-size-distribution errors within annotation noise |
| **RQ5** | How much annotation is needed? | G6, G7 | 20–30 labeled images get within ~3 Dice points of the full set |

**Success criteria (calibrated 2026-11-05 against Phase 1, leak-free cv5):**

| Criterion | Target | Phase 1 reference |
|---|---|---|
| Dice | **≥ 64.7** (97% of FPN-R50's 66.7) | DeepLabV3+-R50 65.4, U-Net-R50 64.3, MONAI U-Net 58.8, best classical 48.0 |
| Parameters | **≤ 1 M** | FPN-R50 26.1 M, MONAI U-Net 1.62 M |
| CPU latency | **< 1 s per 1280×896 image on one thread** | FPN-R50 2.9 s (0.7 s on 16 threads), MONAI U-Net 0.37 s |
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

**Resource metrics** *(G1)*: params; GFLOPs at 1280×896; model size (fp32 and INT8); GPU and CPU latency (1 and N threads); peak memory; training wall-clock and energy (Wh); number of labeled images. Phase 1 measures GPU peak memory and fp32 size follows from params. CPU peak memory is added with the Phase 2 sweep and re-measured for the heavy baselines; INT8 comes with Phase 3.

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
| FPN-R50 | **66.7** | 50.9 | 4.83 | 26.1 | 2,947 | 11.6 min, 12.0 Wh |
| DeepLabV3+-R50 | 65.4 | 45.5 | 4.87 | 26.7 | 3,411 | 13.2 min, 14.2 Wh |
| U-Net-R50 | 64.3 | 50.2 | 5.82 | 32.5 | 3,616 | 16.9 min, 15.7 Wh |
| MONAI U-Net | 58.8 | 40.0 | 6.56 | 1.62 | 373 | 2.9 min, 3.5 Wh |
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
- **The gain is expensive:** for FPN-R50, 17× the FLOPs, 16.5× the single-thread CPU time, 10× the training time and 8× the energy. This is why Phase 2 now sweeps input resolution.
- **Leakage:** the same 13 overlapping images score 71.4 with their partners in training and 62.3 without, a 9.1-point difference for the heavy models, against −0.6 on the 11 clean images. That raises the paper's 25-image test mean by about 4.6 points (66.4 vs 61.8). Of the 13.4-point raw gap between leaked and clean images, about 3.7 is because the leaked images are easier anyway. **The effect is not statistically established:** six images drive it (median +2.2, p = 0.13), and the MONAI U-Net shows none (+0.2).
- **Reproduction:** on the paper's split and metric we get FPN-R50 64.6 ± 2.5 (paper: 66.94), DeepLabV3+-R50 64.2 ± 1.4 (paper: 68.68) and the MONAI U-Net 54.6 ± 0.3, or 56.0 ± 3.4 with the cap at 150 (paper: 60.20). All are 2–6 points below the reported values. Test-based selection *(A3)* could explain this, but we did not test that.
- **Classical floor *(G2)*:** measured for the first time on this data. FPN-R50 beats the best classical methods by about 19 points (adaptive +18.8, interval +14.8 to +23.0; watershed +19.1, +13.9 to +24.7). Adaptive still prefers the widest blur (sigma 256–512), which is close to one threshold for the whole image, so local adaptivity adds little. Its 1.9 s reflects that slow blur and could be reduced. Widening the grids added only 1.6 points to adaptive and changed no watershed choice.
- **Pore-level metrics:** raw values mostly count specks. The MONAI U-Net predicts 1,586 pores per image on average, against about 14 true ones (raw pore F1 1.0). Removing small components raises pore F1 to 40–51 for the networks and leaves Dice unchanged. The result is then better than the paper recipe's unfiltered 24–41, although that recipe's predictions were not saved and could not be filtered. The filter also discards real pores: 27% of labeled pores are below 256 px and 48% below 1,024 px, so it should not be used as is for size distributions (Phase 4).
- **Small-model deficit depends on magnification:** FPN-R50 leads the MONAI U-Net by 18.7 points below ×2,000 (only 7 images), 11.8 at ×2,000–10,000, 5.6 at ×10,000–50,000 and 3.0 above. This is early support for RQ3's premise, though image content changes with magnification too. Phase 3 tests it directly.
- **Physical measures barely separate the heavy models:** FPN-R50 and U-Net-R50 are 2.4 Dice points apart, with porosity errors of 4.83 and 5.82 pp and PSD distances of 0.14 and 0.15 decades. This is an early sign for RQ4, and annotation noise has not been measured yet.
- **Generalization *(G8)*:** holding out a whole series costs 3.2–5.9 points (mean over series 61.8, 61.2, 58.4 and 55.6, for DeepLabV3+-R50, FPN-R50, U-Net-R50 and the MONAI U-Net). This uses one seed, and W has 13 images, so individual cells such as FPN-R50's 50.9 on W should not be over-read.
- **Measurement notes:** from about 00:25 to 01:35 on 2026-11-05, runs were about 35–90% slower per epoch. No sleep or restart occurred and the cause is unconfirmed (shadow-copy and Defender activity appear in the event log). Accuracy is unaffected, and paper-recipe training cost is taken from the later seeds 1 and 2 only.

*History:* a first attempt (2026-11-03) was cut short when the laptop slept at 00:22 and a Windows Update restart at 03:43 killed the jobs. Its runs lacked scale jitter, watershed and morphology, and shared the machine with other jobs. They are kept in `results/superseded/`, along with the narrow-grid classical runs, and are not used.

### Phase 2 — Lightweight model sweep (≈ 2 weeks) · *G1, RQ2*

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

**Input resolution is also a sweep dimension (added after Phase 1).** Shortlisted models also run at ½ and ¼ scale, with the same recipe otherwise. The downscaling is part of the model: it averages the input down, runs the network, and upsamples the logits back. Its cost is therefore measured, and loss and metrics stay at native resolution. Phase 1 shows that resolution dominates cost: FPN-R50 at 256×256 needs 16.5× less single-thread CPU time than at native resolution. It cannot show how much Dice resolution itself buys, because that comparison also changes the rest of the recipe. For a tiny model, a lower resolution may be the cheapest way to enlarge the effective receptive field, and it also prepares the scale-normalization work in Phase 3.

**Pore metrics:** every model reports pore F1 and count error raw and after the small-component filter. As in Phase 1, the minimum area for each fold is chosen on the other folds' test images (`src/pore_filter.py`), so Phase 2 models and Phase 1 references are filtered the same way and no image picks its own threshold.

**Costs:** CPU peak memory is now measured for every model, and the Phase 1 models are re-profiled with it.

**Early measurement (2026-11-03, 1280×896, laptop CPU with 16 threads):** params, FLOPs and CPU latency rank models differently. MobileViT-XXS + slim FPN has the fewest params (1.08 M) but takes 577 ms. MobileNetV3-L + slim FPN has the fewest FLOPs (14 G) and takes 218 ms. The plain MONAI U-Net (1.62 M, 26 GFLOPs) is fastest at 110 ms. This supports G1: all cost axes must be reported.

Output: Pareto front and "knee" model.

### Phase 3 — Scale-aware tiny segmenter (≈ 2–3 weeks) · *G3, RQ3*
Applied to the knee model (and one heavy model, to test whether the gain is larger for small models), one ablation at a time:
1. **Physical-scale normalization:** resample toward a canonical nm/px → predict → map back. With a 2,000× range, full normalization would mean extreme resampling, so use a bounded factor (e.g. ≤ 4×) or a few canonical scale bands. Fair alternative: multi-scale augmentation without metadata.
2. **Metadata conditioning:** log(nm/px) via FiLM layers (near-zero params).
3. **Boundary-aware supervision:** auxiliary edge head or boundary loss (pores have bright secondary-electron rims).
4. **Knowledge distillation** from the best heavy model into the tiny student (heavy compute once, at training time only).
5. **Deployment compression:** INT8 post-training quantization + ONNX Runtime on CPU.

### Phase 4 — Pore metrology and instances (≈ 1 week) · *G4, G5, RQ4*
- Instance separation post-processing; pore counts and per-pore sizes. Replace the fixed pixel-area speck filter from Phase 1, which also removes real small pores, with one that is justified physically or learned.
- Porosity and PSD agreement in µm (Bland–Altman, PSD overlays) for heavy vs tiny vs random forest.
- Resolution analysis: which pore size classes are measurable at each magnification (mesopores only at high magnification; micropores at or below instrument resolution).
- Size-based pore classification output.

### Phase 5 — Annotation efficiency (≈ 1–2 weeks) · *G6, G7, RQ5*
- Learning curves: 5 / 10 / 20 / 40 / all training images (grouped, repeated draws).
- Optional: sparse labels or SAM/µSAM-assisted label drafting, timing annotation per image.
- Optional: re-label 10–15 test images to estimate the annotation-noise ceiling.

### Phase 6 — Write-up and release (≈ 2 weeks)
- Failure analysis: impurities, cracks, charging, very sparse images.
- Release code, split files, `metadata.csv`, and the protocol as a reusable benchmark.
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
- **Environment:** `.venv` in the project root, created with `--system-site-packages` so it reuses the system PyTorch. Added: `segmentation-models-pytorch` 0.6.0, `timm`, `scikit-image`, `nvidia-ml-py` (energy), MONAI (only for the cross-check and for reproducing the paper's U-Net and loss). Augmentation is our own code; FLOPs use torch's built-in counter. `onnxruntime` comes later (Phase 3).
- Plain PyTorch loop + CSV/JSON results; no W&B/MLflow requirement. Each result JSON stores its full config and a code fingerprint (`src/provenance.py`), so no separate config files are needed. The baseline repo's pinned requirements (e.g. `segmentation-models-pytorch==0.3.3`, `mlflow==2.4`) are not used.

**Layout**
```
src/        data.py  metadata.py  splits.py  metrics.py  resources.py  provenance.py  models.py  tiny_models.py
            train.py  reproduce_paper.py  classical.py  profile_models.py  pore_filter.py  keep_awake.py
            summarize.py (Phase 1)  summarize_phase2.py
scripts/    phase1.sh  phase1_followup.sh  phase2.sh  (resumable queues)  check_unet_epoch_cap.py
tests/      test_metrics.py  test_classical_and_data.py  test_summarize.py  test_pore_filter.py  test_models.py
data/       metadata.csv  overlap_pairs.csv          (generated)
splits/     cv5.json  loso.json  paper_seed42.json  groups.json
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
2. **Series meaning:** `P` = peach stone? `W` = walnut? `mo` = ? unsuffixed = Rudraksha or corncob? (We now know consecutive numbers within a series are mostly zoom sequences of the same sample region.)
3. **Deployment target (needed before Phase 2):** laptop CPU only, or a smaller device (e.g. Raspberry Pi)? Section 3 assumes a laptop CPU on one thread.
4. **Re-labeling:** willing to re-label ~10–15 images (G7), or keep it optional?
5. **SEM access:** is new imaging possible (e.g. other materials, or the same samples at fixed magnification)?

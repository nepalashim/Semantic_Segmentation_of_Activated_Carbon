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
| **A4** | Tested weights are not the best checkpoint: `trainer.test(model, …)` without `ckpt_path` evaluates the final in-memory weights, typically ~20 epochs past the best validation loss under early stopping | `main.py`; no `ckpt_path` anywhere in history |
| **A5** | Internal inconsistencies: DeepLabV3 67.08% (results) vs 67.71% (conclusion); FPN 66.94% vs 67.15%; scheduler patience 20 (paper) vs 5 (code). The "optimal LRs" are 0.001 / 2ᵏ, i.e. artifacts of the halving schedule | paper text vs `src/model.py` |
| **A6** | Metric under-specified: MONAI per-image mean Dice at 256×256, against bilinearly resized (non-binary) masks | `src/model.py`, `src/dataset.py` |
| **A7** | Weak training setup: no augmentation on 78 images; ImageNet-pretrained encoders fed images without ImageNet normalization | `src/dataset.py`, full history |
| **A8** | Model identity unclear: the factory name `UNet` builds a MONAI U-Net (1.625 M params, verified), not a ResNet-50 U-Net (`SmpResUNet`). Which one the paper's U-Net numbers come from is unknown | `src/models/factory.py` |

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
| **RQ1** | How much of the baseline's performance comes from the model, and how much from the protocol? | A1–A8 | Full-resolution tiles + augmentation improve the paper's heavy baselines by more than the gaps between their architectures |
| **RQ2** | How small can a model be before pore-measurement quality drops, and does it beat classical tools? | G1, G2 | A < 1 M-param model stays within 2–3 Dice points of the best heavy model and clearly beats the random-forest floor. The accuracy–size curve has a clear "knee" |
| **RQ3** *(core novelty)* | Can free SEM metadata replace model capacity? | G3 | Physical-scale normalization lets a tiny model match a large one, and helps small models more than large ones |
| **RQ4** | Do Dice differences matter for physical measurement? | G4, G5 | Models 2–3 Dice points apart give porosity and pore-size-distribution errors within annotation noise |
| **RQ5** | How much annotation is needed? | G6, G7 | 20–30 labeled images get within ~3 Dice points of the full set |

**Success criteria (provisional, calibrated after Phase 1):** ≥ 97% of the best heavy model's Dice with **≤ 1 M params**, **< 1 s per full 1280×896 image on a laptop CPU**, **< 15 min training on one laptop GPU** (stretch goal: trainable on CPU).

---

## 4. Evaluation protocol (fixes A1–A8)

**Data**
- Drop `img_79` *(A1)*. Crop the databar and keep native resolution, with no squashing *(A2)*.
- Pixel size per image from the databar magnification (`data/metadata.csv`, verified against the scale bar).

**Splits and selection**
- **Primary:** 5-fold CV stratified by series, with each zoom series (overlap group) kept inside one fold (`splits/cv5.json`; zero leakage) × 3 seeds. Fold k is test, fold k+1 validation, the rest train (≈ 60/20/20). Mean ± std; paired Wilcoxon tests on per-image scores *(A1, A3)*.
- **Generalization:** leave-one-series-out, 4 folds (`splits/loso.json`) *(G8)*.
- **Secondary:** the paper's seed-42 split (`splits/paper_seed42.json`), used only for direct comparison with reported numbers. Its 11 non-leaked test images are also reported separately.
- All hyperparameter and checkpoint choices are made on validation data. Test folds are touched once. Evaluate the best-validation checkpoint *(A3, A4)*.
- One fixed recipe for all models (e.g. AdamW + cosine schedule, fixed epoch budget), so LR schedules don't confound comparisons *(A5)*.

**Accuracy metrics** *(A6)*: our own transparent metric code, cross-checked once against MONAI under the paper's settings.
- Pixel level: global (pooled) Dice/IoU and per-image mean Dice/IoU, at full resolution with binary masks.
- Boundary F1 (2-px tolerance).
- Pore level: precision, recall and F1 (IoU ≥ 0.5 matching); pore count error *(G5)*.
- Physical: absolute porosity error; Wasserstein distance between predicted and true pore-size distributions in µm *(G4)*.

**Resource metrics** *(G1)*: params; GFLOPs at 1280×896; model size (fp32 and INT8); GPU and CPU latency (1 and N threads); peak memory; training wall-clock and energy (Wh); number of labeled images.

**Training hygiene** *(A7)*: flips/rot90, brightness/contrast/gamma, scale jitter (disabled when testing scale normalization, to isolate its effect); ImageNet normalization for pretrained encoders.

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
  - The 14 leaked test images score **73.2** mean Dice vs **57.4** for the 11 clean ones (≈ 16 points). Suggestive only: the leaked images may also be easier. The leak-free CV in Phase 1 is the proper test.
  - Cost per run: ~85 s and ~1.6 Wh of GPU energy (256×256 inputs, early stop around epoch 46–50).
- **Exit check:** metric unit tests pass. Re-running FPN-R50 under the paper's own protocol gives roughly their reported Dice (~67–74%).

### Phase 1 — Baselines (≈ 1 week) · *G2, RQ1*
- Classical floor: Otsu, adaptive threshold + morphology, watershed, Ilastik-style random forest on a multi-scale filter bank (CPU only, seconds to train).
- Heavy baselines: FPN-R50, DeepLabV3+-R50, U-Net-R50 and the MONAI U-Net *(A8)*, under (a) the paper's protocol and (b) ours.

### Phase 2 — Lightweight model sweep (≈ 2 weeks) · *G1, RQ2*

| Family | Candidates | Approx. params |
|---|---|---|
| Width-scaled U-Net (control knob) | base width 4 / 8 / 16 / 32 | 0.12 M – 7.8 M |
| Mobile encoders + light decoders (smp) | MobileNetV2/V3, EfficientNet-B0, MobileOne-S0 + U-Net/FPN | 2 – 7 M |
| Purpose-built tiny segmenters | LR-ASPP MobileNetV3, UNeXt, EGE-UNet, MALUNet | 0.05 – 3.2 M |
| Efficient transformer | SegFormer-B0 | 3.8 M |
| Microscopy-pretrained encoders | MicroNet weights (Stuckner et al., 2022) vs ImageNet vs scratch | — |

Output: Pareto front and "knee" model.

### Phase 3 — Scale-aware tiny segmenter (≈ 2–3 weeks) · *G3, RQ3*
Applied to the knee model (and one heavy model, to test whether the gain is larger for small models), one ablation at a time:
1. **Physical-scale normalization:** resample toward a canonical nm/px → predict → map back. With a 2,000× range, full normalization would mean extreme resampling, so use a bounded factor (e.g. ≤ 4×) or a few canonical scale bands. Fair alternative: multi-scale augmentation without metadata.
2. **Metadata conditioning:** log(nm/px) via FiLM layers (near-zero params).
3. **Boundary-aware supervision:** auxiliary edge head or boundary loss (pores have bright secondary-electron rims).
4. **Knowledge distillation** from the best heavy model into the tiny student (heavy compute once, at training time only).
5. **Deployment compression:** INT8 post-training quantization + ONNX Runtime on CPU.

### Phase 4 — Pore metrology and instances (≈ 1 week) · *G4, G5, RQ4*
- Instance separation post-processing; pore counts and per-pore sizes.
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
- **Per run:** ≤ 15 min for tiny models, ≤ 45 min for heavy baselines. Full sweep ≈ 5 folds × 3 seeds × ~20 configurations ≈ 25–40 GPU-hours.
- **Environment:** `.venv` in the project root, created with `--system-site-packages` so it reuses the system PyTorch. Added: `segmentation-models-pytorch` 0.6.0, `timm`, `scikit-image`, `nvidia-ml-py` (energy), MONAI (only for the cross-check and for reproducing the paper's U-Net and loss). Augmentation is our own code; FLOPs use torch's built-in counter. `onnxruntime` comes later (Phase 3).
- Plain PyTorch loop + YAML configs + CSV/JSON results; no W&B/MLflow requirement. The baseline repo's pinned requirements (e.g. `segmentation-models-pytorch==0.3.3`, `mlflow==2.4`) are not used.

**Proposed layout**
```
src/        data.py  metadata.py  splits.py  metrics.py  resources.py  reproduce_paper.py
            (Phase 1+: train.py  models/)
tests/      test_metrics.py
data/       metadata.csv  overlap_pairs.csv          (generated)
splits/     cv5.json  loso.json  paper_seed42.json  groups.json
results/    per-run JSON, predictions, Pareto CSV
configs/    one YAML per experiment (Phase 1+)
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

---

## 8. Open items needing input from the user
1. **References / strategy notes** ("Pasted text #1") have not arrived yet, and the shared claude.ai link can't be read from here. Paste the text to fold it into sections 2–5.
2. **Series meaning:** `P` = peach stone? `W` = walnut? `mo` = ? unsuffixed = Rudraksha or corncob? (We now know consecutive numbers within a series are mostly zoom sequences of the same sample region.)
3. **Deployment target:** laptop CPU only, or a smaller device (e.g. Raspberry Pi)?
4. **Re-labeling:** willing to re-label ~10–15 images (G7), or keep it optional?
5. **SEM access:** is new imaging possible (e.g. other materials, or the same samples at fixed magnification)?

#!/usr/bin/env bash
# All of Phase 2 (lightweight model sweep), one job at a time so each job's time and energy are
# measured without contention. Safe to re-run after an interruption: finished runs are skipped.
# The first complete table (every model, seed 0) appears after step 3. Seeds 1 and 2 then run only
# for 10 models chosen on seed-0 validation Dice (at least 3 with <= 1 M params). The shortlist for
# the input-resolution sweep is chosen on validation Dice after step 5.
#
# Usage, from the project root, plugged in:
#   .venv/Scripts/python.exe -m src.keep_awake bash scripts/phase2.sh
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=3 PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
NOISE="tensorflow|onednn|triton|hf_token|unauthenticated|single channel"
LOG=results/logs/phase2.log
PHASE1="FPN-R50 DeepLabV3Plus-R50 UNet-R50 MONAI-UNet"
MODELS="EGE-UNet MONAI-UNet-w4 UNeXt-S MONAI-UNet-w8 MobileNetV3S050-FPN MobileNetV3S075-FPN TinyNetD-FPN
        MobileViTXXS-FPN MobileNetV3S100-FPN MobileViTv2-050-FPN UNeXt MobileViTXS-FPN MobileViTv2-075-FPN
        MobileNetV3L-FPN LRASPP-MobileNetV3L SegFormer-B0 EfficientNetB0-FPN MobileOneS0-FPN MobileViTS-FPN
        MONAI-UNet-w32 MobileNetV3L-FPN128 MobileNetV3L-UNet MobileNetV3L-FPN256
        EfficientNetB0-FPN-MicroNet EfficientNetB0-FPN-scratch"

step() { echo "=== [$(date '+%F %T')] $*" | tee -a "$LOG"; }
run() { "$PY" "$@" 2>&1 | { grep --line-buffered -v -i -E "$NOISE" || true; } | tee -a "$LOG"; }
summarize() { { run -m src.pore_filter && run -m src.summarize_phase2; } || echo "summary failed; continuing" | tee -a "$LOG"; }

step "1. inference cost: Phase 2 models, and Phase 1 models again for CPU memory"
run -m src.profile_models --models $PHASE1 $MODELS --inputs native --missing-only

step "2. cv5 seed 0 (checkpoints kept for Phase 3)"
run -m src.train --models $MODELS --split cv5 --folds 0 1 2 3 4 --seeds 0 --save-checkpoint

step "3. first complete table; fixes the 10 models that get more seeds"
summarize
SEEDED=$(sed -e 's/\r$//' results/phase2_seed_set.txt)
echo "seeds 1 and 2 for: $SEEDED" | tee -a "$LOG"

step "4. cv5 seeds 1 and 2 for those 10 models"
run -m src.train --models $SEEDED --split cv5 --folds 0 1 2 3 4 --seeds 1 2

step "5. table and resolution shortlist (validation Dice only)"
summarize
SCALED=$(sed -e 's/\r$//' -e 's/$/@0.5/' results/phase2_shortlist.txt; sed -e 's/\r$//' -e 's/$/@0.25/' results/phase2_shortlist.txt)
echo "resolution sweep: $SCALED" | tee -a "$LOG"

step "6. input resolution 1/2 and 1/4 for the shortlist"
run -m src.profile_models --models $SCALED --inputs native --missing-only
run -m src.train --models $SCALED --split cv5 --folds 0 1 2 3 4 --seeds 0 --save-checkpoint
run -m src.train --models $SCALED --split cv5 --folds 0 1 2 3 4 --seeds 1 2

step "7. final tables"
summarize
step "done"

#!/usr/bin/env bash
# All of Phase 1, one job at a time so each job's time and energy are measured without contention.
# Safe to re-run after an interruption: finished runs are skipped. The first complete results
# (every method, seed 0) and the summary table appear after step 4; the summary is rebuilt after
# each later step.
#
# Usage, from the project root, plugged in:
#   .venv/Scripts/python.exe -m src.keep_awake bash scripts/phase1.sh
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=3
PY=.venv/Scripts/python.exe
MODELS="FPN-R50 DeepLabV3Plus-R50 UNet-R50 MONAI-UNet"
NOISE="tensorflow|onednn|triton|hf_token|unauthenticated|single channel"
LOG=results/logs/phase1.log

step() { echo "=== [$(date '+%F %T')] $*" | tee -a "$LOG"; }
run() { "$PY" "$@" 2>&1 | { grep --line-buffered -v -i -E "$NOISE" || true; } | tee -a "$LOG"; }
summarize() { run -m src.summarize || echo "summary failed; continuing" | tee -a "$LOG"; }

step "1. classical baselines, cv5"
for method in otsu adaptive watershed rf; do
    if [ ! -f "results/classical/$method/cv5-f4.json" ]; then
        run -m src.classical --methods "$method"
    fi
done

step "2. paper recipe: paper split x 3 seeds, cv5 seed 0"
run -m src.reproduce_paper --models $MODELS --split paper_seed42 --seeds 42 0 1
run -m src.reproduce_paper --models $MODELS --split cv5 --folds 0 1 2 3 4 --seeds 0

step "3. our recipe: cv5 seed 0"
run -m src.train --models $MODELS --split cv5 --folds 0 1 2 3 4 --seeds 0 --save-checkpoint

step "4. inference cost, then first summary"
run -m src.profile_models --models $MODELS
summarize

step "5. cv5 seeds 1 and 2: paper recipe, then ours"
run -m src.reproduce_paper --models $MODELS --split cv5 --folds 0 1 2 3 4 --seeds 1 2
summarize
run -m src.train --models $MODELS --split cv5 --folds 0 1 2 3 4 --seeds 1 2
summarize

step "6. our recipe: paper split x 3 seeds"
run -m src.train --models $MODELS --split paper_seed42 --folds 0 --seeds 42 0 1
summarize

step "7. our recipe: leave-one-series-out, seed 0"
run -m src.train --models $MODELS --split loso --folds 0 1 2 3 --seeds 0
summarize

step "done"

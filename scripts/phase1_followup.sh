#!/usr/bin/env bash
# Phase 1 follow-up, from the audit of the first complete results: classical methods on wider grids
# (the first grids' edges were chosen), the U-Net epoch-cap check, and the pore-level filter analysis.
#
# Usage, from the project root, plugged in:
#   .venv/Scripts/python.exe -m src.keep_awake bash scripts/phase1_followup.sh
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=3 PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
NOISE="tensorflow|onednn|triton|hf_token|unauthenticated|single channel"
LOG=results/logs/phase1_followup.log

step() { echo "=== [$(date '+%F %T')] $*" | tee -a "$LOG"; }
run() { "$PY" "$@" 2>&1 | { grep --line-buffered -v -i -E "$NOISE" || true; } | tee -a "$LOG"; }

step "1. adaptive and watershed on wider grids"
for method in adaptive watershed; do
    if [ ! -f "results/classical/$method/cv5-f4.json" ]; then
        run -m src.classical --methods "$method"
    fi
done
step "2. U-Net epoch cap (A8)"
run -m scripts.check_unet_epoch_cap
step "3. pore-level filter"
run -m src.pore_filter
step "4. summary"
run -m src.summarize
step "done"

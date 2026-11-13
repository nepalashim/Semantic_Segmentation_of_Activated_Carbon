#!/usr/bin/env bash
# Phase 5 (learning curves), one job at a time. Safe to re-run after an interruption: finished runs
# are skipped. Design and decision rules: RESEARCH_PLAN.md, Phase 5 (fixed 2026-11-13, before any run).
# About 7.5 h for TinyNetD-FPN, then about 12 h for FPN-R50; each queue is draw-major, so a stopped
# queue still has every size and fold of the draws it finished.
#
# Usage, from the project root, plugged in:
#   .venv/Scripts/python.exe -m src.keep_awake bash scripts/phase5.sh
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=3 PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
NOISE="tensorflow|onednn|triton|hf_token|unauthenticated|single channel|unexpected keys"
LOG=results/logs/phase5.log

step() { echo "=== [$(date '+%F %T')] $*" | tee -a "$LOG"; }
run() { "$PY" "$@" 2>&1 | { grep --line-buffered -v -i -E "$NOISE" || true; } | tee -a "$LOG"; }

step "1. TinyNetD-FPN: 5, 10, 20, 40 and all training images, 3 draws, 5 folds"
run -m src.learning_curve --models TinyNetD-FPN

step "2. FPN-R50: 5, 10, 20 and all training images, the same subsets"
run -m src.learning_curve --models FPN-R50

step "3. summary"
run -m src.summarize_phase5
step "done"

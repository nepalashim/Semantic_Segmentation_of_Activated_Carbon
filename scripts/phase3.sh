#!/usr/bin/env bash
# Phase 3 (pixel-size-aware tiny segmenter), one job at a time so each job's time and energy are
# measured without contention. Safe to re-run after an interruption: finished runs are skipped.
# Design and selection rules: RESEARCH_PLAN.md, Phase 3 (fixed 2026-11-12, before any result).
# The baselines (TinyNetD-FPN, its 1/2 and 1/4 scale versions, FPN-R50) are the Phase 1-2 runs.
#
# Usage, from the project root, plugged in:
#   .venv/Scripts/python.exe -m src.keep_awake bash scripts/phase3.sh
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=3 PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
NOISE="tensorflow|onednn|triton|hf_token|unauthenticated|single channel|unexpected keys"
LOG=results/logs/phase3.log
CV="--split cv5 --folds 0 1 2 3 4 --seeds 0 1 2"

step() { echo "=== [$(date '+%F %T')] $*" | tee -a "$LOG"; }
run() { "$PY" "$@" 2>&1 | { grep --line-buffered -v -i -E "$NOISE" || true; } | tee -a "$LOG"; }

step "A, B, C on TinyNetD-FPN: pixel-size bands (T = 10, 20, 40 nm/px), FiLM, distillation"
run -m src.train --models TinyNetD-FPN+band10 TinyNetD-FPN+band20 TinyNetD-FPN+band40 TinyNetD-FPN+film TinyNetD-FPN+kd $CV

step "B on FPN-R50: FiLM"
run -m src.train --models FPN-R50+film $CV

step "A on FPN-R50 at T* (best TinyNetD band by validation Dice)"
HEAVY=$("$PY" -m src.select_phase3 --heavy-band 2>>"$LOG" | tail -1 | tr -d '\r')
echo "heavy band model: $HEAVY" | tee -a "$LOG"
run -m src.train --models "$HEAVY" $CV

step "D: combined model (kept changes + cheapest resolution policy within 0.5 of the best)"
COMBINED=$("$PY" -m src.select_phase3 --combined 2>>"$LOG" | tail -1 | tr -d '\r')
echo "combined model: $COMBINED" | tee -a "$LOG"
run -m src.train --models "$COMBINED" $CV --save-checkpoint

step "done"

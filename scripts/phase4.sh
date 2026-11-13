#!/usr/bin/env bash
# Phase 4, the whole pipeline in order (about 1.5 h; the GPU only for the network predictions, the
# random-forest refit is the slowest step). Each step reads the previous one's output; steps 2-4 take
# --models to redo single models and keep the others' results.
#   python -m src.keep_awake bash scripts/phase4.sh
set -euo pipefail
PY=.venv/Scripts/python.exe
# INT8 build and pinned timing of the native tiny model, the resolution Phase 4's rule chose (AC power)
$PY -W ignore -m src.deploy_int8 --models TinyNetD-FPN --cpu 15
$PY -W ignore -m src.predict_probs     # masks + probabilities, validation and test, every model
$PY -W ignore -m src.phase4_filter     # steps 1-2
$PY -W ignore -m src.phase4_metrology  # steps 3-5
$PY -W ignore -m src.summarize_phase4

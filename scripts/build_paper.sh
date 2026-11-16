#!/usr/bin/env bash
# Builds paper/: regenerates the paper's own figures and tables from results/, copies every figure the
# manuscript uses into paper/figures/, and compiles paper/main.pdf if a LaTeX engine is installed.
# Without one, upload paper/ (main.tex, references.bib, tables/, figures/) to Overleaf.
#   bash scripts/build_paper.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONWARNINGS=ignore
$PY -m src.paper_figures   # paper_{dataset,overlap,protocol,pareto}.png
$PY -m src.paper_tables    # paper/tables/sweep.tex
# the Phase 4-6 figures come from src.summarize_phase4, src.summarize_phase5 and src.failure_analysis
mkdir -p paper/figures
for f in paper_dataset paper_overlap paper_protocol paper_pareto phase4_psd phase4_porosity_bland_altman \
         phase5_learning_curves phase6_failures; do
  cp "results/figures/$f.png" paper/figures/
done
cd paper
if command -v latexmk >/dev/null; then
  latexmk -pdf -interaction=nonstopmode main.tex
elif command -v pdflatex >/dev/null; then
  pdflatex -interaction=nonstopmode main && bibtex main && pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main
else
  echo "no LaTeX engine found: upload paper/ to Overleaf (or install MiKTeX / TeX Live) to compile main.tex"
fi

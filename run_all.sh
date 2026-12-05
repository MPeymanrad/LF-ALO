#!/usr/bin/env bash
# Reproduce every number, table and figure of the paper (about 1.5-2 h on one CPU core).
set -euo pipefail
pip install -e . -q
python -m pytest -q tests
# 1) main benchmark comparison: 6 algorithms x 23 functions x 30 runs  (N=30, T=300)
python experiments/run_benchmarks.py --out results/raw
# 2) ablation / sensitivity (15 runs)
python experiments/run_benchmarks.py --algs "Levy-fixed(1.5)" "Levy-reverse(1.9->1.2)" \
       --funcs F1 F5 F10 F11 --runs 15 --out results/raw_ablation
python experiments/run_benchmarks.py --algs "Levy-fixed(0.8)" "Levy-fixed(1.2)" "Levy-fixed(1.8)" \
       --funcs F1 F10 --runs 15 --out results/raw_ablation
# 3) clustering application
python experiments/run_clustering.py
# 4) statistics, figures, LaTeX tables
python experiments/analyze.py
python experiments/analyze_clustering.py
python experiments/make_latex_tables.py
# 5) paper
(cd paper && latexmk -pdf -interaction=nonstopmode main.tex)

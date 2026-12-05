# ALO-research — Lévy-flight Ant Lion Optimizer (LF-ALO)

Code, raw results and manuscript for the study
**"Heavy-Tailed Random Walks for the Ant Lion Optimizer: An Equal-Budget Study on 23 Benchmark Functions and Centroid-Based Clustering"**.

The repository contains a NumPy implementation of the Ant Lion Optimizer (ALO, Mirjalili 2015), the proposed **LF-ALO**
(Lévy-stable random walk with a stability index β that grows from 1.2 to 1.9), four baselines (PSO, GWO, WOA, HHO),
the 23 classical benchmark functions, a clustering application, and scripts that regenerate every table and figure of the paper.

## What the study found (honest summary)

Setting: N = 30 agents, T = 300 iterations (9 030 function evaluations for every method), 30 independent runs.

| Question | Result |
|---|---|
| LF-ALO vs. ALO (23 functions, Holm-corrected rank-sum, α = 0.05) | 5 wins (F1, F5, F6, F7, F10), 18 ties, **0 losses** |
| Convergence vs. ALO | faster at iterations 100 and 200 on all 5 functions where it wins |
| Stability vs. ALO | smaller std on 17 / 23 functions |
| LF-ALO vs. PSO / GWO / WOA / HHO | **behind** them on most functions (losses: 14 / 15 / 13 / 15 of 23) |
| Friedman average rank (lower = better) | HHO 2.61, WOA 2.91, GWO 3.13, PSO 3.35, **LF-ALO 4.26**, ALO 4.74 (χ² = 22.6, p = 4·10⁻⁴) |
| Cost | LF-ALO ≈ 2.3× slower than ALO (5.07 s vs 2.19 s per run, D = 30) |
| Ablation (15 runs, 4 functions) | gain comes from heavy-tailed steps; the β schedule gave no reliable extra benefit |
| Clustering (SSE) | near-optimal on Iris (D = 12); **not** competitive with K-means / GWO on Wine (D = 39) and Breast Cancer (D = 60) |

## Limitations (please read)

* One evaluation budget only (T = 300). The ALO family converges slowly at small budgets; rankings could change at larger budgets (not systematically tested).
* The numerical tables of the original ALO paper were **not** reproduced/verified; the implementation follows the paper's equations and public description.
* Lévy flights in ALO were proposed before (Rajakumar et al.). Contribution here = controlled equal-budget study + scheduled index, not the idea of Lévy steps.
* Other ALO variants (MALO, EMALO, WALO, …) and constrained engineering problems are **not** included.
* Ablation / sensitivity use 15 runs on 2–4 functions; baseline parameters are common defaults and were not tuned.
* Roulette weights use `1/f` shifted by `min(0, f_min)` so negative-valued functions work; this equals the original rule for non-negative fitness.

## Installation

```bash
git clone https://github.com/MPeymanrad/ALO-research.git && cd ALO-research
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m pytest -q tests        # 59 tests: benchmark optima, shapes, reproducibility
```

Tested with Python 3.12, NumPy 2.5.4, SciPy 1.18.1, pandas 3.0.6, Matplotlib 3.11.2, scikit-learn 1.9.1.
Bit-exact reproduction of the random streams may depend on the NumPy version.

## Quick start

```python
import numpy as np
from alolevy import ALGORITHMS, get_function

bench = get_function("F10")                       # Ackley, D = 30
rng = np.random.default_rng(0)
best_f, best_x, curve, nfe = ALGORITHMS["LF-ALO"](
    bench.func, bench.lb, bench.ub, bench.dim, n=30, T=300, rng=rng)
print(best_f, nfe)
```

All algorithms share the signature `alg(fobj, lb, ub, dim, n, T, rng)` and return `(best_f, best_x, curve, nfe)`;
`fobj` maps an `(n, d)` array to `(n,)` fitness values.

## Reproducing the paper

```bash
./run_all.sh          # ~1.5–2 h on one CPU core; every script is resumable
```

or step by step:

```bash
python experiments/run_benchmarks.py --out results/raw                   # main comparison
python experiments/run_benchmarks.py --algs "Levy-fixed(1.5)" "Levy-reverse(1.9->1.2)" \
       --funcs F1 F5 F10 F11 --runs 15 --out results/raw_ablation        # ablation
python experiments/run_benchmarks.py --algs "Levy-fixed(0.8)" "Levy-fixed(1.2)" "Levy-fixed(1.8)" \
       --funcs F1 F10 --runs 15 --out results/raw_ablation               # β sensitivity
python experiments/run_clustering.py                                     # clustering application
python experiments/analyze.py && python experiments/analyze_clustering.py
python experiments/make_latex_tables.py && (cd paper && latexmk -pdf main.tex)
```

`--budget SECONDS` limits one launch; re-run the same command to resume. Seeds: run *r* of function *i* with algorithm *j*
uses `np.random.default_rng([r, i, j])`.

## Repository layout

```
src/alolevy/        alo.py (ALO, LF-ALO), baselines.py (PSO, GWO, WOA, HHO), benchmarks.py (F1–F23), variants.py (ablation)
experiments/        run_benchmarks.py, run_clustering.py, analyze.py, analyze_clustering.py, make_latex_tables.py
tests/              known-optimum and reproducibility tests
results/raw*/       raw per-run results (.npz): best fitness, convergence curves, time, NFE
results/tables/     CSV/LaTeX tables, statistical tests (summary.json)
results/figures/    convergence, box plots, ablation (300 dpi)
paper/              main.tex, references.bib, cover_letter.md, highlights.md, generated tables/figures
docs/               reference_checklist.md (items to verify before submission)
```

## Method in one paragraph

ALO moves ants by random walks around the selected antlion and the elite; the walk uses ±1 steps and is min–max normalised into a
shrinking trap interval. LF-ALO replaces the ±1 step by a symmetric Lévy-stable step (Mantegna's algorithm) with
β_t = 1.2 + 0.7·(t−1)/(T−1). The walk's scale cancels in the normalisation, so no step-size parameter is added.

## Citing

Please cite the paper (reference to be added after publication), the software (see `CITATION.cff`) and the original ALO paper:
S. Mirjalili, "The Ant Lion Optimizer", *Advances in Engineering Software* 83 (2015) 80–98, doi:10.1016/j.advengsoft.2015.01.010.
See `CITATION.cff` for the software citation.

## License

MIT (see `LICENSE`). © 2026 Mohammad Peymanrad.

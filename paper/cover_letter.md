**To:** The Editor-in-Chief, *<Journal name – to be completed>*
**Date:** <date>
**Re:** Submission of "Heavy-Tailed Random Walks for the Ant Lion Optimizer: An Equal-Budget Study on 23 Benchmark Functions and Centroid-Based Clustering"

Dear Editor,

Please consider our manuscript for publication in *<Journal name>*.

**Problem.** The Ant Lion Optimizer (ALO) moves agents with bounded ±1 random walks, which seldom produce long jumps. Several ALO variants add Lévy flights, chaotic maps, opposition-based learning or hybrid operators, but the effect of the step distribution alone is hard to read from them.

**Contribution.** We isolate one change — a Lévy-stable random walk with a scheduled stability index (LF-ALO) — and evaluate it under an identical budget of 9 030 function evaluations against ALO, PSO, GWO, WOA and HHO on the 23 classical benchmarks (30 independent runs, Holm-corrected Wilcoxon rank-sum tests, Friedman test), plus an ablation, a sensitivity analysis and a clustering application on three UCI datasets.

**Main findings, stated as they are.**
- LF-ALO is significantly better than ALO on 5 of 23 functions and never significantly worse; it is faster to converge on those functions and more stable on 17 of 23, at about 2.3 times the run time.
- Under the same budget it remains behind PSO, GWO, WOA and HHO on most functions (Friedman rank 4.26 vs. 2.61 for HHO).
- The ablation attributes the improvement to heavy-tailed steps rather than to the β schedule.
- In clustering it is near-optimal on Iris but not competitive on Wine and Breast Cancer.

We believe the journal's readers benefit from a controlled, reproducible, and candid comparison. Lévy flights in ALO have been proposed before; our contribution is the controlled study, not the idea itself. We list the limitations in Section 5.6 of the paper (single budget, no re-implementation of other ALO variants, no constrained engineering problems).

**Declarations.** The manuscript is original and not under consideration elsewhere. Similarity-check report (Turnitin/iThenticate): <to be attached; target < 15 %>. Code, seeds and raw results: https://github.com/MPeymanrad/ALO-research. Conflicts of interest and funding: <to be completed>.

Sincerely,
Mohammad Peymanrad
peymanradmo@gmail.com

*Suggested reviewers (optional):* <to be completed>

#!/usr/bin/env python3
"""Aggregate raw results into tables, statistical tests and figures."""
import os, json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from alolevy import ALGORITHMS, FUNCTION_NAMES, get_function

RAW, ABL = "results/raw", "results/raw_ablation"
TAB, FIG = "results/tables", "results/figures"
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
ALGS = list(ALGORITHMS)
PROPOSED = "LF-ALO"


def safe(n): return n.replace("/", "_").replace("(", "_").replace(")", "").replace(">", "")
def load(d, f, a): return np.load(os.path.join(d, f"{f}__{safe(a)}.npz"))


data = {(f, a): load(RAW, f, a) for f in FUNCTION_NAMES for a in ALGS}

# ---------------------------------------------------------------- descriptive stats
rows = []
for f in FUNCTION_NAMES:
    for a in ALGS:
        b = data[(f, a)]["best"]
        rows.append(dict(func=f, alg=a, mean=b.mean(), std=b.std(ddof=1), best=b.min(),
                         worst=b.max(), median=np.median(b), runs=len(b)))
desc = pd.DataFrame(rows); desc.to_csv(f"{TAB}/descriptive_stats.csv", index=False)

# ---------------------------------------------------------------- rank-sum tests + Holm
def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj

wl_rows, wtl = [], {}
for a in ALGS:
    if a == PROPOSED: continue
    ps = []
    for f in FUNCTION_NAMES:
        x, y = data[(f, PROPOSED)]["best"], data[(f, a)]["best"]
        ps.append(1.0 if np.all(x == x[0]) and np.all(y == x[0]) else stats.ranksums(x, y).pvalue)
    adj = holm(ps)
    w = t = l = 0
    for f, p, pa in zip(FUNCTION_NAMES, ps, adj):
        mx, my = data[(f, PROPOSED)]["best"].mean(), data[(f, a)]["best"].mean()
        if pa < 0.05:
            sym = "+" if mx < my else "-"
        else:
            sym = "="
        w += sym == "+"; t += sym == "="; l += sym == "-"
        wl_rows.append(dict(func=f, vs=a, p_raw=p, p_holm=pa, symbol=sym))
    wtl[a] = (int(w), int(t), int(l))
wil = pd.DataFrame(wl_rows); wil.to_csv(f"{TAB}/ranksum_vs_{safe(PROPOSED)}.csv", index=False)

# ---------------------------------------------------------------- Friedman on mean values
M = np.array([[data[(f, a)]["best"].mean() for a in ALGS] for f in FUNCTION_NAMES])
fr = stats.friedmanchisquare(*[M[:, j] for j in range(len(ALGS))])
ranks = np.array([stats.rankdata(r) for r in M]); avg_rank = ranks.mean(axis=0)
fr_df = pd.DataFrame(dict(alg=ALGS, avg_rank=avg_rank)).sort_values("avg_rank")
fr_df.to_csv(f"{TAB}/friedman_ranks.csv", index=False)
# per family ranks
fam = {f: get_function(f).family for f in FUNCTION_NAMES}
fam_rank = {k: dict(zip(ALGS, ranks[[i for i, f in enumerate(FUNCTION_NAMES) if fam[f] == k]].mean(axis=0)))
            for k in ("unimodal", "multimodal", "fixed-dim")}
pd.DataFrame(fam_rank).to_csv(f"{TAB}/friedman_ranks_by_family.csv")

# ---------------------------------------------------------------- time / NFE
tm = {a: float(np.mean([data[(f, a)]["times"].mean() for f in FUNCTION_NAMES
                        if get_function(f).dim == 30])) for a in ALGS}
nfe = {a: float(np.mean([data[(f, a)]["nfe"].mean() for f in FUNCTION_NAMES])) for a in ALGS}
pd.DataFrame(dict(alg=ALGS, mean_time_s_D30=[tm[a] for a in ALGS], mean_nfe=[nfe[a] for a in ALGS])
             ).to_csv(f"{TAB}/time_nfe.csv", index=False)

# ---------------------------------------------------------------- ablation / sensitivity
abl_f = ["F1", "F5", "F10", "F11"]
variants = ["ALO", "Levy-fixed(1.5)", "Levy-reverse(1.9->1.2)", PROPOSED]
def abl_vals(f, v, k=15):
    d = load(RAW if v in ALGS else ABL, f, v); return d["best"][:k]
arows = []
for f in abl_f:
    ref = abl_vals(f, PROPOSED)
    for v in variants:
        x = abl_vals(f, v)
        p = 1.0 if v == PROPOSED else stats.ranksums(ref, x).pvalue
        arows.append(dict(func=f, variant=v, mean=x.mean(), std=x.std(ddof=1), p_vs_LFALO=p))
pd.DataFrame(arows).to_csv(f"{TAB}/ablation.csv", index=False)

srows = []
for f in ["F1", "F10"]:
    for v in ["Levy-fixed(0.8)", "Levy-fixed(1.2)", "Levy-fixed(1.5)", "Levy-fixed(1.8)"]:
        x = abl_vals(f, v); srows.append(dict(func=f, variant=v, mean=x.mean(), std=x.std(ddof=1)))
pd.DataFrame(srows).to_csv(f"{TAB}/beta_sensitivity.csv", index=False)

# ---------------------------------------------------------------- LaTeX table (mean +- std)
def fmt(x): return f"{x:.2e}" if (abs(x) < 1e-2 or abs(x) >= 1e4) and x != 0 else f"{x:.3g}"
lines = [r"\begin{tabular}{l" + "r" * len(ALGS) + "}", r"\toprule",
         "Func. & " + " & ".join(ALGS) + r" \\", r"\midrule"]
for f in FUNCTION_NAMES:
    sub = desc[desc.func == f].set_index("alg")
    bestm = sub["mean"].min()
    cells = []
    for a in ALGS:
        s = f"{fmt(sub.loc[a, 'mean'])} ({fmt(sub.loc[a, 'std'])})"
        cells.append(r"\textbf{" + s + "}" if sub.loc[a, "mean"] == bestm else s)
    lines.append(f + " & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(f"{TAB}/results_table.tex", "w").write("\n".join(lines))

# ---------------------------------------------------------------- figures
STY = {"ALO": ("k", "-"), "LF-ALO": ("tab:red", "-"), "PSO": ("tab:blue", "--"),
       "GWO": ("tab:green", "-."), "WOA": ("tab:orange", ":"), "HHO": ("tab:purple", (0, (5, 1)))}
show = ["F1", "F5", "F9", "F10", "F11", "F12"]
fig, ax = plt.subplots(2, 3, figsize=(12, 6.5))
for a_, f in zip(ax.ravel(), show):
    for a in ALGS:
        c = np.mean([np.maximum(cv, 1e-60) for cv in data[(f, a)]["curves"]], axis=0) \
            if get_function(f).fmin == 0 else data[(f, a)]["curves"].mean(axis=0)
        a_.plot(c, color=STY[a][0], ls=STY[a][1], lw=1.6 if a == PROPOSED else 1.1, label=a)
    a_.set_title(f); a_.set_xlabel("Iteration"); a_.set_ylabel("Mean best fitness")
    if get_function(f).fmin == 0:
        a_.set_yscale("log"); a_.set_ylim(bottom=1e-62)
    a_.grid(alpha=.3)
ax[0, 0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/convergence.png", dpi=300); plt.close()

fig, ax = plt.subplots(2, 3, figsize=(12, 6.5))
for a_, f in zip(ax.ravel(), show):
    a_.boxplot([data[(f, a)]["best"] for a in ALGS], tick_labels=ALGS, showfliers=True)
    a_.set_title(f); a_.tick_params(axis="x", labelsize=8)
    if get_function(f).fmin == 0: a_.set_yscale("log")
    a_.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/boxplot.png", dpi=300); plt.close()

fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
adf = pd.DataFrame(arows)
for a_, f in zip(ax, abl_f):
    s = adf[adf.func == f]
    a_.bar(range(len(s)), s["mean"], yerr=s["std"], color=["#888", "#9ecae1", "#fdae6b", "tab:red"], capsize=3)
    a_.set_xticks(range(len(s))); a_.set_xticklabels(["ALO", "fixed", "reverse", "LF-ALO"], fontsize=8)
    a_.set_title(f); a_.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(f"{FIG}/ablation.png", dpi=300); plt.close()

# ---------------------------------------------------------------- console summary
summary = dict(friedman_chi2=float(fr.statistic), friedman_p=float(fr.pvalue), avg_ranks=dict(zip(ALGS, map(float, avg_rank))),
               wtl_LF_vs=wtl, mean_time_D30=tm, mean_nfe=nfe)
json.dump(summary, open(f"{TAB}/summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))

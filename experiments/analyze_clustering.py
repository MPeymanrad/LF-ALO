#!/usr/bin/env python3
"""Tables for the clustering application (SSE, ARI, rank-sum vs LF-ALO with Holm)."""
import os, numpy as np, pandas as pd
from scipy import stats
D = "results/clustering"; OUT = "results/tables"
ALGS = ["K-means", "ALO", "LF-ALO", "PSO", "GWO", "WOA", "HHO"]
DS = ["iris", "wine", "breast_cancer"]

def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj

rows = []
for d in DS:
    z = {a: np.load(f"{D}/{d}__{a}.npz") for a in ALGS}
    others = [a for a in ALGS if a != "LF-ALO"]
    ps = [stats.ranksums(z["LF-ALO"]["sse"], z[a]["sse"]).pvalue for a in others]
    adj = dict(zip(others, holm(ps)))
    for a in ALGS:
        s, r = z[a]["sse"], z[a]["ari"]
        rows.append(dict(dataset=d, alg=a, sse_mean=s.mean(), sse_std=s.std(ddof=1), sse_best=s.min(),
                         ari_mean=r.mean(), ari_std=r.std(ddof=1), runs=len(s),
                         p_holm_vs_LFALO=adj.get(a, np.nan),
                         mean_sse_lower_than_LFALO=bool(s.mean() < z["LF-ALO"]["sse"].mean())))
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/clustering.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(4).to_string(index=False))

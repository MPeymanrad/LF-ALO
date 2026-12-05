#!/usr/bin/env python3
"""Generate every table of the manuscript from results/ (no number is typed by hand)."""
import json, os, shutil
import numpy as np, pandas as pd
T, P = "results/tables", "paper/tables"
os.makedirs(P, exist_ok=True); os.makedirs("paper/figures", exist_ok=True)
for f in ("convergence", "boxplot", "ablation"):
    shutil.copy(f"results/figures/{f}.png", f"paper/figures/{f}.png")
shutil.copy(f"{T}/results_table.tex", f"{P}/results_table.tex")

def g(x, d=3):
    if x == 0: return "0"
    return f"{x:.2e}" if abs(x) < 1e-2 or abs(x) >= 1e4 else f"{x:.{d}g}"

S = json.load(open(f"{T}/summary.json"))
# --- win/tie/loss
rows = [f"{a} & {w} & {t} & {l} \\\\" for a, (w, t, l) in S["wtl_LF_vs"].items()]
open(f"{P}/wtl.tex", "w").write("\\begin{tabular}{lccc}\n\\toprule\nLF-ALO vs. & Wins & Ties & Losses \\\\\n\\midrule\n"
                                + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
# --- Friedman ranks overall and by family
fr = pd.read_csv(f"{T}/friedman_ranks.csv").set_index("alg")["avg_rank"]
fam = pd.read_csv(f"{T}/friedman_ranks_by_family.csv", index_col=0)
algs = ["ALO", "LF-ALO", "PSO", "GWO", "WOA", "HHO"]
lines = ["\\begin{tabular}{lcccc}", "\\toprule", "Algorithm & Unimodal (F1--F7) & Multimodal (F8--F13) & Fixed-dim (F14--F23) & Overall \\\\", "\\midrule"]
for a in algs:
    lines.append(f"{a} & {fam.loc[a,'unimodal']:.2f} & {fam.loc[a,'multimodal']:.2f} & {fam.loc[a,'fixed-dim']:.2f} & {fr[a]:.2f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(f"{P}/ranks.tex", "w").write("\n".join(lines))
# --- time
tn = pd.read_csv(f"{T}/time_nfe.csv").set_index("alg")
lines = ["\\begin{tabular}{lrr}", "\\toprule", "Algorithm & Time per run on $D{=}30$ (s) & Mean NFE \\\\", "\\midrule"]
for a in algs: lines.append(f"{a} & {tn.loc[a,'mean_time_s_D30']:.3f} & {tn.loc[a,'mean_nfe']:.0f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(f"{P}/time.tex", "w").write("\n".join(lines))
# --- ablation
ab = pd.read_csv(f"{T}/ablation.csv")
names = {"ALO": "ALO ($\\pm1$ steps)", "Levy-fixed(1.5)": "Lévy, fixed $\\beta{=}1.5$",
         "Levy-reverse(1.9->1.2)": "Lévy, $\\beta$: 1.9$\\to$1.2", "LF-ALO": "LF-ALO, $\\beta$: 1.2$\\to$1.9"}
lines = ["\\begin{tabular}{llrrr}", "\\toprule", "Func. & Variant & Mean & Std & $p$ vs. LF-ALO \\\\", "\\midrule"]
for f, sub in ab.groupby("func", sort=False):
    for i, r in enumerate(sub.itertuples()):
        p = "--" if r.variant == "LF-ALO" else f"{r.p_vs_LFALO:.3f}"
        lines.append(f"{f if i == 0 else ''} & {names[r.variant]} & {g(r.mean)} & {g(r.std)} & {p} \\\\")
    lines.append("\\midrule")
lines[-1] = "\\bottomrule"; lines.append("\\end{tabular}")
open(f"{P}/ablation.tex", "w").write("\n".join(lines))
# --- beta sensitivity
bs = pd.read_csv(f"{T}/beta_sensitivity.csv")
lines = ["\\begin{tabular}{lcrr}", "\\toprule", "Func. & $\\beta$ (fixed) & Mean & Std \\\\", "\\midrule"]
for f, sub in bs.groupby("func", sort=False):
    for i, r in enumerate(sub.itertuples()):
        b = r.variant.split("(")[1].rstrip(")")
        lines.append(f"{f if i == 0 else ''} & {b} & {g(r.mean)} & {g(r.std)} \\\\")
    lines.append("\\midrule")
lines[-1] = "\\bottomrule"; lines.append("\\end{tabular}")
open(f"{P}/beta.tex", "w").write("\n".join(lines))
# --- clustering
cl = pd.read_csv(f"{T}/clustering.csv")
lab = {"iris": "Iris ($k{=}3$, $D{=}12$)", "wine": "Wine ($k{=}3$, $D{=}39$)", "breast_cancer": "Breast Cancer ($k{=}2$, $D{=}60$)"}
lines = ["\\begin{tabular}{llrrrrr}", "\\toprule", "Dataset & Method & SSE mean & SSE std & SSE best & ARI mean & $p_{\\text{Holm}}$ vs. LF-ALO \\\\", "\\midrule"]
for d, sub in cl.groupby("dataset", sort=False):
    bm = sub["sse_mean"].min()
    for i, r in enumerate(sub.itertuples()):
        m = g(r.sse_mean); m = f"\\textbf{{{m}}}" if r.sse_mean == bm else m
        p = "--" if r.alg == "LF-ALO" else (f"{r.p_holm_vs_LFALO:.3f}" if r.p_holm_vs_LFALO >= 1e-3 else "$<$0.001")
        lines.append(f"{lab[d] if i == 0 else ''} & {r.alg} & {m} & {g(r.sse_std)} & {g(r.sse_best)} & {r.ari_mean:.3f} & {p} \\\\")
    lines.append("\\midrule")
lines[-1] = "\\bottomrule"; lines.append("\\end{tabular}")
open(f"{P}/clustering.tex", "w").write("\n".join(lines))
print("tables written:", sorted(os.listdir(P)))

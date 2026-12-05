#!/usr/bin/env python3
"""Run algorithms on the benchmark suite; resumable and time-boxed.

Each (function, algorithm) pair is stored in results/raw/<func>__<alg>.npz and
extended run-by-run, so the script can be interrupted and re-launched
(``--budget`` limits the wall-clock time of one launch, in seconds).

Seeds: run r of function f (index i) with algorithm a (index j) uses
``np.random.default_rng([r, i, j])`` -> every run is independent and reproducible.
"""
import argparse, os, sys, time
import numpy as np
from alolevy import ALGORITHMS, FUNCTION_NAMES, get_function
from alolevy.variants import VARIANTS

ALL = {**ALGORITHMS, **VARIANTS}
ALG_INDEX = {name: i for i, name in enumerate(ALL)}   # stable seed index


def safe(name):
    return name.replace("/", "_").replace("(", "_").replace(")", "").replace(">", "")


def run_job(fname, aname, runs, n, T, out, deadline):
    path = os.path.join(out, f"{fname}__{safe(aname)}.npz")
    bench = get_function(fname)
    if os.path.exists(path):
        d = np.load(path)
        best, curves, times, nfes = list(d["best"]), list(d["curves"]), list(d["times"]), list(d["nfe"])
    else:
        best, curves, times, nfes = [], [], [], []
    fidx = FUNCTION_NAMES.index(fname)
    while len(best) < runs:
        if time.time() > deadline:
            return False
        r = len(best)
        rng = np.random.default_rng([r, fidx, ALG_INDEX[aname]])
        np.random.seed(r * 1000 + fidx * 10 + ALG_INDEX[aname])      # F7 uses np.random
        t0 = time.time()
        bf, bx, curve, nfe = ALL[aname](bench.func, bench.lb, bench.ub, bench.dim, n, T, rng)
        times.append(time.time() - t0); best.append(bf); curves.append(curve); nfes.append(nfe)
        np.savez(path, best=np.array(best), curves=np.array(curves), times=np.array(times),
                 nfe=np.array(nfes), n=n, T=T)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algs", nargs="+", default=list(ALGORITHMS))
    ap.add_argument("--funcs", nargs="+", default=FUNCTION_NAMES)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--pop", type=int, default=30)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--out", default="results/raw")
    ap.add_argument("--budget", type=float, default=1e9, help="seconds for this launch")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    deadline = time.time() + a.budget
    done_all = True
    for f in a.funcs:
        for al in a.algs:
            ok = run_job(f, al, a.runs, a.pop, a.iters, a.out, deadline)
            done_all &= ok
            if not ok:
                print(f"[budget exhausted] stopped at {f} / {al}", flush=True)
                return 1
        print(f"done {f}", flush=True)
    print("ALL DONE" if done_all else "incomplete")
    return 0


if __name__ == "__main__":
    sys.exit(main())

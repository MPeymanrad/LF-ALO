#!/usr/bin/env python3
"""Application: partitional clustering as continuous optimisation.

A solution is the concatenation of k centroids (dimension k*d); the objective
is the sum of squared errors (SSE) of assigning every point to its nearest
centroid.  Features are z-score standardised (Wine, Breast Cancer) or left raw
(Iris, all features share the same unit, cm).  Resumable like run_benchmarks.py.
"""
import argparse, os, sys, time
import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from alolevy import ALGORITHMS

DATASETS = {
    "iris": (load_iris, 3, False),
    "wine": (load_wine, 3, True),
    "breast_cancer": (load_breast_cancer, 2, True),
}


def make_problem(name):
    loader, k, standardise = DATASETS[name]
    d = loader(); X, y = d.data.astype(float), d.target
    if standardise:
        X = (X - X.mean(0)) / X.std(0)
    dim = k * X.shape[1]
    lb, ub = np.tile(X.min(0), k), np.tile(X.max(0), k)

    def sse(P):                                   # P: (n, k*d)
        C = P.reshape(P.shape[0], k, X.shape[1])
        D = ((X[None, :, None, :] - C[:, None, :, :]) ** 2).sum(-1)   # (n, m, k)
        return D.min(axis=2).sum(axis=1)

    def labels(p):
        C = p.reshape(k, X.shape[1])
        return ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
    return X, y, k, dim, lb, ub, sse, labels


def run(name, runs, n, T, out, deadline, algs):
    X, y, k, dim, lb, ub, sse, labels = make_problem(name)
    for a in algs:
        path = os.path.join(out, f"{name}__{a}.npz")
        if os.path.exists(path):
            z = np.load(path); S, A = list(z["sse"]), list(z["ari"])
        else:
            S, A = [], []
        while len(S) < runs:
            if time.time() > deadline:
                print(f"[budget exhausted] {name}/{a} at {len(S)}/{runs}"); return False
            r = len(S)
            if a == "K-means":
                km = KMeans(n_clusters=k, init="random", n_init=1, random_state=r).fit(X)
                S.append(km.inertia_); A.append(adjusted_rand_score(y, km.labels_))
            else:
                rng = np.random.default_rng([r, 777, list(ALGORITHMS).index(a)])
                bf, bx, *_ = ALGORITHMS[a](sse, lb, ub, dim, n, T, rng)
                S.append(bf); A.append(adjusted_rand_score(y, labels(bx)))
            np.savez(path, sse=np.array(S), ari=np.array(A))
        print(f"done {name}/{a}", flush=True)
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--pop", type=int, default=30)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--out", default="results/clustering")
    ap.add_argument("--budget", type=float, default=1e9)
    ap.add_argument("--algs", nargs="+", default=["K-means"] + list(ALGORITHMS))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dl = time.time() + a.budget
    ok = all(run(d, a.runs, a.pop, a.iters, a.out, dl, a.algs) for d in a.datasets)
    sys.exit(0 if ok else 1)

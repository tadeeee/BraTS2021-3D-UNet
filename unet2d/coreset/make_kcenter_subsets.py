#!/usr/bin/env python3
"""Step 2: K-Center Greedy core-set selection (Sener & Savarese, ICLR 2018) on the study features.

Greedy 2-approximation of the k-center problem: start from one study, then repeatedly add the study that is
farthest (Euclidean) from everything selected so far. The selection order is nested, so the first 10 % / 25 % /
50 % of the order give the three subsets. Different seeds only change the starting study.
Features are L2-normalised per study before distances are computed (no PCA).

  python coreset/make_kcenter_subsets.py                   # mean-vector features -> coresets/kcenter_*.txt
  python coreset/make_kcenter_subsets.py --pool median     # median variant -> coresets/kcentermed_*.txt
"""
import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--features", default="coresets/features_resnet18.npz")
ap.add_argument("--pool", default="mean", choices=["mean", "median"])
ap.add_argument("--out_dir", default="coresets")
ap.add_argument("--fracs", type=float, nargs="+", default=[0.10, 0.25, 0.50])
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
a = ap.parse_args()

d = np.load(a.features)
ids, X = d["ids"], d[a.pool].astype(np.float64)
X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
n = len(ids)
method = "kcenter" if a.pool == "mean" else "kcentermed"
kmax = int(round(max(a.fracs) * n))
print(f"{n} studies, {X.shape[1]}-d {a.pool} features")
sq = (X ** 2).sum(1)
D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0))  # n x n distances


def kcenter_order(start, k):
    order = [start]
    dist = D[start].copy()
    for _ in range(k - 1):
        j = int(dist.argmax())
        order.append(j)
        dist = np.minimum(dist, D[j])
    return order, dist.max()


for s in a.seeds:
    start = int(np.random.default_rng(s).integers(n))
    order, _ = kcenter_order(start, kmax)
    for f in a.fracs:
        k = int(round(f * n))
        sel = order[:k]
        cover = D[:, sel].min(1).max()
        p = Path(a.out_dir) / f"{method}_{int(round(f * 100))}pct_seed{s}.txt"
        p.write_text(f"# k-center greedy ({a.pool} ResNet-18 features), seed {s}, {k}/{n} studies, "
                     f"covering radius {cover:.4f}\n" + "\n".join(sorted(ids[sel])) + "\n")
        print(f"  {p}  ({k} studies, covering radius {cover:.4f})")

# covering radius of random subsets, for comparison (smaller = training set better covered)
for f in a.fracs:
    r = []
    for s in a.seeds:
        p = Path(a.out_dir) / f"random_{int(round(f * 100))}pct_seed{s}.txt"
        if p.exists():
            keep = {ln.strip() for ln in p.read_text().splitlines() if ln and not ln.startswith("#")}
            sel = [i for i, c in enumerate(ids) if c in keep]
            r.append(D[:, sel].min(1).max())
    if r:
        print(f"  random {int(round(f * 100))}%: covering radius {np.mean(r):.4f} (mean of {len(r)} seeds)")

"""
Step 3: k-Center Greedy core-set selection + random 80/20 train/val split.

Input  (from extract_features.py):
  features/features.npy        (315280, 1024) float16
  features/feature_names.txt   BraTS2021_00056-slice_49-flair ...

Output (coreset/):
  kcenter_5_train.txt   kcenter_5_val.txt     (5%  = 15,764 images)
  kcenter_10_train.txt  kcenter_10_val.txt    (10% = 31,528)
  kcenter_20_train.txt  kcenter_20_val.txt    (20% = 63,056)
  kcenter_30_train.txt  kcenter_30_val.txt    (30% = 94,584)
  random_<p>_train.txt  random_<p>_val.txt    same sizes, random selection (baseline)
  kcenter_order.npy     indices in the order k-Center picked them
  summary.txt

k-Center Greedy is incremental, so it is run once up to 30% and the smaller
budgets are prefixes of the same run (5% subset is inside 10%, etc.).
Each line of the txt files is an image name; the file on disk is
range_slices/<name>.npz
"""
import os
import time
from collections import Counter

import numpy as np
import torch

FEATS = "features/features.npy"
NAMES = "features/feature_names.txt"
OUT = "coreset"
PERCENTS = [5, 10, 20, 30]
VAL_FRAC = 0.2
SEED = 42

os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------- load
with open(NAMES) as f:
    names = np.array([l.strip() for l in f if l.strip()])
X = np.load(FEATS, mmap_mode="r")
N, D = X.shape
assert len(names) == N, f"{len(names)} names vs {N} feature rows"
budgets = {p: round(N * p / 100) for p in PERCENTS}
print(f"images: {N}  dim: {D}  budgets: {budgets}  device: {device}")

# standardize every dimension (stages have very different scales)
X = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)
X = (X - X.mean(0)) / (X.std(0) + 1e-6)
sq = (X * X).sum(1)

# ---------------------------------------------------------------- k-Center Greedy
k_max = max(budgets.values())
order = np.empty(k_max, dtype=np.int64)
first = int(rng.integers(N))
order[0] = first
min_d = (sq - 2 * X @ X[first] + sq[first]).clamp_min_(0)
min_d[first] = -1
t0 = time.time()
for i in range(1, k_max):
    c = int(torch.argmax(min_d))
    order[i] = c
    d = (sq - 2 * X @ X[c] + sq[c]).clamp_min_(0)
    torch.minimum(min_d, d, out=min_d)
    min_d[c] = -1
    if (i + 1) % 5000 == 0:
        el = time.time() - t0
        print(f"k-center {i+1}/{k_max}  {el/60:.1f} min  "
              f"max-min-dist {float(min_d.max()):.3f}", flush=True)
np.save(f"{OUT}/kcenter_order.npy", order)
print(f"k-center done in {(time.time()-t0)/60:.1f} min")
assert len(set(order.tolist())) == k_max, "duplicate picks"


# ---------------------------------------------------------------- split + write
def split_and_write(prefix, idx):
    idx = np.array(idx)
    perm = rng.permutation(len(idx))
    n_val = round(len(idx) * VAL_FRAC)
    val, train = idx[perm[:n_val]], idx[perm[n_val:]]
    for part, ids in (("train", train), ("val", val)):
        with open(f"{OUT}/{prefix}_{part}.txt", "w") as f:
            f.write("\n".join(names[np.sort(ids)]) + "\n")
    return len(train), len(val), idx


def describe(idx):
    sel = names[idx]
    mods = Counter(n.rsplit("-", 1)[1] for n in sel)
    pats = len({n.split("-slice_")[0] for n in sel})
    return f"patients={pats}  modalities={dict(sorted(mods.items()))}"


lines = [f"images total: {N}   seed: {SEED}   val fraction: {VAL_FRAC}", ""]
for p, k in budgets.items():
    tr, va, idx = split_and_write(f"kcenter_{p}", order[:k])
    lines.append(f"kcenter {p:>2}%: {k:>6} = train {tr} + val {va}   {describe(idx)}")
    tr, va, idx = split_and_write(f"random_{p}", rng.choice(N, k, replace=False))
    lines.append(f"random  {p:>2}%: {k:>6} = train {tr} + val {va}   {describe(idx)}")
with open(f"{OUT}/summary.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))

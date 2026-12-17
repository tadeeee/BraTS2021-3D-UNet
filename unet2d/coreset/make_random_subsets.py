#!/usr/bin/env python3
"""Random-selection baseline for the core-set study.

For each seed, the 1,001 training ids are shuffled once and the first 10 % / 25 % / 50 % are taken,
so the subsets are nested (10 % ⊂ 25 % ⊂ 50 %) within a seed. This lowers the variance between sizes.
Validation (125) and test (125) are never touched.

  python coreset/make_random_subsets.py            # -> coresets/random_{10,25,50}pct_seed{1,2,3}.txt
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="splits/brats2021_split.json")
ap.add_argument("--out_dir", default="coresets")
ap.add_argument("--fracs", type=float, nargs="+", default=[0.10, 0.25, 0.50])
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
a = ap.parse_args()

ids = sorted(c["id"] for c in json.loads(Path(a.split).read_text())["train"])
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
print(f"training pool: {len(ids)} studies")
for s in a.seeds:
    perm = np.random.default_rng(s).permutation(ids)
    for f in a.fracs:
        k = int(round(f * len(ids)))
        sel = sorted(perm[:k])
        p = out / f"random_{int(round(f * 100))}pct_seed{s}.txt"
        p.write_text(f"# random selection, seed {s}, {k}/{len(ids)} studies\n" + "\n".join(sel) + "\n")
        print(f"  {p}  ({k} studies)")

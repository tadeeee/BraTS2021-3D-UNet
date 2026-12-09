#!/usr/bin/env python3
"""Run a grid of 2D U-Net hyper-parameter settings one after another (train2d.py) and print the
results table. Every run adds a row to runs2d/results.csv; runs already listed there are skipped,
so the sweep can be stopped and restarted.

  python sweep2d.py --grid '{"lr": [1e-3, 3e-4], "base": [16, 32]}' --fixed "--epochs 40"
"""
import argparse
import csv
import itertools
import json
import shlex
import subprocess
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--grid", required=True, help='JSON dict: {"arg": [values], ...} (train2d.py argument names)')
ap.add_argument("--fixed", default="", help="extra arguments passed to every run")
ap.add_argument("--prefix", default="sw")
ap.add_argument("--runs_root", default="runs2d")
a = ap.parse_args()

grid = json.loads(a.grid)
keys = list(grid)
res = Path(a.runs_root) / "results.csv"
done = set()
if res.exists():
    with open(res) as f:
        done = {r["name"] for r in csv.DictReader(f)}

combos = list(itertools.product(*(grid[k] for k in keys)))
print(f"{len(combos)} runs")
for vals in combos:
    name = a.prefix + "_" + "_".join(f"{k}{v}" for k, v in zip(keys, vals))
    if name in done:
        print("skip (done):", name)
        continue
    cmd = ["python", "train2d.py", "--name", name, "--runs_root", a.runs_root]
    for k, v in zip(keys, vals):
        cmd += [f"--{k}", str(v)]
    cmd += shlex.split(a.fixed)
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=False)

if res.exists():
    with open(res) as f:
        rows = sorted(csv.DictReader(f), key=lambda r: -float(r["val_mean"]))
    print(f"\n{'name':45s} {'n_train':>7s} {'val_TC':>7s} {'val_WT':>7s} {'val_ET':>7s} {'mean':>7s} {'hours':>6s}")
    for r in rows:
        print(f"{r['name']:45s} {r['n_train']:>7s} {r['val_TC']:>7s} {r['val_WT']:>7s} {r['val_ET']:>7s} "
              f"{r['val_mean']:>7s} {r['train_hours']:>6s}")

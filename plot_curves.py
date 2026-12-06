#!/usr/bin/env python3
"""Plot training loss and validation Dice from <run>/metrics.csv -> <run>/training_curves.png"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="runs/dynunet_128")
a = ap.parse_args()
rows = list(csv.DictReader(open(Path(a.run) / "metrics.csv")))
ep = [int(r["epoch"]) for r in rows]
loss = [float(r["train_loss"]) for r in rows]
val = [r for r in rows if r["dice_mean"]]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ep, loss)
ax[0].set(xlabel="epoch", ylabel="Dice + BCE loss", title="Training loss")
for k, c in [("dice_TC", "C3"), ("dice_WT", "C2"), ("dice_ET", "C1"), ("dice_mean", "k")]:
    ax[1].plot([int(r["epoch"]) for r in val], [float(r[k]) for r in val], label=k.replace("dice_", ""), color=c)
ax[1].set(xlabel="epoch", ylabel="Dice", title="Validation Dice (no post-processing)")
ax[1].legend()
for x in ax:
    x.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(Path(a.run) / "training_curves.png", dpi=150)
print("saved", Path(a.run) / "training_curves.png")

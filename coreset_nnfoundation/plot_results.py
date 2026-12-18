"""
Step 5: data-efficiency curve: test Dice vs training fraction, k-Center vs random.

Usage:
  python plot_results.py                 # results/*.json -> results/kcenter_vs_random.png + .csv
  python plot_results.py --ref 0.81      # also draw a dashed full-data reference line
"""
import argparse
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--ref", type=float, default=None, help="full-data Dice for a reference line")
ap.add_argument("--metric", default="mean", choices=["mean", "WT", "TC", "ET"])
args = ap.parse_args()

rows = [json.load(open(p)) for p in glob.glob("results/*.json")]
data = {}
for r in rows:
    data.setdefault(r["method"], {})[r["percent"]] = r["test"]["all"][args.metric]

with open("results/kcenter_vs_random.csv", "w") as f:
    f.write("percent,kcenter,random\n")
    for p in sorted({p for d in data.values() for p in d}):
        f.write(f"{p},{data.get('kcenter', {}).get(p, '')},{data.get('random', {}).get(p, '')}\n")

fig, ax = plt.subplots(figsize=(6, 4.2))
style = {"kcenter": ("k-Center (nnFoundation features)", "o", "#1f77b4"),
         "random": ("Random", "s", "#ff7f0e")}
for m, (label, mk, c) in style.items():
    if m in data:
        ps = sorted(data[m])
        ys = [data[m][p] for p in ps]
        ax.plot(ps, ys, marker=mk, color=c, label=label, linewidth=2)
        for p, y in zip(ps, ys):
            ax.annotate(f"{y:.3f}", (p, y), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8, color=c)
if args.ref is not None:
    ax.axhline(args.ref, ls="--", color="gray", label=f"Full data ({args.ref:.2f})")
ax.set_xticks([5, 10, 20, 30])
ax.set_xticklabels(["5%", "10%", "20%", "30%"])
ax.set_xlabel("Training fraction (of 315,280 images)")
ax.set_ylabel(f"Test Dice ({args.metric})")
ax.set_title("2D U-Net on BraTS 2021: k-Center vs Random")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("results/kcenter_vs_random.png", dpi=200)
print(open("results/kcenter_vs_random.csv").read())
print("saved results/kcenter_vs_random.png")

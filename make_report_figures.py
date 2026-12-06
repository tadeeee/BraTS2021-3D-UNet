#!/usr/bin/env python3
"""Render the 4 MRI sequences of selected cases (axial slice with the largest tumor area + coronal FLAIR),
to document data-quality findings (truncated field of view, half-empty FLAIR, unusual contrast).

  python make_report_figures.py BraTS2021_01435 BraTS2021_01416 ...
Output: report_figs/modalities_<id>.png
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

MODS = ["FLAIR", "T1", "T1Gd", "T2"]

ap = argparse.ArgumentParser()
ap.add_argument("ids", nargs="+")
ap.add_argument("--split", default="splits/brats2021_split.json")
ap.add_argument("--audit", default="audit/audit_all.csv")
ap.add_argument("--out", default="report_figs")
a = ap.parse_args()

split = json.loads(Path(a.split).read_text())
cases = {c["id"]: (s, c) for s in ("train", "val", "test") for c in split[s]}
audit = {}
if Path(a.audit).exists():
    with open(a.audit) as f:
        audit = {r["id"]: r for r in csv.DictReader(f)}
out = Path(a.out)
out.mkdir(exist_ok=True)

for cid in a.ids:
    sp, c = cases[cid]
    imgs = [np.asanyarray(nib.load(p).dataobj).astype(np.float32) for p in c["image"]]
    seg = np.asanyarray(nib.load(c["label"]).dataobj)
    wt = seg > 0
    z = int(np.argmax(wt.sum(axis=(0, 1)))) if wt.any() else imgs[0].shape[2] // 2
    y = int(np.argmax(wt.sum(axis=(0, 2)))) if wt.any() else imgs[0].shape[1] // 2
    fig, ax = plt.subplots(1, 6, figsize=(18, 3.6))
    for k, (m, im) in enumerate(zip(MODS, imgs)):
        v = im[im != 0]
        hi = np.percentile(v, 99.5) if v.size else 1
        ax[k].imshow(np.rot90(im[:, :, z]), cmap="gray", vmin=0, vmax=hi)
        cover = (im != 0).sum() / max(np.logical_or.reduce([i != 0 for i in imgs]).sum(), 1)
        ax[k].set_title(f"{m} (axial {z})\nbrain coverage {cover:.0%}", fontsize=9)
    fl = imgs[0]
    hi = np.percentile(fl[fl != 0], 99.5) if (fl != 0).any() else 1
    ax[4].imshow(np.rot90(fl[:, y, :]), cmap="gray", vmin=0, vmax=hi, aspect="auto")
    ax[4].set_title(f"FLAIR (coronal {y})", fontsize=9)
    ax[5].imshow(np.rot90(imgs[2][:, y, :]), cmap="gray", aspect="auto",
                 vmin=0, vmax=np.percentile(imgs[2][imgs[2] != 0], 99.5) if (imgs[2] != 0).any() else 1)
    ax[5].set_title(f"T1Gd (coronal {y})", fontsize=9)
    for x in ax:
        x.axis("off")
    r = audit.get(cid, {})
    note = f"   audit: {r.get('reasons', '')[:110]}" if r else ""
    fig.suptitle(f"{cid} ({sp} split){note}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"modalities_{cid}.png", dpi=110)
    plt.close(fig)
    print("saved", out / f"modalities_{cid}.png")

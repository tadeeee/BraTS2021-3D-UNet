#!/usr/bin/env python3
"""Audit every BraTS case for data-quality problems and flag candidates to drop.

Two kinds of evidence:
  A) model-free checks on the raw NIfTI files (all splits)
  B) optional model-based check: cases the trained U-Net still segments badly
     *on its own training set* (likely label noise / unusual cases)

Outputs (in --out_dir, default audit/):
  audit_all.csv        one row per case with all statistics
  flagged.csv          only flagged cases, with reasons and a severity
  drop_candidates.txt  ids of TRAIN cases with severity "drop" (input for train.py --exclude)

Usage:
  python audit_dataset.py                                   # model-free only
  python audit_dataset.py --train_metrics runs/dynunet_128/eval_train/per_case_metrics.csv
"""
import argparse
import csv
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np

MODS = ["flair", "t1", "t1ce", "t2"]


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def analyse(case):
    r = {"id": case["id"], "split": case["split"]}
    try:
        imgs = [np.asanyarray(nib.load(p).dataobj).astype(np.float32) for p in case["image"]]
        seg = np.asanyarray(nib.load(case["label"]).dataobj).astype(np.int16)
    except Exception as e:  # unreadable / corrupt file
        r["error"] = repr(e)
        return r
    r["error"] = ""
    r["shape_ok"] = all(i.shape == seg.shape for i in imgs)
    r["has_nan"] = any(not np.isfinite(i).all() for i in imgs)
    masks = [i != 0 for i in imgs]
    brain = np.logical_or.reduce(masks)
    r["brain_vox"] = int(brain.sum())
    # agreement of the non-zero (skull-stripped) area between modalities
    r["min_mask_dice"] = float(min(dice(masks[i], masks[j]) for i in range(4) for j in range(i + 1, 4)))
    for m, img, msk in zip(MODS, imgs, masks):
        v = img[brain]
        r[f"{m}_cover"] = float(msk.sum() / max(brain.sum(), 1))  # fraction of brain where modality is non-zero
        r[f"{m}_std"] = float(v.std()) if v.size else 0.0
        r[f"{m}_p99_p50"] = float(np.percentile(v, 99) / (abs(np.percentile(v, 50)) + 1e-6)) if v.size else 0.0
    labels = np.unique(seg).tolist()
    r["labels"] = " ".join(map(str, labels))
    r["bad_label_values"] = bool(set(labels) - {0, 1, 2, 4})
    r["ncr_vox"], r["ed_vox"], r["et_vox"] = int((seg == 1).sum()), int((seg == 2).sum()), int((seg == 4).sum())
    wt = seg > 0
    r["wt_vox"] = int(wt.sum())
    r["label_outside_brain"] = float(np.logical_and(wt, ~brain).sum() / max(wt.sum(), 1))
    r["flair_hash"] = hashlib.md5(imgs[0].tobytes()).hexdigest()
    return r


def robust_z(x):
    x = np.asarray(x, float)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826 + 1e-9
    return (x - med) / mad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="splits/brats2021_split.json")
    ap.add_argument("--out_dir", default="audit")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--train_metrics", default="", help="per_case_metrics.csv from evaluate.py --split_name train")
    ap.add_argument("--train_dice_thr", type=float, default=0.70, help="flag train cases with WT Dice below this")
    a = ap.parse_args()

    split = json.loads(Path(a.split).read_text())
    cases = [dict(c, split=s) for s in ("train", "val", "test") for c in split[s]]
    print(f"auditing {len(cases)} cases with {a.workers} workers ...")
    with Pool(a.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(analyse, cases, chunksize=4), 1):
            rows.append(r)
            if i % 100 == 0:
                print(f"  {i}/{len(cases)}", flush=True)
    rows.sort(key=lambda r: r["id"])
    ok = [r for r in rows if not r["error"]]

    # dataset-level outliers
    bz = robust_z([r["brain_vox"] for r in ok])
    for r, z in zip(ok, bz):
        r["brain_vol_z"] = float(z)
    contrast_z = {m: robust_z([np.log(max(r[f"{m}_p99_p50"], 1e-3)) for r in ok]) for m in MODS}
    for k, r in enumerate(ok):
        r["max_contrast_z"] = float(max(abs(contrast_z[m][k]) for m in MODS))
    hashes = {}
    for r in ok:
        hashes.setdefault(r["flair_hash"], []).append(r["id"])

    train_dice = {}
    if a.train_metrics:
        with open(a.train_metrics) as f:
            for row in csv.DictReader(f):
                train_dice[row["id"]] = float(row["Dice_WT"])

    flagged = []
    for r in rows:
        drop, review, info = [], [], []
        if r["error"]:
            drop.append("unreadable file")
        else:
            if not r["shape_ok"]:
                drop.append("image/label shape mismatch")
            if r["has_nan"]:
                drop.append("NaN/Inf in image")
            if r["bad_label_values"]:
                drop.append(f"unexpected label values ({r['labels']})")
            for m in MODS:
                if r[f"{m}_cover"] < 0.5 or r[f"{m}_std"] < 1e-3:
                    drop.append(f"{m} empty/constant (cover {r[f'{m}_cover']:.2f})")
            if r["min_mask_dice"] < 0.85:
                review.append(f"modalities' brain masks disagree (dice {r['min_mask_dice']:.2f}) - registration/skull-strip?")
            if r["label_outside_brain"] > 0.01:
                review.append(f"{100 * r['label_outside_brain']:.1f}% of tumor label lies outside the brain")
            if r["wt_vox"] == 0:
                review.append("no tumor in label")
            elif r["wt_vox"] < 1000:
                review.append(f"very small tumor ({r['wt_vox']} voxels)")
            if abs(r["brain_vol_z"]) > 4:
                review.append(f"unusual brain volume (robust z {r['brain_vol_z']:.1f})")
            if r["max_contrast_z"] > 5:
                review.append(f"unusual intensity contrast (robust z {r['max_contrast_z']:.1f})")
            if len(hashes[r["flair_hash"]]) > 1:
                review.append("identical FLAIR to " + ",".join(x for x in hashes[r["flair_hash"]] if x != r["id"]))
            if r["et_vox"] == 0 and r["wt_vox"] > 0:
                info.append("no enhancing tumor (normal for low-grade glioma, keep)")
        if r["id"] in train_dice and train_dice[r["id"]] < a.train_dice_thr:
            review.append(f"model fails on its own training case (WT Dice {train_dice[r['id']]:.2f}) - possible label noise")
        r["train_wt_dice"] = train_dice.get(r["id"], "")
        sev = "drop" if drop else ("review" if review else ("info" if info else ""))
        r["severity"] = sev
        r["reasons"] = "; ".join(drop + review + info)
        if sev:
            flagged.append(r)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("id", "split", "severity", "reasons"), k))
    for name, data in [("audit_all.csv", rows), ("flagged.csv", [r for r in flagged if r["severity"] != "info"])]:
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(data)
    drop_train = [r["id"] for r in flagged if r["severity"] == "drop" and r["split"] == "train"]
    review_train = [r["id"] for r in flagged if r["severity"] == "review" and r["split"] == "train"]
    (out / "drop_candidates.txt").write_text("\n".join(drop_train) + ("\n" if drop_train else ""))
    (out / "review_candidates_train.txt").write_text("\n".join(review_train) + ("\n" if review_train else ""))

    n = lambda s, sp=None: sum(1 for r in flagged if r["severity"] == s and (sp is None or r["split"] == sp))
    print(f"\nflagged: drop={n('drop')}  review={n('review')}  info(no ET)={n('info')}")
    for sp in ("train", "val", "test"):
        print(f"  {sp:5s}: drop={n('drop', sp)}  review={n('review', sp)}")
    print("\ncases to drop / review:")
    for r in flagged:
        if r["severity"] in ("drop", "review"):
            print(f"  [{r['severity']:6s}] {r['id']} ({r['split']}): {r['reasons']}")
    print(f"\nresults in {out}/")


if __name__ == "__main__":
    main()

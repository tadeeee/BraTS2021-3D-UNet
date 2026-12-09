#!/usr/bin/env python3
"""Package the fixed test set (125 studies) and the model's prediction masks for sharing.

Output folder (default: deliverables/test_predictions/):
  test_cases.csv         case id, the 5 original file names, prediction file name, per-case Dice / HD95
  split_ids/train.txt    1,001 training case ids   (one id per line)
  split_ids/val.txt        125 validation case ids
  split_ids/test.txt       125 test case ids  (the fixed test set)
  predictions/<id>_pred.nii.gz   label maps with BraTS values 0/1/2/4, same grid and header as the input
  README.txt             label convention, model and inference settings, summary metrics
and a zip of the whole folder next to it.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

MODS = ["flair", "t1", "t1ce", "t2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="splits/brats2021_split.json")
    ap.add_argument("--eval_dir", default="runs/dynunet_128/eval_test",
                    help="evaluate.py output folder that contains preds/ and per_case_metrics.csv")
    ap.add_argument("--out", default="deliverables/test_predictions")
    ap.add_argument("--settings", default="brain-box inference + CC cleanup (0.1) + small-ET removal (<500 voxels) + 8-flip TTA",
                    help="inference settings used to produce the predictions (written to README.txt)")
    a = ap.parse_args()

    split = json.loads(Path(a.split).read_text())
    ev = Path(a.eval_dir)
    out = Path(a.out)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "split_ids").mkdir(exist_ok=True)

    for s in ("train", "val", "test"):
        (out / "split_ids" / f"{s}.txt").write_text("\n".join(c["id"] for c in split[s]) + "\n")
    print("split sizes:", {s: len(split[s]) for s in ("train", "val", "test")})

    metrics = {}
    mpath = ev / "per_case_metrics.csv"
    if mpath.exists():
        with open(mpath) as f:
            metrics = {r["id"]: r for r in csv.DictReader(f)}

    rows, missing, problems = [], [], []
    for c in split["test"]:
        cid = c["id"]
        src = ev / "preds" / f"{cid}_pred.nii.gz"
        if not src.exists():
            missing.append(cid)
            continue
        pred = nib.load(str(src))
        ref = nib.load(c["label"])
        lab = np.unique(np.asanyarray(pred.dataobj))
        if pred.shape != ref.shape or not np.allclose(pred.affine, ref.affine) or not set(lab.tolist()) <= {0, 1, 2, 4}:
            problems.append(f"{cid}: shape {pred.shape} vs {ref.shape}, labels {lab.tolist()}")
        shutil.copy2(src, out / "predictions" / src.name)
        row = {"case_id": cid}
        row.update({f"{m}_file": Path(p).name for m, p in zip(MODS, c["image"])})
        row["label_file"] = Path(c["label"]).name
        row["prediction_file"] = src.name
        m = metrics.get(cid, {})
        for r in ("WT", "TC", "ET"):
            for k in ("Dice", "HD95"):
                v = m.get(f"{k}_{r}", "")
                row[f"{k}_{r}"] = f"{float(v):.4f}" if v != "" else ""
        rows.append(row)

    with open(out / "test_cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summ = ""
    sp = ev / "summary.json"
    if sp.exists():
        s = json.loads(sp.read_text())
        summ = "\n".join(
            f"  {r}: Dice mean {s[f'Dice_{r}']['mean']:.4f} (median {s[f'Dice_{r}']['median']:.4f}), "
            f"HD95 median {s[f'HD95_{r}']['median']:.2f} mm" for r in ("ET", "TC", "WT"))
    (out / "README.txt").write_text(f"""BraTS 2021 Task 1 - fixed test set (125 studies) and 3D U-Net prediction masks
Author: Tadeh Ghahremanians - code: https://github.com/tadeeee/BraTS2021-3D-UNet

Split: patient-level 80/10/10 split of the 1,251 labelled BraTS 2021 training cases, random seed 42
(prepare_split.py). Case ids per subset are in split_ids/ (train 1,001 / val 125 / test 125).

test_cases.csv: one row per test study - original file names of the 4 MRI sequences and the reference
segmentation (as in the BraTS 2021 release), the prediction file, and per-case Dice / HD95 (mm).

predictions/<case_id>_pred.nii.gz: predicted label map on the same 240x240x155 grid and with the same
NIfTI header as the input images. Label values follow BraTS: 0 background, 1 necrotic / non-enhancing
tumor core (NCR), 2 peritumoral edema (ED), 4 enhancing tumor (ET).
Regions: WT = 1+2+4, TC = 1+4, ET = 4.

Model: MONAI DynUNet (nnU-Net-style 3D U-Net, 31.2 M parameters), epoch-50 checkpoint.
Inference: {a.settings}.

Summary on the 125 test studies:
{summ}
""")
    zip_path = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
    print(f"test cases written: {len(rows)} / {len(split['test'])}")
    if missing:
        print(f"[WARN] {len(missing)} predictions missing (re-run evaluate.py without --no_save_preds):", missing[:10])
    if problems:
        print("[WARN] problems:", *problems, sep="\n  ")
    print(f"folder: {out}\nzip   : {zip_path}")


if __name__ == "__main__":
    main()

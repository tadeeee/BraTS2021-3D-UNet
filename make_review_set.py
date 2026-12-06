#!/usr/bin/env python3
"""Pick training cases for visual review from audit/audit_all.csv and build a mini split to render them."""
import csv, json, shutil
from pathlib import Path

rows = list(csv.DictReader(open("audit/audit_all.csv")))
split = json.load(open("splits/brats2021_split.json"))
by_id = {c["id"]: c for c in split["train"]}

print("severity counts per split:")
for sp in ("train", "val", "test"):
    sev = [r["severity"] for r in rows if r["split"] == sp]
    print(f"  {sp:5s} drop={sev.count('drop')} review={sev.count('review')} info={sev.count('info')}")

pick = []
for r in rows:
    if r["split"] != "train" or r["severity"] not in ("drop", "review"):
        continue
    d = float(r["train_wt_dice"]) if r["train_wt_dice"] else 1.0
    model_free = any(k in r["reasons"] for k in ("empty", "NaN", "mismatch", "unexpected", "disagree",
                                                   "outside the brain", "no tumor", "small tumor",
                                                   "unusual", "identical"))
    if r["severity"] == "drop" or model_free or d < 0.30:
        pick.append((d, r["id"], r["reasons"]))
pick.sort()
print(f"\n{len(pick)} training cases selected for visual review:")
for d, cid, why in pick:
    print(f"  {cid}  train WT Dice {d:.2f}  | {why}")

Path("audit/review_ids.txt").write_text("\n".join(c for _, c, _ in pick) + "\n")
Path("splits").mkdir(exist_ok=True)
json.dump({"train": [by_id[c] for _, c, _ in pick], "val": [], "test": []}, open("splits/review.json", "w"), indent=1)
Path("runs/review").mkdir(parents=True, exist_ok=True)
shutil.copy("runs/dynunet_128/best.pt", "runs/review/best.pt")
print("\nnext: python evaluate.py --ckpt runs/review/best.pt --split splits/review.json "
      "--split_name train --cc 0.1 --n_png 100 --no_save_preds")

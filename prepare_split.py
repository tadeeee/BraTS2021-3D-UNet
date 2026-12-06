#!/usr/bin/env python3
"""Scan the extracted BraTS 2021 Task 1 data, sanity-check it, and write a fixed
train/val/test split (default 80/10/10) to a JSON file.

Expected case layout (any depth under --data_root):
    BraTS2021_00000/
        BraTS2021_00000_flair.nii.gz
        BraTS2021_00000_t1.nii.gz
        BraTS2021_00000_t1ce.nii.gz
        BraTS2021_00000_t2.nii.gz
        BraTS2021_00000_seg.nii.gz
"""
import argparse
import json
import random
from pathlib import Path

MODALITIES = ["flair", "t1", "t1ce", "t2"]


def find_cases(root: Path):
    cases = []
    for seg in sorted(root.rglob("*_seg.nii.gz")):
        case_id = seg.name[: -len("_seg.nii.gz")]
        folder = seg.parent
        imgs = [folder / f"{case_id}_{m}.nii.gz" for m in MODALITIES]
        missing = [str(p.name) for p in imgs if not p.exists()]
        if missing:
            print(f"[WARN] {case_id}: missing {missing} -> skipped")
            continue
        cases.append({"id": case_id, "image": [str(p) for p in imgs], "label": str(seg)})
    # de-duplicate (in case the same case was extracted twice)
    uniq = {c["id"]: c for c in cases}
    return [uniq[k] for k in sorted(uniq)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="folder containing extracted BraTS2021 cases")
    ap.add_argument("--out", default="splits/brats2021_split.json")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--test_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check", type=int, default=5, help="load N random cases and print shapes/labels (0 = skip)")
    args = ap.parse_args()

    cases = find_cases(Path(args.data_root).expanduser())
    print(f"Found {len(cases)} complete cases (BraTS 2021 training set should have 1251).")
    if not cases:
        raise SystemExit("No cases found. Did you extract BraTS2021_Training_Data.tar?")

    if args.check > 0:
        import nibabel as nib
        import numpy as np
        for c in random.Random(0).sample(cases, min(args.check, len(cases))):
            seg = np.asanyarray(nib.load(c["label"]).dataobj)
            img = nib.load(c["image"][0])
            print(f"  {c['id']}: shape={img.shape} spacing={img.header.get_zooms()} labels={np.unique(seg).tolist()}")

    rng = random.Random(args.seed)
    ids = list(range(len(cases)))
    rng.shuffle(ids)
    n_val = int(round(len(ids) * args.val_frac))
    n_test = int(round(len(ids) * args.test_frac))
    split = {
        "seed": args.seed,
        "test": [cases[i] for i in ids[:n_test]],
        "val": [cases[i] for i in ids[n_test:n_test + n_val]],
        "train": [cases[i] for i in ids[n_test + n_val:]],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=1))
    print(f"train={len(split['train'])} val={len(split['val'])} test={len(split['test'])} -> {out}")


if __name__ == "__main__":
    main()

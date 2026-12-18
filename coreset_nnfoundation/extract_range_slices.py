"""
Step 1: extract axial slices 47..116 (median range) for the 1126 train+val patients,
one file per (patient, slice, modality).

Output:
  range_slices/BraTS2021_00056-slice_49-flair.npz   (image: 240x240 float16, mask: 240x240 uint8)
  all_images.txt      -> 1126 x 70 x 4 = 315,280 image names
  trainval_patients.txt -> the 1126 patient ids used
Run from the FiveBrane folder (the one that contains data/).
"""
import glob
import os
import numpy as np
import nibabel as nib

TEST_LIST = os.path.expanduser("~/github/BraTS2021-3D-UNet/splits/ids/test.txt")
DATA = "data"
OUT = "range_slices"
MODS = ["flair", "t1", "t1ce", "t2"]
Z_MIN, Z_MAX = 47, 116          # median range, inclusive -> 70 slices

os.makedirs(OUT, exist_ok=True)


def zscore(vol):
    brain = vol > 0
    if brain.sum() == 0:
        return vol
    m, s = vol[brain].mean(), vol[brain].std() + 1e-8
    out = np.zeros_like(vol)
    out[brain] = (vol[brain] - m) / s
    return out


# ---- patients: everything except the fixed 125 test patients ----
with open(TEST_LIST) as f:
    test_ids = {os.path.basename(line.strip().rstrip("/")) for line in f if line.strip()}
all_ids = sorted(os.path.basename(d) for d in glob.glob(f"{DATA}/BraTS2021_*") if os.path.isdir(d))
missing = [t for t in test_ids if t not in all_ids]
trainval = [p for p in all_ids if p not in test_ids]

print(f"all patients: {len(all_ids)}   test: {len(test_ids)}   train+val: {len(trainval)}")
if missing:
    print("WARNING: test ids not found in data/:", missing[:5], "...")
if len(trainval) != 1126:
    print("WARNING: expected 1126 train+val patients")

with open("trainval_patients.txt", "w") as f:
    f.write("\n".join(trainval) + "\n")

# ---- extraction ----
names = []
for i, pid in enumerate(trainval):
    pdir = f"{DATA}/{pid}"
    seg = np.asarray(nib.load(f"{pdir}/{pid}_seg.nii.gz").dataobj).astype(np.uint8)
    for m in MODS:
        vol = zscore(nib.load(f"{pdir}/{pid}_{m}.nii.gz").get_fdata(dtype=np.float32))
        for z in range(Z_MIN, Z_MAX + 1):
            name = f"{pid}-slice_{z}-{m}"
            np.savez_compressed(f"{OUT}/{name}.npz",
                                image=vol[:, :, z].astype(np.float16),
                                mask=seg[:, :, z])
            names.append(name)
    print(f"[{i+1}/{len(trainval)}] {pid}", flush=True)

with open("all_images.txt", "w") as f:
    f.write("\n".join(names) + "\n")
print("TOTAL images:", len(names))

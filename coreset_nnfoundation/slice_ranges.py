import glob, os
import numpy as np, nibabel as nib, pandas as pd

rows = []
for pdir in sorted(d for d in glob.glob("data/BraTS2021_*") if os.path.isdir(d)):
    pid = os.path.basename(pdir)
    seg = np.asarray(nib.load(f"{pdir}/{pid}_seg.nii.gz").dataobj)
    idx = np.where(np.any(seg > 0, axis=(0, 1)))[0]
    rows.append([pid, idx.min(), idx.max(), len(idx)])

r = pd.DataFrame(rows, columns=["patient_id", "min", "max", "count"])
r["N_slice"] = r["max"] - r["min"] + 1
r.to_csv("slice_ranges.csv", index=False)

print(r.head(10))
print("Patients:", len(r))
print("Sum N_slice:", r["N_slice"].sum(), " x4 =", 4 * r["N_slice"].sum())
print("N_slice min/mean/max:", r["N_slice"].min(), round(r["N_slice"].mean(), 1), r["N_slice"].max())
print("Patients with gaps:", (r["N_slice"] > r["count"]).sum())

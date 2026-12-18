"""
Export nnFoundation-CNN features together with image names, for other selection
methods (GraphCut, etc.). Run from the FiveBrane folder.

Output:
  features/nnFoundationCNN_features.npz   names (315280,), features (315280, 1024) float16
  features/feature_index.csv              row, image_name, patient_id, slice, modality
"""
import csv
import numpy as np

names = [l.strip() for l in open("features/feature_names.txt") if l.strip()]
X = np.load("features/features.npy")
assert len(names) == len(X), f"{len(names)} names vs {len(X)} rows"

np.savez("features/nnFoundationCNN_features.npz", names=np.array(names), features=X)

with open("features/feature_index.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["row", "image_name", "patient_id", "slice", "modality"])
    for i, n in enumerate(names):
        pid, rest = n.split("-slice_")
        z, mod = rest.split("-")
        w.writerow([i, n, pid, int(z), mod])

print("features:", X.shape, X.dtype)
print("first row:", names[0], X[0, :5])
print("saved features/nnFoundationCNN_features.npz and features/feature_index.csv")

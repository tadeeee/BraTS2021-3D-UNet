#!/usr/bin/env python3
"""Step 1 of K-Center core-set selection: one feature vector per training study (no labels used).

Encoder: ResNet-18 pre-trained on ImageNet (torchvision), frozen. For every study, axial slices that
contain brain (every --stride-th) are passed through the encoder for each MRI modality separately
(FLAIR, T1, T1ce, T2; grey value copied to 3 channels), giving a 512-d vector per slice and modality.
Feature down-sampling WITHOUT PCA: the slice vectors are pooled over slices -> 4 x 512 = 2,048-d per study.
Both pooling variants are saved: mean vector (used by default) and median vector.

  python coreset/extract_features.py                  # -> coresets/features_resnet18.npz  (~20-30 min)
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="splits/brats2021_split.json")
ap.add_argument("--out", default="coresets/features_resnet18.npz")
ap.add_argument("--stride", type=int, default=2, help="use every n-th brain slice")
ap.add_argument("--size", type=int, default=224)
ap.add_argument("--num_workers", type=int, default=6)
a = ap.parse_args()

try:
    import torchvision
except ImportError:
    raise SystemExit("torchvision is missing in this env: pip install torchvision==0.20.1 (matches torch 2.5.1)")

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Studies(Dataset):
    def __init__(self, cases):
        self.cases = cases

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, i):
        c = self.cases[i]
        vol = np.stack([np.asanyarray(nib.load(p).dataobj).astype(np.float32) for p in c["image"]])  # 4,H,W,D
        brain = (vol > 0).any(0)
        area = brain.sum((0, 1))
        zs = np.where(area > 0.01 * brain.shape[0] * brain.shape[1])[0][:: a.stride]
        for m in range(4):  # z-score inside the brain, clip, map to [0, 1]
            v = vol[m][brain]
            vol[m] = np.where(brain, np.clip((vol[m] - v.mean()) / (v.std() + 1e-6), -3, 3) / 6 + 0.5, 0)
        x = torch.from_numpy(vol[:, :, :, zs]).permute(3, 0, 1, 2).contiguous()  # S,4,H,W
        return c["id"], x


cases = json.loads(Path(a.split).read_text())["train"]
dev = torch.device("cuda")
net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
net.fc = torch.nn.Identity()
net = net.to(dev).eval()

ids, f_mean, f_median = [], [], []
dl = DataLoader(Studies(cases), batch_size=None, num_workers=a.num_workers)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for cid, x in tqdm(dl, desc="studies"):
        s = x.shape[0]
        x = x.reshape(s * 4, 1, *x.shape[2:]).to(dev)
        x = F.interpolate(x, size=(a.size, a.size), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        x = (x - MEAN.to(dev)) / STD.to(dev)
        f = torch.cat([net(x[i:i + 256]) for i in range(0, len(x), 256)]).float().reshape(s, 4 * 512)
        ids.append(cid)
        f_mean.append(f.mean(0).cpu().numpy())
        f_median.append(f.median(0).values.cpu().numpy())

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.savez(a.out, ids=np.array(ids), mean=np.stack(f_mean), median=np.stack(f_median))
print(f"saved {a.out}: {len(ids)} studies x {f_mean[0].shape[0]} features (mean and median pooling)")

"""
Step 2: per-slice features with the frozen nnFoundation-CNN encoder (ResEnc-L).

For every (patient, modality) the whole 3D volume goes through the encoder ONCE.
For each encoder stage the feature map is average-pooled over the two in-plane
axes, interpolated along z back to the original number of slices, and the slices
47..116 are kept. Stage vectors are concatenated -> one vector per 2D image
(downsampling by pooling, no PCA).

Output (in FiveBrane/):
  features/features.npy      float16, shape (315280, D), same order as feature_names.txt
  features/feature_names.txt BraTS2021_00056-slice_49-flair ...

Usage:
  python extract_features.py --check      # one patient only: loads weights, prints shapes, time, VRAM
  python extract_features.py              # all 1126 patients
"""
import argparse
import os
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder

CKPT = "models/nnFoundationCNN/checkpoint_final.pth"
DATA = "data"
PATIENTS = "trainval_patients.txt"
OUT_DIR = "features"
MODS = ["flair", "t1", "t1ce", "t2"]
Z_MIN, Z_MAX = 47, 116
USE_LAST = 4                   # use the last 4 encoder stages (e.g. stride 4, 8, 16, 32)


# ---------------------------------------------------------------- model
def build_encoder(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["network_weights"]
    enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}

    # infer architecture from the weights
    stage_ids = sorted({int(k.split(".")[1]) for k in enc_sd if k.startswith("stages.")})
    n_stages = len(stage_ids)
    features, n_blocks = [], []
    for s in stage_ids:
        pre = f"stages.{s}.blocks."
        blocks = sorted({int(k[len(pre):].split(".")[0]) for k in enc_sd if k.startswith(pre)})
        n_blocks.append(len(blocks))
        features.append(enc_sd[f"{pre}0.conv1.conv.weight"].shape[0])
    conv_bias = any(k.endswith("conv.bias") for k in enc_sd)
    stem_ch = enc_sd["stem.convs.0.conv.weight"].shape[0]
    print(f"inferred: n_stages={n_stages} features={features} blocks={n_blocks} "
          f"conv_bias={conv_bias} stem={stem_ch}")

    enc = ResidualEncoder(
        input_channels=1,
        n_stages=n_stages,
        features_per_stage=features,
        conv_op=nn.Conv3d,
        kernel_sizes=[[3, 3, 3]] * n_stages,
        strides=[[1, 1, 1]] + [[2, 2, 2]] * (n_stages - 1),
        n_blocks_per_stage=n_blocks,
        conv_bias=conv_bias,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        return_skips=True,
        stem_channels=stem_ch,
    )
    missing, unexpected = enc.load_state_dict(enc_sd, strict=False)
    missing = [k for k in missing if "all_modules" not in k]
    unexpected = [k for k in unexpected if "all_modules" not in k]
    if missing or unexpected:
        print("MISSING keys:", missing[:10])
        print("UNEXPECTED keys:", unexpected[:10])
        raise SystemExit("Weights do not match the built encoder - send this output.")
    print("encoder weights loaded OK")
    return enc, features


# ---------------------------------------------------------------- data
def load_volume(path):
    """nnFoundation convention: z-score over the whole volume (use_mask_for_norm=False)."""
    v = nib.load(path).get_fdata(dtype=np.float32)
    v = (v - v.mean()) / (v.std() + 1e-8)
    return v


def pad_to(v, mult=32):
    pads = [(0, (-s) % mult) for s in v.shape]
    return np.pad(v, pads, mode="constant", constant_values=v.min()), v.shape


@torch.no_grad()
def slice_features(enc, vol, device, stages, mult):
    padded, orig_shape = pad_to(vol, mult)
    x = torch.from_numpy(padded)[None, None].to(device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        skips = enc(x)
    depth_pad = padded.shape[2]
    vecs = []
    for s in stages:
        f = skips[s].float()                              # (1, C, X', Y', Z')
        f = f.mean(dim=(2, 3))                            # (1, C, Z')  pool in-plane
        f = F.interpolate(f, size=depth_pad, mode="linear", align_corners=False)
        vecs.append(f[0, :, Z_MIN:Z_MAX + 1])             # (C, 70)
    return torch.cat(vecs, 0).T.cpu().numpy()            # (70, D)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    enc, feats = build_encoder(CKPT)
    enc = enc.to(device).eval()
    stages = list(range(len(feats)))[-USE_LAST:]
    mult = 2 ** (len(feats) - 1)
    dim = sum(feats[s] for s in stages)
    print("using stages", stages, "pad multiple", mult)

    with open(PATIENTS) as f:
        patients = [l.strip() for l in f if l.strip()]
    if args.check:
        patients = patients[:1]
    n_per = len(MODS) * (Z_MAX - Z_MIN + 1)
    total = len(patients) * n_per
    print(f"patients: {len(patients)}  images: {total}  feature dim: {dim}")

    os.makedirs(OUT_DIR, exist_ok=True)
    tag = "_check" if args.check else ""
    feats_out = np.lib.format.open_memmap(f"{OUT_DIR}/features{tag}.npy", mode="w+",
                                          dtype=np.float16, shape=(total, dim))
    names = []
    row = 0
    t0 = time.time()
    for i, pid in enumerate(patients):
        for m in MODS:
            vol = load_volume(f"{DATA}/{pid}/{pid}_{m}.nii.gz")
            fv = slice_features(enc, vol, device, stages, mult)
            feats_out[row:row + len(fv)] = fv.astype(np.float16)
            row += len(fv)
            names += [f"{pid}-slice_{z}-{m}" for z in range(Z_MIN, Z_MAX + 1)]
        if (i + 1) % 10 == 0 or args.check:
            el = time.time() - t0
            eta = el / (i + 1) * (len(patients) - i - 1)
            print(f"[{i+1}/{len(patients)}] {el/60:.1f} min, ETA {eta/60:.1f} min", flush=True)

    feats_out.flush()
    with open(f"{OUT_DIR}/feature_names{tag}.txt", "w") as f:
        f.write("\n".join(names) + "\n")
    print("saved", row, "feature vectors")
    if args.check:
        a = np.asarray(feats_out[:row], dtype=np.float32)
        print("shape:", a.shape, " any NaN:", np.isnan(a).any(),
              " mean/std:", round(float(a.mean()), 4), round(float(a.std()), 4))
        if device.type == "cuda":
            print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()

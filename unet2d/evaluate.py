#!/usr/bin/env python3
"""Evaluate a trained checkpoint on the held-out split (default: test).

Outputs in <out_dir>/eval_<split>/:
  per_case_metrics.csv   Dice, HD95, sensitivity, specificity for ET/TC/WT per case
  summary.json           mean / std / median per metric (BraTS conventions for empty regions)
  preds/<id>_pred.nii.gz label maps with BraTS values {0,1,2,4}
  png/<id>.png           FLAIR + ground truth vs prediction overlay (first --n_png cases)
"""
import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.metrics import compute_hausdorff_distance
from tqdm import tqdm

from common import REGIONS, build_model, get_transforms, regions_to_brats_labels

HD95_EMPTY_PENALTY = 373.13  # value used by BraTS when exactly one of pred/gt is empty


def region_metrics(p: np.ndarray, g: np.ndarray):
    p, g = p.astype(bool), g.astype(bool)
    tp = np.logical_and(p, g).sum()
    fp = np.logical_and(p, ~g).sum()
    fn = np.logical_and(~p, g).sum()
    tn = p.size - tp - fp - fn
    if g.sum() == 0 and p.sum() == 0:
        return 1.0, 0.0, 1.0, 1.0
    if g.sum() == 0 or p.sum() == 0:
        dice, hd = 0.0, HD95_EMPTY_PENALTY
    else:
        dice = 2 * tp / (2 * tp + fp + fn)
        hd = float(compute_hausdorff_distance(
            torch.from_numpy(p)[None, None].float(), torch.from_numpy(g)[None, None].float(),
            include_background=True, percentile=95).item())
    sens = tp / (tp + fn) if (tp + fn) else 1.0
    spec = tn / (tn + fp) if (tn + fp) else 1.0
    return float(dice), hd, float(sens), float(spec)


def _grow(lo, hi, size, n):
    """Enlarge [lo, hi) symmetrically to at least `size`, staying inside [0, n)."""
    size = max(hi - lo, size)
    lo = min(max((lo + hi) // 2 - size // 2, 0), n - size)
    return lo, lo + size


def brain_box(x, roi, margin):
    """Bounding box of the brain (+margin), enlarged to at least the ROI size where the volume allows.
    Inference on this crop matches training, where patches were sampled from brain-cropped volumes."""
    brain = (x[0].abs().sum(0) > 0)
    sl = []
    for d in range(3):
        other = tuple(i for i in range(3) if i != d)
        nz = torch.nonzero(brain.sum(dim=other) > 0).flatten()
        n = brain.shape[d]
        if nz.numel() == 0:
            sl.append(slice(0, n))
            continue
        lo, hi = max(int(nz[0]) - margin, 0), min(int(nz[-1]) + 1 + margin, n)
        lo, hi = _grow(lo, hi, min(roi[d], n), n)
        sl.append(slice(lo, hi))
    return tuple(sl)


def save_png(path, flair, gt_lab, pr_lab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    z = int(np.argmax((gt_lab > 0).sum(axis=(0, 1)))) if gt_lab.any() else flair.shape[2] // 2
    cmap = ListedColormap([(0, 0, 0, 0), (1, 0, 0, 0.5), (0, 1, 0, 0.5), (1, 1, 0, 0.6)])  # NCR red, ED green, ET yellow
    def idx(lab):
        m = np.zeros_like(lab, dtype=np.uint8)
        m[lab == 1], m[lab == 2], m[lab == 4] = 1, 2, 3
        return m
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.4))
    for a_, title, lab in zip(ax, ["FLAIR", "Ground truth", "U-Net prediction"], [None, gt_lab, pr_lab]):
        a_.imshow(np.rot90(flair[:, :, z]), cmap="gray")
        if lab is not None:
            a_.imshow(np.rot90(idx(lab)[:, :, z]), cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
        a_.set_title(title)
        a_.axis("off")
    fig.suptitle(f"{Path(path).stem}  axial slice {z}   (red NCR, green ED, yellow ET)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/dynunet_128/best.pt")
    ap.add_argument("--split", default="splits/brats2021_split.json")
    ap.add_argument("--split_name", default="test", choices=["test", "val", "train"])
    ap.add_argument("--max_cases", type=int, default=0)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--tta", action="store_true", help="flip test-time augmentation (8 flips, slower)")
    ap.add_argument("--et_min", type=int, default=0,
                    help="if predicted ET has fewer voxels than this, relabel it as NCR (common BraTS trick, e.g. 500)")
    ap.add_argument("--n_png", type=int, default=10)
    ap.add_argument("--crop_brain", action="store_true",
                    help="run inference on the brain bounding box only (same input distribution as training)")
    ap.add_argument("--margin", type=int, default=8, help="voxels added around the brain box for --crop_brain")
    ap.add_argument("--cc", type=float, default=0.0,
                    help="connected-component cleanup of WT: drop components smaller than this fraction "
                         "of the largest one (e.g. 0.1); TC/ET are then restricted to the kept WT")
    ap.add_argument("--png_ids", nargs="*", default=[], help="also save PNGs for these case ids")
    ap.add_argument("--no_brain_mask", action="store_true",
                    help="do not zero predictions outside the brain (voxels where all 4 MRI channels are 0)")
    ap.add_argument("--no_save_preds", action="store_true")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = build_model(ck["arch"], **ck.get("model_kwargs", {})).to(dev).eval()
    model.load_state_dict(ck["model"])
    roi = ck["roi"]
    sw_batch = 64 if roi[-1] == 1 else 4   # 2D models use (H, W, 1) windows: many per batch
    print(f"loaded {a.ckpt} (arch {ck['arch']}, epoch {ck['epoch'] + 1})")

    cases = json.loads(Path(a.split).read_text())[a.split_name]
    if a.max_cases:
        cases = cases[: a.max_cases]
    out = Path(a.ckpt).parent / f"eval_{a.split_name}"
    (out / "preds").mkdir(parents=True, exist_ok=True)
    (out / "png").mkdir(exist_ok=True)
    tf = get_transforms(roi, train=False)

    flips = [()] if not a.tta else [(), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)]
    rows = []
    for i, c in enumerate(tqdm(cases, desc=f"eval {a.split_name}")):
        d = tf({"image": c["image"], "label": c["label"]})
        x = d["image"][None].to(dev)
        gt = d["label"].numpy().astype(bool)
        sl = brain_box(x, roi, a.margin) if a.crop_brain else (slice(None),) * 3
        xc = x[(..., *sl)]
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pc = 0
            for f in flips:
                xi = torch.flip(xc, f) if f else xc
                p = torch.sigmoid(sliding_window_inference(xi, roi, sw_batch, model, overlap=a.overlap).float())
                pc = pc + (torch.flip(p, f) if f else p)
            pc = pc / len(flips)
        prob = torch.zeros((1, 3) + tuple(x.shape[2:]), device=pc.device)
        prob[(..., *sl)] = pc
        pred = (prob[0] > 0.5).cpu().numpy()
        if not a.no_brain_mask:
            brain = (x[0].abs().sum(0) > 0).cpu().numpy()
            pred &= brain[None]
        if a.cc > 0 and pred[1].any():
            from scipy import ndimage
            lab, n = ndimage.label(pred[1], structure=np.ones((3, 3, 3)))
            if n > 1:
                sizes = np.bincount(lab.ravel())[1:]
                keep = np.flatnonzero(sizes >= a.cc * sizes.max()) + 1
                wt = np.isin(lab, keep)
                pred[1] = wt
                pred[0] &= wt
                pred[2] &= pred[0]
        if a.et_min and pred[2].sum() < a.et_min:
            pred[2] = False  # ET -> NCR (TC unchanged)

        row = {"id": c["id"]}
        for r_i, r in enumerate(REGIONS):
            dsc, hd, se, sp = region_metrics(pred[r_i], gt[r_i])
            row.update({f"Dice_{r}": dsc, f"HD95_{r}": hd, f"Sens_{r}": se, f"Spec_{r}": sp})
        rows.append(row)

        ref = nib.load(c["image"][0])  # flair: keep the original affine/header
        pr_lab = regions_to_brats_labels(pred)
        if not a.no_save_preds:
            nib.save(nib.Nifti1Image(pr_lab, ref.affine, ref.header), out / "preds" / f"{c['id']}_pred.nii.gz")
        if i < a.n_png or c["id"] in a.png_ids:
            gt_lab = np.asanyarray(nib.load(c["label"]).dataobj).astype(np.uint8)
            save_png(out / "png" / f"{c['id']}.png", np.asanyarray(ref.dataobj), gt_lab, pr_lab)

    keys = [k for k in rows[0] if k != "id"]
    with open(out / "per_case_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id"] + keys)
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=float)
        summary[k] = {"mean": float(v.mean()), "std": float(v.std()), "median": float(np.median(v))}
    summary["n_cases"] = len(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    print(f"\n{a.split_name} set, n={len(rows)}")
    print(f"{'':6s}{'Dice':>16s}{'HD95 (mm)':>18s}")
    for r in ["ET", "TC", "WT"]:
        dm, hm = summary[f"Dice_{r}"], summary[f"HD95_{r}"]
        print(f"{r:6s}{dm['mean']:8.4f} ± {dm['std']:.3f}{hm['mean']:10.2f} ± {hm['std']:.2f}")
    print("median HD95: " + "  ".join(f"{r} {summary[f'HD95_{r}']['median']:.2f}" for r in ["ET", "TC", "WT"]))
    print("median Dice: " + "  ".join(f"{r} {summary[f'Dice_{r}']['median']:.4f}" for r in ["ET", "TC", "WT"]))
    worst = sorted(rows, key=lambda r: r["Dice_WT"])[:5]
    print("worst WT cases: " + ", ".join(f"{r['id']} ({r['Dice_WT']:.3f})" for r in worst))
    print(f"results in {out}")


if __name__ == "__main__":
    main()

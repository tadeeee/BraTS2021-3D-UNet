"""
Step 4: plain 2D U-Net (PyTorch only, no MONAI) trained on each core-set,
evaluated on the fixed 125 test patients.

Data:
  coreset/<method>_<p>_train.txt / _val.txt   image names (from kcenter_select.py)
  range_slices/<name>.npz                      image (240x240) + mask (240x240), labels 0,1,2,4
Test:
  the 125 patients in TEST_LIST, slices 47..116, all 4 modalities (35,000 images).
  They are extracted once into range_slices/ on the first run (--prepare-test).

Usage:
  python train_unet.py --prepare-test                 # once: extract the test slices
  python train_unet.py --method kcenter --percent 5   # one run
  python train_unet.py --all                          # all 8 runs (kcenter/random x 5/10/20/30)
Results: results/<method>_<p>.json  (+ best model in results/<method>_<p>.pt)
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SLICES = "range_slices"
CORESET = "coreset"
RESULTS = "results"
TEST_LIST = os.path.expanduser("~/github/BraTS2021-3D-UNet/splits/ids/test.txt")
TEST_NAMES = f"{RESULTS}/test_images.txt"
MODS = ["flair", "t1", "t1ce", "t2"]
Z_MIN, Z_MAX = 47, 116
N_CLASSES = 4                     # 0 background, 1 NCR, 2 edema, 3 (=label 4) enhancing
REGIONS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}


# ================================================================ model
class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    def __init__(self, in_ch=1, n_classes=N_CLASSES, base=32, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]          # 32 64 128 256 512
        self.downs = nn.ModuleList([DoubleConv(in_ch, ch[0])] +
                                   [DoubleConv(ch[i], ch[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2)
                                  for i in reversed(range(depth))])
        self.up_convs = nn.ModuleList([DoubleConv(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], n_classes, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.downs):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, conv in zip(self.ups, self.up_convs):
            x = up(x)
            x = conv(torch.cat([skips.pop(), x], 1))
        return self.head(x)


# ================================================================ data
def read_list(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


class SliceDataset(Dataset):
    def __init__(self, names, augment=False):
        self.names, self.augment = names, augment

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        d = np.load(f"{SLICES}/{self.names[i]}.npz")
        img = d["image"].astype(np.float32)
        msk = d["mask"].astype(np.int64)
        msk[msk == 4] = 3
        if self.augment:
            if np.random.rand() < 0.5:
                img, msk = img[::-1], msk[::-1]
            if np.random.rand() < 0.5:
                img, msk = img[:, ::-1], msk[:, ::-1]
        return torch.from_numpy(img.copy())[None], torch.from_numpy(msk.copy()), i


def loader(names, bs, shuffle, augment, workers):
    return DataLoader(SliceDataset(names, augment), batch_size=bs, shuffle=shuffle,
                      num_workers=workers, pin_memory=True, drop_last=shuffle,
                      persistent_workers=workers > 0)


def prepare_test():
    """Extract slices 47..116 of the 125 test patients, same format as extract_range_slices.py."""
    import nibabel as nib

    def zscore(vol):
        brain = vol > 0
        if brain.sum() == 0:
            return vol
        m, s = vol[brain].mean(), vol[brain].std() + 1e-8
        out = np.zeros_like(vol)
        out[brain] = (vol[brain] - m) / s
        return out

    test_ids = sorted({os.path.basename(l.strip().rstrip("/")) for l in open(TEST_LIST) if l.strip()})
    os.makedirs(SLICES, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    names = []
    for i, pid in enumerate(test_ids):
        seg = np.asarray(nib.load(f"data/{pid}/{pid}_seg.nii.gz").dataobj).astype(np.uint8)
        for m in MODS:
            vol = zscore(nib.load(f"data/{pid}/{pid}_{m}.nii.gz").get_fdata(dtype=np.float32))
            for z in range(Z_MIN, Z_MAX + 1):
                name = f"{pid}-slice_{z}-{m}"
                np.savez_compressed(f"{SLICES}/{name}.npz", image=vol[:, :, z].astype(np.float16),
                                    mask=seg[:, :, z])
                names.append(name)
        print(f"test [{i+1}/{len(test_ids)}] {pid}", flush=True)
    with open(TEST_NAMES, "w") as f:
        f.write("\n".join(names) + "\n")
    print("test images:", len(names))


# ================================================================ loss / metrics
def dice_loss(logits, target, eps=1e-5):
    p = logits.float().softmax(1)
    oh = F.one_hot(target, N_CLASSES).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3))
    den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    return 1 - ((2 * inter + eps) / (den + eps))[1:].mean()


class RegionDice:
    """Global (aggregated over all images) Dice for WT / TC / ET, optionally per modality."""

    def __init__(self):
        self.stats = {}

    def update(self, pred, gt, groups):
        for r, labels in REGIONS.items():
            lab = torch.tensor(labels, device=pred.device)
            p, g = torch.isin(pred, lab), torch.isin(gt, lab)
            tp = (p & g).sum((1, 2)).cpu().numpy()
            ps, gs = p.sum((1, 2)).cpu().numpy(), g.sum((1, 2)).cpu().numpy()
            for k, grp in enumerate(groups):
                for key in ("all", grp):
                    s = self.stats.setdefault((key, r), np.zeros(3))
                    s += (tp[k], ps[k], gs[k])

    def result(self):
        out = {}
        for (key, r), (tp, ps, gs) in self.stats.items():
            out.setdefault(key, {})[r] = float(2 * tp / (ps + gs)) if ps + gs > 0 else 1.0
        for key in out:
            out[key]["mean"] = float(np.mean([out[key][r] for r in REGIONS]))
        return out


@torch.no_grad()
def evaluate(model, names, dev, bs, workers):
    model.eval()
    rd = RegionDice()
    for x, y, idx in loader(names, bs, False, False, workers):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            pred = model(x).argmax(1)
        groups = [names[int(i)].rsplit("-", 1)[1] for i in idx]
        rd.update(pred, y, groups)
    return rd.result()


# ================================================================ train
def run(method, percent, args, dev):
    tag = f"{method}_{percent}"
    out_json = f"{RESULTS}/{tag}.json"
    if os.path.exists(out_json) and not args.overwrite:
        print(f"skip {tag}: {out_json} exists")
        return
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train = read_list(f"{CORESET}/{tag}_train.txt")
    val = read_list(f"{CORESET}/{tag}_val.txt")
    test = read_list(TEST_NAMES)
    if args.debug:
        train, val, test = train[:64], val[:32], test[:32]
    print(f"\n=== {tag}: train {len(train)}  val {len(val)}  test {len(test)} ===", flush=True)

    model = UNet(base=args.base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    tl = loader(train, args.bs, True, True, args.workers)
    total_steps = args.epochs * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    best, best_ep, t0, history = -1.0, -1, time.time(), []
    ckpt = f"{RESULTS}/{tag}.pt"
    for ep in range(1, args.epochs + 1):
        model.train()
        run_loss = 0.0
        for x, y, _ in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits = model(x)
                loss = F.cross_entropy(logits, y) + dice_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item()
        v = evaluate(model, val, dev, args.bs, args.workers)["all"]
        history.append({"epoch": ep, "loss": run_loss / len(tl), "val": v})
        if v["mean"] > best:
            best, best_ep = v["mean"], ep
            torch.save(model.state_dict(), ckpt)
        print(f"{tag} ep {ep}/{args.epochs}  loss {run_loss/len(tl):.4f}  val mean Dice {v['mean']:.4f} "
              f"(WT {v['WT']:.3f} TC {v['TC']:.3f} ET {v['ET']:.3f})  best {best:.4f}@{best_ep}  "
              f"{(time.time()-t0)/60:.1f} min", flush=True)

    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
    test_res = evaluate(model, test, dev, args.bs, args.workers)
    t = test_res["all"]
    print(f"{tag} TEST mean Dice {t['mean']:.4f}  (WT {t['WT']:.3f} TC {t['TC']:.3f} ET {t['ET']:.3f})")
    with open(out_json, "w") as f:
        json.dump({"method": method, "percent": percent, "n_train": len(train), "n_val": len(val),
                   "best_epoch": best_ep, "best_val": best, "test": test_res,
                   "minutes": (time.time() - t0) / 60, "args": vars(args), "history": history}, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-test", action="store_true")
    ap.add_argument("--method", choices=["kcenter", "random"])
    ap.add_argument("--percent", type=int, choices=[5, 10, 20, 30])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--debug", action="store_true", help="tiny subsets, to test the pipeline")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    if args.prepare_test:
        prepare_test()
        return
    if not os.path.exists(TEST_NAMES):
        raise SystemExit("Run  python train_unet.py --prepare-test  first.")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)
    if args.all:
        jobs = [(m, p) for p in (5, 10, 20, 30) for m in ("random", "kcenter")]
    else:
        if not (args.method and args.percent):
            raise SystemExit("give --method and --percent, or --all")
        jobs = [(args.method, args.percent)]
    for m, p in jobs:
        run(m, p, args, dev)


if __name__ == "__main__":
    main()

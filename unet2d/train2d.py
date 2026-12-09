#!/usr/bin/env python3
"""Train a simple 2D U-Net on axial slices of BraTS 2021 (TC / WT / ET), on the same fixed split as the
3D model (train 1,001 / val 125 / test 125). Validation is done in 3D: every slice of each validation
volume is segmented and Dice is computed on the stacked volume, so the numbers are directly comparable
with the 3D U-Net and with evaluate.py.

Every run appends one row to <runs_root>/results.csv (hyper-parameters, training-set size, best val Dice),
so hyper-parameter studies and core-set experiments (--train_ids) can be compared in one table.

Examples
  python train2d.py --name base                                   # default settings
  python train2d.py --name lr3e-4 --lr 3e-4
  python train2d.py --name coreset50 --train_ids coresets/kcenter_50pct.txt
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch
from monai.data import DataLoader, Dataset, PersistentDataset, decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceFocalLoss, DiceLoss
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete, Compose
from monai.utils import set_determinism
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from common import REGIONS, build_model, get_transforms, get_transforms_2d

torch.multiprocessing.set_sharing_strategy("file_system")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run name (output folder <runs_root>/<name>)")
    ap.add_argument("--runs_root", default="runs2d")
    ap.add_argument("--split", default="splits/brats2021_split.json")
    ap.add_argument("--cache_dir", default="/mnt/data/brats2d_cache", help="ext4 disk with ~40 GB free")
    ap.add_argument("--train_ids", default="", help="text file of training case ids to use (core-set); default all 1,001")
    ap.add_argument("--max_train_cases", type=int, default=0, help="debug: first N training cases")
    ap.add_argument("--max_val_cases", type=int, default=0, help="debug: first N validation cases")
    # model
    ap.add_argument("--arch", default="basicunet2d", choices=["basicunet2d", "unet2d"])
    ap.add_argument("--base", type=int, default=32, help="feature maps in the first level")
    ap.add_argument("--levels", type=int, default=5, help="unet2d only")
    ap.add_argument("--norm", default="instance", choices=["instance", "batch"])
    ap.add_argument("--dropout", type=float, default=0.0)
    # data sampling
    ap.add_argument("--patch", type=int, default=192, help="slice crop size (multiple of 16)")
    ap.add_argument("--slices_per_case", type=int, default=16)
    ap.add_argument("--pos_frac", type=float, default=0.67, help="fraction of slices centred on tumour")
    ap.add_argument("--cases_per_batch", type=int, default=4, help="batch = cases_per_batch x slices_per_case slices")
    # optimisation
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--loss", default="dicebce", choices=["dicebce", "dicefocal"])
    ap.add_argument("--val_every", type=int, default=3)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    a = parse()
    set_determinism(seed=a.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.runs_root) / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))

    split = json.loads(Path(a.split).read_text())
    train_cases = split["train"]
    if a.train_ids:
        keep = {ln.split("#")[0].strip() for ln in Path(a.train_ids).read_text().splitlines()} - {""}
        unknown = keep - {c["id"] for c in train_cases}
        if unknown:
            raise SystemExit(f"{len(unknown)} ids in {a.train_ids} are not in the training split, e.g. {sorted(unknown)[:3]}")
        train_cases = [c for c in train_cases if c["id"] in keep]
        (out / "train_ids.txt").write_text("\n".join(c["id"] for c in train_cases) + "\n")
    if a.max_train_cases:
        train_cases = train_cases[: a.max_train_cases]
    val_cases = split["val"][: a.max_val_cases] if a.max_val_cases else split["val"]
    tr = [{"image": c["image"], "label": c["label"]} for c in train_cases]
    va = [{"image": c["image"], "label": c["label"]} for c in val_cases]
    print(f"train cases: {len(tr)}   val cases: {len(va)}   device: {dev}")

    train_ds = PersistentDataset(tr, get_transforms_2d(a.patch, a.slices_per_case, a.pos_frac, train=True),
                                 cache_dir=Path(a.cache_dir) / "train")
    val_ds = Dataset(va, get_transforms([a.patch] * 3, train=False, crop_eval=True))
    train_dl = DataLoader(train_ds, batch_size=a.cases_per_batch, shuffle=True, num_workers=a.num_workers,
                          pin_memory=True, persistent_workers=a.num_workers > 0, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=1, num_workers=max(1, a.num_workers // 2))

    model_kwargs = {"base": a.base, "levels": a.levels, "norm": a.norm, "dropout": a.dropout}
    model = build_model(a.arch, **model_kwargs).to(dev)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model: {a.arch} {model_kwargs}  params: {n_params:.2f} M")

    if a.loss == "dicebce":
        dice = DiceLoss(sigmoid=True, batch=True, smooth_nr=1e-5, smooth_dr=1e-5)
        bce = torch.nn.BCEWithLogitsLoss()
        loss_fn = lambda lg, y: dice(lg, y) + bce(lg, y)
    else:
        loss_fn = DiceFocalLoss(sigmoid=True, batch=True, smooth_nr=1e-5, smooth_dr=1e-5)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    dice_metric = DiceMetric(include_background=True, reduction="mean_batch", ignore_empty=False)
    post = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
    roi = (a.patch, a.patch, 1)

    start, best, best_epoch, best_d = 0, -1.0, -1, [0, 0, 0]
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, best_epoch, best_d = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["best_d"]
        print(f"resumed at epoch {start}")

    writer = SummaryWriter(str(out / "tb"))
    csv_path = out / "metrics.csv"
    if not csv_path.exists():
        csv_path.write_text("epoch,lr,train_loss,dice_TC,dice_WT,dice_ET,dice_mean,epoch_sec\n")
    t_start = time.time()
    for epoch in range(start, a.epochs):
        model.train()
        t0, run, steps = time.time(), 0.0, 0
        for batch in tqdm(train_dl, desc=f"epoch {epoch + 1}/{a.epochs}", leave=False):
            x = batch["image"].to(dev, non_blocking=True)
            y = batch["label"].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                lg = model(x)
            loss = loss_fn(lg.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            scaler.step(opt)
            scaler.update()
            run += loss.item(); steps += 1
        sched.step()
        tl, lr = run / max(steps, 1), opt.param_groups[0]["lr"]
        writer.add_scalar("train/loss", tl, epoch + 1)
        row = [epoch + 1, f"{lr:.2e}", f"{tl:.4f}", "", "", "", ""]
        msg = f"epoch {epoch + 1}: loss {tl:.4f}"
        if (epoch + 1) % a.val_every == 0 or epoch + 1 == a.epochs:
            model.eval(); dice_metric.reset()
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                for vb in tqdm(val_dl, desc="  val", leave=False):
                    vlog = sliding_window_inference(vb["image"].to(dev), roi, 64, model, overlap=0.25)
                    dice_metric(y_pred=[post(p.float()) for p in decollate_batch(vlog)],
                                y=decollate_batch(vb["label"].to(dev)))
            d = dice_metric.aggregate().cpu().tolist(); m = sum(d) / 3
            for r, v in zip(REGIONS, d):
                writer.add_scalar(f"val/dice_{r}", v, epoch + 1)
            row[3:7] = [f"{v:.4f}" for v in d] + [f"{m:.4f}"]
            msg += f" | val Dice TC {d[0]:.4f} WT {d[1]:.4f} ET {d[2]:.4f} mean {m:.4f}"
            if m > best:
                best, best_epoch, best_d = m, epoch + 1, d
                atomic_save({"model": model.state_dict(), "arch": a.arch, "model_kwargs": model_kwargs,
                             "roi": list(roi), "epoch": epoch, "dice": d}, out / "best.pt")
                msg += "  <- new best"
        row.append(f"{time.time() - t0:.0f}")
        with open(csv_path, "a") as f:
            f.write(",".join(map(str, row)) + "\n")
        print(msg + f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "epoch": epoch, "best": best, "best_epoch": best_epoch, "best_d": best_d,
                     "arch": a.arch, "model_kwargs": model_kwargs, "roi": list(roi)}, out / "last.pt")
    writer.close()

    # one summary row per run -> easy comparison of hyper-parameters and core-sets
    res = Path(a.runs_root) / "results.csv"
    fields = ["name", "n_train", "arch", "base", "norm", "dropout", "patch", "slices_per_case", "pos_frac",
              "cases_per_batch", "epochs", "lr", "loss", "params_M", "best_epoch",
              "val_TC", "val_WT", "val_ET", "val_mean", "train_hours"]
    new = not res.exists()
    with open(res, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow({"name": a.name, "n_train": len(tr), "arch": a.arch, "base": a.base, "norm": a.norm,
                    "dropout": a.dropout, "patch": a.patch, "slices_per_case": a.slices_per_case,
                    "pos_frac": a.pos_frac, "cases_per_batch": a.cases_per_batch, "epochs": a.epochs,
                    "lr": a.lr, "loss": a.loss, "params_M": f"{n_params:.2f}", "best_epoch": best_epoch,
                    "val_TC": f"{best_d[0]:.4f}", "val_WT": f"{best_d[1]:.4f}", "val_ET": f"{best_d[2]:.4f}",
                    "val_mean": f"{best:.4f}", "train_hours": f"{(time.time() - t_start) / 3600:.2f}"})
    print(f"done. best val mean Dice {best:.4f} at epoch {best_epoch}. checkpoint: {out / 'best.pt'}")


if __name__ == "__main__":
    main()

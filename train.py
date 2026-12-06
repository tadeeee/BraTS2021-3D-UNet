#!/usr/bin/env python3
"""Train a 3D U-Net on BraTS 2021 Task 1 (TC / WT / ET segmentation).

Resumable: re-run the same command with --resume and it continues from
<out_dir>/last.pt (saved atomically after every epoch).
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
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete, Compose
from monai.utils import set_determinism
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from common import REGIONS, build_model, get_transforms

# avoid "received 0 items of ancdata" (too many file descriptors shared between DataLoader workers)
torch.multiprocessing.set_sharing_strategy("file_system")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="splits/brats2021_split.json")
    ap.add_argument("--out_dir", default="runs/dynunet_128")
    ap.add_argument("--cache_dir", default="cache", help="PersistentDataset cache (needs ~25-35 GB disk)")
    ap.add_argument("--arch", default="dynunet", choices=["dynunet", "unet"])
    ap.add_argument("--roi", type=int, nargs=3, default=[128, 128, 128])
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--max_train_cases", type=int, default=0, help="debug: use only N training cases")
    ap.add_argument("--max_val_cases", type=int, default=0, help="debug: use only N validation cases")
    ap.add_argument("--exclude", default="", help="text file with case ids to drop from TRAINING only (val/test unchanged)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no_amp", action="store_true")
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
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))

    split = json.loads(Path(a.split).read_text())
    excl = set()
    if a.exclude:  # one id per line, optional "# reason" comment
        excl = {ln.split("#")[0].strip() for ln in Path(a.exclude).read_text().splitlines()} - {""}
        (out / "excluded_cases.txt").write_text(Path(a.exclude).read_text())  # keep a record with the run
    train_files = [{"image": c["image"], "label": c["label"]} for c in split["train"] if c["id"] not in excl]
    if excl:
        print(f"excluded {len(split['train']) - len(train_files)} training cases listed in {a.exclude}")
    val_files = [{"image": c["image"], "label": c["label"]} for c in split["val"]]
    if a.max_train_cases:
        train_files = train_files[: a.max_train_cases]
    if a.max_val_cases:
        val_files = val_files[: a.max_val_cases]
    print(f"train cases: {len(train_files)}   val cases: {len(val_files)}   device: {dev}")

    cache = Path(a.cache_dir)
    train_ds = PersistentDataset(train_files, get_transforms(a.roi, train=True), cache_dir=cache / "train")
    val_ds = Dataset(val_files, get_transforms(a.roi, train=False, crop_eval=True))  # not cached: full volumes would need ~12 GB
    train_dl = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers,
                          pin_memory=True, persistent_workers=a.num_workers > 0, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=max(1, a.num_workers // 2))

    model = build_model(a.arch).to(dev)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model: {a.arch}  params: {n_params:.1f} M")

    dice_loss = DiceLoss(sigmoid=True, smooth_nr=0, smooth_dr=1e-5, squared_pred=True)
    bce = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    use_amp = (not a.no_amp) and dev.type == "cuda"
    amp_dtype = torch.bfloat16  # RTX 40xx supports bf16 -> no GradScaler needed

    dice_metric = DiceMetric(include_background=True, reduction="mean_batch", ignore_empty=False)
    post = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])

    start_epoch, best, best_epoch = 0, -1.0, -1
    last_ckpt = out / "last.pt"
    if a.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, best, best_epoch = ck["epoch"] + 1, ck["best"], ck["best_epoch"]
        print(f"resumed from epoch {ck['epoch']} (best mean Dice {best:.4f} @ {best_epoch})")

    writer = SummaryWriter(str(out / "tb"))
    csv_path = out / "metrics.csv"
    if not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "lr", "train_loss", "dice_TC", "dice_WT", "dice_ET", "dice_mean", "epoch_sec"])

    for epoch in range(start_epoch, a.epochs):
        model.train()
        t0, running, steps = time.time(), 0.0, 0
        pbar = tqdm(train_dl, desc=f"epoch {epoch + 1}/{a.epochs}", leave=False)
        for batch in pbar:
            x = batch["image"].to(dev, non_blocking=True)
            y = batch["label"].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
            logits = logits.float()
            loss = dice_loss(logits, y) + bce(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            opt.step()
            running += loss.item()
            steps += 1
            pbar.set_postfix(loss=f"{running / steps:.4f}")
        sched.step()
        train_loss = running / max(steps, 1)
        lr = opt.param_groups[0]["lr"]
        writer.add_scalar("train/loss", train_loss, epoch + 1)
        writer.add_scalar("train/lr", lr, epoch + 1)

        row = [epoch + 1, f"{lr:.2e}", f"{train_loss:.4f}", "", "", "", ""]
        msg = f"epoch {epoch + 1}: loss {train_loss:.4f}"
        if (epoch + 1) % a.val_every == 0 or epoch + 1 == a.epochs:
            model.eval()
            dice_metric.reset()
            with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                for vb in tqdm(val_dl, desc="  val", leave=False):
                    vx, vy = vb["image"].to(dev), vb["label"].to(dev)
                    vlog = sliding_window_inference(vx, a.roi, sw_batch_size=4, predictor=model, overlap=0.5)
                    vpred = [post(p.float()) for p in decollate_batch(vlog)]
                    dice_metric(y_pred=vpred, y=decollate_batch(vy))
            d = dice_metric.aggregate().cpu().tolist()
            mean_d = sum(d) / 3
            for r, v in zip(REGIONS, d):
                writer.add_scalar(f"val/dice_{r}", v, epoch + 1)
            writer.add_scalar("val/dice_mean", mean_d, epoch + 1)
            row[3:7] = [f"{v:.4f}" for v in d] + [f"{mean_d:.4f}"]
            msg += f" | val Dice TC {d[0]:.4f} WT {d[1]:.4f} ET {d[2]:.4f} mean {mean_d:.4f}"
            if mean_d > best:
                best, best_epoch = mean_d, epoch + 1
                atomic_save({"model": model.state_dict(), "arch": a.arch, "roi": a.roi,
                             "epoch": epoch, "dice": d}, out / "best.pt")
                msg += "  <- new best"

        dt = time.time() - t0
        row.append(f"{dt:.0f}")
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(msg + f"  ({dt / 60:.1f} min)", flush=True)

        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "epoch": epoch, "best": best, "best_epoch": best_epoch, "arch": a.arch, "roi": a.roi},
                    last_ckpt)

    writer.close()
    print(f"done. best val mean Dice {best:.4f} at epoch {best_epoch}. checkpoint: {out / 'best.pt'}")


if __name__ == "__main__":
    main()

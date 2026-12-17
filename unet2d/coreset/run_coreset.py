#!/usr/bin/env python3
"""Train + test-evaluate the 2D U-Net on core-set subsets and collect one comparison table.

Same configuration as the full-data baseline (base 32, lr 3e-4, Dice+BCE, pos_frac 0.5); the best epoch is
chosen on the fixed validation set (125) and every model is evaluated on the fixed test set (125) with
brain-box inference + CC cleanup + small-ET removal, no TTA (same protocol as full_seed1..3).

Training budget: by default every run gets the SAME number of optimisation steps as the full-data run
(60 epochs x 1,001 studies), i.e. epochs = 60 * 1001 / n. With --budget epochs every run uses 60 epochs
(fewer steps for small subsets). Validation is done ~20 times per run in both cases.

  python coreset/run_coreset.py --method random                 # 10/25/50 % x seeds 1..3
  python coreset/run_coreset.py --method kcenter --seeds 1 2 3  # later, same table
Finished runs are skipped, so the script can be stopped and restarted.
"""
import argparse
import csv
import json
import re
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

CONFIG = ["--base", "32", "--lr", "3e-4", "--loss", "dicebce", "--pos_frac", "0.5"]
EVAL = ["--crop_brain", "--cc", "0.1", "--et_min", "500", "--no_save_preds", "--n_png", "0"]
FULL_N, FULL_EPOCHS, N_VALS = 1001, 60, 20

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="random")
ap.add_argument("--pcts", type=int, nargs="+", default=[10, 25, 50])
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--subsets_dir", default="coresets")
ap.add_argument("--runs_root", default="runs2d")
ap.add_argument("--budget", default="steps", choices=["steps", "epochs"])
ap.add_argument("--dry_run", action="store_true", help="print the commands only")
a = ap.parse_args()

runs = Path(a.runs_root)


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    if not a.dry_run:
        subprocess.run(cmd, check=True)


def n_ids(p: Path):
    return sum(1 for ln in p.read_text().splitlines() if ln.split("#")[0].strip())


# ---------- train + evaluate ----------
t0 = time.time()
for pct in a.pcts:
    for s in a.seeds:
        ids = Path(a.subsets_dir) / f"{a.method}_{pct}pct_seed{s}.txt"
        if not ids.exists():
            sys.exit(f"missing {ids} (run coreset/make_{a.method}_subsets.py first)")
        n = n_ids(ids)
        epochs = FULL_EPOCHS if a.budget == "epochs" else int(round(FULL_EPOCHS * FULL_N / n))
        val_every = max(1, epochs // N_VALS)
        name = f"{a.method}{pct}_seed{s}" + ("" if a.budget == "steps" else "_ep60")
        out = runs / name
        if not (out / "best.pt").exists() or not (out / "DONE").exists():
            run([sys.executable, "train2d.py", "--name", name, "--runs_root", a.runs_root, "--train_ids", str(ids),
                 "--seed", str(s), "--epochs", str(epochs), "--val_every", str(val_every), *CONFIG]
                + (["--resume"] if (out / "last.pt").exists() else []))
            if not a.dry_run:
                (out / "DONE").write_text("ok\n")
        if not (out / "eval_test" / "summary.json").exists():
            run([sys.executable, "evaluate.py", "--ckpt", str(out / "best.pt"), "--split_name", "test", *EVAL])
        print(f"[{(time.time() - t0) / 3600:.2f} h] {name} done", flush=True)

# ---------- collect table (all methods found so far + full-data baseline) ----------
rows = []
for d in sorted(runs.iterdir()):
    sj = d / "eval_test" / "summary.json"
    if not sj.exists():
        continue
    m = re.match(r"^(full)_seed(\d+)$|^([a-z]+)(\d+)_seed(\d+)(_ep60)?$", d.name)
    if not m:
        continue
    if m.group(1):
        method, pct = "full", 100
    else:
        method, pct = m.group(3) + (m.group(6) or ""), int(m.group(4))
    sm = json.loads(sj.read_text())
    ids = d / "train_ids.txt"
    rows.append({"run": d.name, "method": method, "pct": pct,
                 "n_train": n_ids(ids) if ids.exists() else FULL_N,
                 **{r: sm[f"Dice_{r}"]["mean"] for r in ["ET", "TC", "WT"]}})
if not rows:
    sys.exit(0)
for r in rows:
    r["mean"] = (r["ET"] + r["TC"] + r["WT"]) / 3
with open(runs / "coreset_runs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

full = [r["mean"] for r in rows if r["method"] == "full"]
full_m = st.mean(full) if full else None
groups = {}
for r in rows:
    groups.setdefault((r["method"], r["pct"]), []).append(r)
sd = lambda v: st.stdev(v) if len(v) > 1 else 0.0
lines = ["method,pct,n_train,n_seeds,ET,ET_sd,TC,TC_sd,WT,WT_sd,mean,mean_sd,pct_of_full"]
print(f"\nTest Dice (mean ± sd over seeds), fixed 125-case test set")
print(f"{'method':<12}{'size':>6}{'n':>6}{'seeds':>6}   {'ET':>13}  {'TC':>13}  {'WT':>13}  {'mean':>13}  {'% full':>7}")
for (m, p), g in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    v = {k: [r[k] for r in g] for k in ["ET", "TC", "WT", "mean"]}
    rel = 100 * st.mean(v["mean"]) / full_m if full_m else float("nan")
    print(f"{m:<12}{p:>5}%{g[0]['n_train']:>6}{len(g):>6}   "
          + "  ".join(f"{st.mean(v[k]):.4f}±{sd(v[k]):.4f}" for k in ["ET", "TC", "WT", "mean"]) + f"  {rel:6.1f}%")
    lines.append(f"{m},{p},{g[0]['n_train']},{len(g)}," + ",".join(f"{st.mean(v[k]):.4f},{sd(v[k]):.4f}"
                 for k in ["ET", "TC", "WT", "mean"]) + f",{rel:.1f}")
(runs / "coreset_summary.csv").write_text("\n".join(lines) + "\n")
print(f"\nsaved {runs / 'coreset_runs.csv'} and {runs / 'coreset_summary.csv'}")

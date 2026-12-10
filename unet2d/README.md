# 2D U-Net study (follow-up to the 3D U-Net project)

Simple 2D U-Net trained on axial slices of BraTS 2021, on the **same fixed split** as the 3D model
(train 1,001 / validation 125 / test 125; case ids in `../splits/ids/`). Planned use: hyper-parameter
studies and core-set selection (training on subsets of the 1,001 training studies).

The files in this folder are self-contained: `common.py` and `evaluate.py` here are extended versions of
the ones in the repository root (2D models, 2D slice sampling, slice-wise evaluation); the root files are
unchanged.

| File | Purpose |
|---|---|
| `train2d.py` | trains a 2D U-Net (`basicunet2d` = classic U-Net, or `unet2d` = residual) on axial slices; validation is done in 3D (all slices stacked) so results are comparable with the 3D model; `--train_ids` selects a subset of training studies (core-sets); every run appends a row to `runs2d/results.csv` |
| `sweep2d.py` | runs a grid of hyper-parameters one after another (restartable) and prints the comparison table |
| `evaluate.py` | 3D and 2D checkpoints: Dice / HD95 / sensitivity / specificity, post-processing, NIfTI predictions, PNGs |
| `export_test_predictions.py` | packages the fixed test set: case and file list, split ids, prediction masks (0/1/2/4), per-case metrics |
| `common.py` | label conversion, transforms (3D and 2D), model factory (3D and 2D) |

## Usage (run from the project folder that contains `splits/` and the data)

```bash
export TMPDIR=/mnt/data/tmp; ulimit -n 65535
python unet2d/train2d.py --name base                                           # default run (~45 min, RTX 4090)
python unet2d/sweep2d.py --grid '{"lr": [1e-3, 3e-4], "base": [16, 32], "loss": ["dicebce", "dicefocal"]}'
python unet2d/train2d.py --name coreset_25 --train_ids coresets/subset_25pct.txt
python unet2d/evaluate.py --ckpt runs2d/base/best.pt --split_name val --crop_brain --cc 0.1 --et_min 500 --tta
python unet2d/export_test_predictions.py                                       # test-set package for sharing
```

## Results so far (validation set, 125 studies; CC cleanup + small-ET removal + TTA, brain-box inference)

| Model | Params | Training time | Dice ET | Dice TC | Dice WT | HD95 WT (median) |
|---|---|---|---|---|---|---|
| 2D U-Net (`base`, epoch 57/60) | 2.0 M | ~45 min | 0.851 | 0.889 | 0.922 | 3.0 mm |
| 3D U-Net (root of this repository) | 31.2 M | ~6.5 h | 0.855 | 0.901 | 0.930 | 2.8 mm |

## Hyper-parameter sweeps (validation set, raw model output, mean Dice of TC / WT / ET)

All runs: 1,001 training studies, 60 epochs, best epoch by validation mean Dice. Full tables: `results/`.

**Sweep 1** — learning rate × model width × loss (8 runs)

| | base 16 (0.5 M) | base 32 (2.0 M) |
|---|---|---|
| lr 1e-3, Dice+BCE | 0.8766 | 0.8810 |
| lr 1e-3, Dice+Focal | 0.8759 | 0.8800 |
| lr 3e-4, Dice+BCE | 0.8781 | 0.8868 |
| lr 3e-4, Dice+Focal | 0.8768 | **0.8872** |

**Sweep 2** — width × fraction of tumour-centred slices (`pos_frac`), lr 3e-4, Dice+BCE (6 runs)

| | pos_frac 0.5 | pos_frac 0.67 | pos_frac 0.9 |
|---|---|---|---|
| base 32 (2.0 M, ~0.7 h) | **0.8884** | 0.8847 | 0.8819 |
| base 48 (4.4 M, ~1.0 h) | 0.8851 | 0.8861 | 0.8840 |

**Findings**
- Run-to-run noise is about ±0.002: identical settings gave 0.8829 vs 0.8810 (lr 1e-3) and 0.8868 vs 0.8847
  (lr 3e-4, pos_frac 0.67). Differences below ~0.004 should not be over-interpreted; core-set comparisons
  should use several seeds per setting.
- Lower learning rate (3e-4) and width 32 instead of 16 help (+0.005 and +0.01).
- Width 48 brings no gain over 32 and trains 50 % slower; the loss type (BCE vs focal) makes no difference.
- Too many tumour-centred slices (pos_frac 0.9) is slightly worse, probably because the model sees fewer
  tumour-free slices.

**Selected configuration for the next steps:** `--base 32 --lr 3e-4 --loss dicebce --pos_frac 0.5`
(val mean Dice 0.888, ~40 min per run on an RTX 4090 Laptop GPU).

## Full-data baseline with the selected configuration (3 seeds)

`--base 32 --lr 3e-4 --loss dicebce --pos_frac 0.5`, 1,001 training studies, best epoch chosen on validation.
Test evaluation: brain-box inference + CC cleanup + small-ET removal, **no TTA** (same protocol for all later core-set runs).

| Split | Dice ET | Dice TC | Dice WT | Mean Dice |
|---|---|---|---|---|
| Validation (125) | 0.854 ± 0.002 | 0.888 ± 0.002 | 0.919 ± 0.001 | **0.887 ± 0.0015** |
| Test (125, fixed) | 0.848 ± 0.004 | 0.887 ± 0.006 | 0.926 ± 0.001 | **0.887 ± 0.0035** |

(mean ± standard deviation over seeds 1, 2, 3; run names `full_seed1..3`.)
Seed-to-seed variation on the test set is about ±0.0035 in mean Dice (±0.006 for TC), so core-set results
should be compared as mean ± sd over several seeds, and differences below ~0.007 treated as not significant.
For reference, the 3D U-Net reaches 0.855 / 0.895 / 0.928 (ET / TC / WT) on the same test set (with TTA).

Default 2D settings (base run): classic U-Net, base 32 feature maps, instance norm, 192×192 slices, 16 slices per
study (2/3 centred on tumour), 4 studies per batch (64 slices), AdamW lr 1e-3, cosine schedule, 60 epochs,
Dice + BCE loss, bfloat16 mixed precision.

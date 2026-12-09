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

Default 2D settings: classic U-Net, base 32 feature maps, instance norm, 192×192 slices, 16 slices per
study (2/3 centred on tumour), 4 studies per batch (64 slices), AdamW lr 1e-3, cosine schedule, 60 epochs,
Dice + BCE loss, bfloat16 mixed precision.

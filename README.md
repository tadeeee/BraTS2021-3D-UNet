# 3D U-Net for Brain Tumor Segmentation — BraTS 2021 Task 1

![Python](https://img.shields.io/badge/Python-3.10-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-ee4c2c) ![MONAI](https://img.shields.io/badge/MONAI-1.4-0a7d5a) ![Test WT Dice](https://img.shields.io/badge/Test%20WT%20Dice-0.928-success)

Author: **Tadeh Ghahremanians** — trial project for FiveBrane (Yerevan), December 2026.

A 3D U-Net (nnU-Net-style `DynUNet` from MONAI) trained on the RSNA-ASNR-MICCAI BraTS 2021
training set (1,251 cases, 4 MRI sequences) to segment the three glioma sub-regions used in the
challenge: **enhancing tumor (ET)**, **tumor core (TC)** and **whole tumor (WT)**.

📄 **Full technical report:** [PDF](report/BraTS2021_UNet_Report.pdf) · [Word](report/BraTS2021_UNet_Report.docx)

📦 **Pretrained weights:** [Kaggle Model](https://www.kaggle.com/models/tadeghahremanian/brats2021-3d-u-net) · [GitHub Releases](https://github.com/tadeeee/BraTS2021-3D-UNet/releases)

▶️ **Run it on Kaggle:** [evaluation notebook](https://www.kaggle.com/code/tadeghahremanian/3d-u-net-for-brats-2021-evaluation) — reproduces the test results below on a free Kaggle T4 GPU

![Before and after brain-box inference](report/figures/before_after.png)
*Ground truth vs. predictions before (A) and after (B) brain-box inference on held-out test patients
(red: necrotic core, green: edema, yellow: enhancing tumor).*

## Results (held-out test split, 125 patients)

Inference: brain-box sliding window + connected-component cleanup (0.1) + small-ET removal (<500 voxels) + 8-flip TTA.

| Region | Dice (mean ± sd) | Dice (median) | HD95 mm (mean ± sd) | HD95 mm (median) |
|---|---|---|---|---|
| ET | 0.855 ± 0.199 | 0.917 | 16.05 ± 65.74 | 1.41 |
| TC | 0.895 ± 0.158 | 0.952 | 7.88 ± 34.28 | 2.00 |
| WT | 0.928 ± 0.063 | 0.944 | 6.08 ± 11.28 | 2.83 |

A data-quality audit of the training set found almost no label noise (1 questionable case of 1,001), but
analysing the cases the model failed on revealed a train/inference mismatch: training used brain-cropped
patches while inference covered the full volume. Running inference on the brain bounding box
(`--crop_brain`) raised test WT Dice from 0.885 to 0.928 without re-training (see report, Section 6).

**Reproducibility.** Re-running the evaluation from scratch on Kaggle (Tesla T4, fresh environment, data split re-created
with seed 42) gave **identical numbers** to the 4th decimal on all metrics.

The split is a private 80/10/10 split of the public training data (seed 42), so the numbers are
**not directly comparable** to the official BraTS 2021 leaderboard.

## Pretrained weights

Download `best.pt` from the [Kaggle Model page](https://www.kaggle.com/models/tadeghahremanian/brats2021-3d-u-net)
(or GitHub Releases) into `runs/dynunet_128/` and run step 4 below; no training is needed to reproduce the test results.
The simplest way is the [Kaggle notebook](https://www.kaggle.com/code/tadeghahremanian/3d-u-net-for-brats-2021-evaluation),
which attaches the data and the model automatically (≈ 1 h 45 min on a T4 with TTA; GPUs without native bfloat16
support, such as the T4, are slower than an RTX 30/40-series card).

## Files

| File | Purpose |
|---|---|
| `prepare_split.py` | finds all cases, checks shapes/labels, writes the 80/10/10 split JSON |
| `common.py` | label conversion (0/1/2/4 → TC/WT/ET), MONAI transforms, model factory |
| `train.py` | training (resumable with `--resume`, optional `--exclude` list for data curation) |
| `evaluate.py` | Dice / HD95 / sensitivity / specificity, brain-box inference, post-processing, NIfTI predictions, PNG overlays |
| `audit_dataset.py` | data-quality audit of every case, flags drop / review candidates |
| `make_review_set.py` | selects the most suspicious training cases and builds a mini split to render them |
| `make_report_figures.py` | renders the 4 MRI sequences of selected cases (data-quality figures) |
| `make_drop_report.py` | report-ready table of the training cases that were excluded, with reasons |
| `plot_curves.py` | training-loss and validation-Dice curves from `metrics.csv` |
| `environment.yml`, `requirements.txt`, `setup_env.sh` | reproducible environment |

## Reproduce

```bash
# 1. environment (Python 3.10, PyTorch 2.5.1 + CUDA 12.1, MONAI 1.4)
bash setup_env.sh && conda activate brats

# 2. data: Kaggle "dschettler8845/brats-2021-task1" (not redistributed here)
mkdir -p data
unzip -p archive.zip BraTS2021_Training_Data.tar | tar xf - -C data
python prepare_split.py --data_root data

# 3. train (≈2.3 min/epoch on an RTX 4090 Laptop GPU, 16 GB; cache needs ~35 GB disk)
export TMPDIR=$PWD/tmp; mkdir -p tmp; ulimit -n 65535
python train.py --epochs 150

# 4. evaluate (choose post-processing on val, report test once)
python evaluate.py --split_name val  --cc 0.1 --et_min 500 --tta --crop_brain
python evaluate.py --split_name test --cc 0.1 --et_min 500 --tta --crop_brain --n_png 10

# 5. optional data curation
python evaluate.py --split_name train --cc 0.1 --no_save_preds --n_png 0
python audit_dataset.py --train_metrics runs/dynunet_128/eval_train/per_case_metrics.csv
python make_review_set.py      # renders the most suspicious training cases for visual review
python make_drop_report.py --drop_list audit/final_drop.txt
python train.py --epochs 60 --exclude audit/final_drop.txt --out_dir runs/dynunet_clean
```

## Data and citation

The BraTS 2021 data are subject to their own terms of use and are **not** included in this repository.
If you use them, cite: U. Baid et al., *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor
Segmentation and Radiogenomic Classification*, arXiv:2107.02314, 2021.

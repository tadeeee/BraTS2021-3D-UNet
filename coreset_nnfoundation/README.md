# Core-set selection for 2D U-Net on BraTS 2021 with nnFoundation features

This folder compares **k-Center Greedy** core-set selection with **random** selection for training
a plain 2D U-Net on BraTS 2021. It uses frozen features from the **nnFoundation-CNN** 3D foundation
model ([Harsy et al., 2026](https://arxiv.org/abs/2609.26924)). The goal is a data-efficiency
curve: test Dice against training fraction (5%, 10%, 20%, 30%) for both methods.

## Data and split

- **1,251** BraTS 2021 patients. The **125 test patients** are the fixed test set from
  [`splits/ids/test.txt`](../splits/ids/test.txt) and are never used for selection or training.
- The remaining **1,126** patients (previous train + val merged) form the selection pool.
- **Slice range.** For every patient the first and last axial slice containing tumor were
  computed from the segmentation masks (`BraTS2021_slice_ranges.txt`). The median start and
  median end give the common range **47–116**, which is **70 slices**
  (`BraTS2021_range_comparison.txt` compares the min/max, mean and median ranges).
- **One image = one slice of one modality** (FLAIR, T1, T1ce, T2):
  1,126 × 4 × 70 = **315,280 images**.

Image naming used everywhere:

```
BraTS2021_00056-slice_49-flair
<patient_id>-slice_<z>-<modality>
```

## Pipeline

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `slice_ranges.py` | first/last tumor slice per patient | `slice_ranges.csv` |
| 2 | `extract_range_slices.py` | slices 47–116 for the 1,126 patients, each modality separately, z-score (brain voxels) | `range_slices/<name>.npz` (`image` 240×240 float16, `mask` 240×240 uint8), `all_images.txt`, `trainval_patients.txt` |
| 3 | `extract_features.py` | frozen nnFoundation-CNN encoder, one vector per image | `features/features.npy` (315,280 × 1024), `features/feature_names.txt` |
| 4 | `export_features.py` | names and features in one file | `features/nnFoundationCNN_features.npz`, `features/feature_index.csv` |
| 5 | `kcenter_select.py` | k-Center Greedy and random selection, random 80/20 train/val split | `coreset/*.txt`, `coreset/summary.txt` |
| 6 | `train_unet.py` | plain 2D U-Net (PyTorch only), one model per subset, evaluated on the 125 test patients | `results/<method>_<p>.json` |
| 7 | `plot_results.py` | Dice vs fraction, k-Center vs random | `results/kcenter_vs_random.png` |

### Feature extraction (step 3)

- Model: **nnFoundation-CNN** (ResEnc-L, 102M parameters, MAE pre-training). Weights come from
  [huggingface.co/MIC-DKFZ/nnFoundationCNN](https://huggingface.co/MIC-DKFZ/nnFoundationCNN)
  (`checkpoint_final.pth`). Only the encoder is used, and it stays frozen.
- The model is 3D, so each (patient, modality) volume goes through the encoder **once**, which
  is 4,504 forward passes. The volume is z-scored over the whole volume, as in pre-training.
- For each of the last 4 encoder stages (strides 4, 8, 16, 32; 128 + 256 + 320 + 320 channels)
  the feature map is average-pooled over the in-plane axes and linearly interpolated along z
  back to the original slice positions. Slices 47–116 are kept.
- Result: a **1024-d vector per image**. This is downsampling by pooling, with no PCA.
- Runtime on an RTX 4090 laptop GPU: about 20 min, 3.8 GB peak VRAM.

### Selection (step 5)

- Features are standardized per dimension, then **k-Center Greedy** (Euclidean) runs once up
  to 30%. Smaller budgets are prefixes of the same run, so the 5% set is contained in the
  10% set, the 10% set in the 20% set, and so on.
- Random baseline: subsets of the same size drawn uniformly. Seed 42.
- Each subset is split **randomly** into 80% train and 20% validation.

| Budget | Images | Train | Val |
|---|---|---|---|
| 5% | 15,764 | 12,611 | 3,153 |
| 10% | 31,528 | 25,222 | 6,306 |
| 20% | 63,056 | 50,445 | 12,611 |
| 30% | 94,584 | 75,667 | 18,917 |

Files: `coreset/kcenter_<p>_train.txt`, `coreset/kcenter_<p>_val.txt`,
`coreset/random_<p>_train.txt`, `coreset/random_<p>_val.txt`. Each line is an image name;
the image file is `range_slices/<name>.npz`.

### Training (step 6)

- Plain 2D U-Net with 4 levels (32–512 channels), 1 input channel and 4 output classes
  (BraTS label 4 is mapped to 3). Implemented in PyTorch only, without MONAI.
- Loss: cross-entropy plus soft Dice. AdamW (lr 1e-3), cosine schedule, mixed precision,
  random flips, 30 epochs, batch size 32. The best epoch by validation Dice is kept.
- Test: the 125 test patients, slices 47–116, all 4 modalities (35,000 images). The metric is
  BraTS region Dice (WT, TC, ET) aggregated over all test images, and their mean. Dice per
  modality is also stored.

## Using the features for other selection methods

The feature file is attached to the
[`features-v1` release](https://github.com/tadeeee/BraTS2021-3D-UNet/releases/tag/features-v1)
because it is too large for git (654 MB).

```python
import numpy as np
d = np.load("nnFoundationCNN_features.npz")
names, X = d["names"], d["features"].astype(np.float32)   # (315280,), (315280, 1024)
X = (X - X.mean(0)) / (X.std(0) + 1e-6)                    # same standardization as k-Center
# selected = my_method(X, budget)
# np.savetxt("mymethod_5.txt", names[selected], fmt="%s")
```

Row `i` of `features` belongs to `names[i]`. `features/feature_index.csv` lists the same
order with patient id, slice and modality for filtering.

For graph-based methods such as GraphCut or facility location, a dense 315,280 × 315,280
similarity matrix does not fit in memory (about 400 GB). Use a sparse k-NN graph, or run the
selection per patient or per modality.

## How to run

Run everything from the working folder that contains `data/` (the BraTS 2021 patient folders):

```bash
python slice_ranges.py
python extract_range_slices.py
python extract_features.py --check     # one patient: verifies weights, shapes, VRAM
python extract_features.py
python export_features.py
python kcenter_select.py
python train_unet.py --prepare-test    # once: extracts the 35,000 test images
python train_unet.py --all             # 8 models: {random, kcenter} x {5, 10, 20, 30}%
python plot_results.py --ref 0.81      # 0.81 = full-data reference line
```

Requirements: PyTorch, NumPy, nibabel, pandas, matplotlib, `dynamic-network-architectures`
(builds the ResEnc encoder) and `huggingface_hub` (downloads the weights).

## Results

The training runs are still in progress. The table and plot will be added here.

| Fraction | k-Center (test Dice) | Random (test Dice) |
|---|---|---|
| 5% | | |
| 10% | | |
| 20% | | |
| 30% | | |

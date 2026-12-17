# Core-set selection for the 2D U-Net (BraTS 2021)

Question: how much of the 1,001-study training set is needed, and does a smart selection (K-Center)
beat random selection?

Fixed protocol (same as the full-data baseline `full_seed1..3`):
- Split fixed with seed 42: train pool 1,001 / validation 125 (best-epoch selection only) / test 125 (reported).
- 2D U-Net, base 32, lr 3e-4, Dice+BCE, pos_frac 0.5 (configuration chosen in the hyper-parameter sweep).
- Equal training budget: every run gets the same number of optimisation steps as the full-data run
  (epochs = 60 × 1001 / n → 601 / 240 / 120 epochs for 10 / 25 / 50 %), ~20 validations per run.
- Test: brain-box inference + CC cleanup + small-ET removal, no TTA. 3 seeds per setting, mean ± sd.

## Methods

**Random.** For each seed the 1,001 ids are shuffled once; the first 10 / 25 / 50 % are taken (nested subsets).

**K-Center Greedy** (Sener & Savarese, ICLR 2018), no labels used:
1. Encoder: ImageNet ResNet-18 (frozen). Every 2nd axial brain slice of each modality (FLAIR, T1, T1ce, T2)
   → 512-d vector.
2. Feature down-sampling without PCA: mean over slices → 4 × 512 = 2,048-d vector per study
   (median pooling is also saved; not trained yet). Vectors are L2-normalised.
3. Greedy k-center: start from one study (chosen by the seed), repeatedly add the study farthest from the
   selected set. The order is nested, so 10 % ⊂ 25 % ⊂ 50 %.

Covering radius (max distance of any training study to its nearest selected study; lower = better coverage):

| Size | K-Center | Random |
|---|---|---|
| 10 % | 0.215 | 0.281 |
| 25 % | 0.183 | 0.268 |
| 50 % | 0.157 | 0.261 |

## Results (test Dice, 125 fixed studies, mean ± sd over 3 seeds)

| Method | Size | n | ET | TC | WT | Mean | % of full |
|---|---|---|---|---|---|---|---|
| Random | 10 % | 100 | 0.829 ± 0.001 | 0.844 ± 0.010 | 0.914 ± 0.001 | 0.862 ± 0.003 | 97.2 % |
| K-Center | 10 % | 100 | 0.825 ± 0.002 | 0.844 ± 0.006 | 0.911 ± 0.002 | 0.860 ± 0.002 | 96.9 % |
| Random | 25 % | 250 | 0.832 ± 0.013 | 0.873 ± 0.010 | 0.921 ± 0.002 | 0.875 ± 0.001 | 98.7 % |
| K-Center | 25 % | 250 | 0.844 ± 0.004 | 0.875 ± 0.008 | 0.920 ± 0.002 | **0.880 ± 0.002** | **99.2 %** |
| Random | 50 % | 500 | 0.841 ± 0.003 | 0.884 ± 0.002 | 0.925 ± 0.002 | 0.883 ± 0.001 | 99.6 % |
| K-Center | 50 % | 500 | 0.842 ± 0.001 | 0.882 ± 0.006 | 0.924 ± 0.001 | 0.883 ± 0.002 | 99.5 % |
| Full | 100 % | 1001 | 0.848 ± 0.004 | 0.887 ± 0.006 | 0.926 ± 0.001 | 0.887 ± 0.004 | 100 % |

**Findings**
- Random 50 % is already within seed noise of full data (−0.004); 10 % loses only 0.025 mean Dice (TC most).
- K-Center helps at 25 % (+0.004 mean, +0.012 ET, and much smaller ET variance than random).
- At 10 % K-Center is slightly below random (within noise): with a small budget the farthest-point rule tends
  to pick atypical / outlier studies. At 50 % both methods saturate.
- Caveat: K-Center seeds only change the starting study, so its sd reflects training noise only, while random sd
  also includes subset variability. With 3 seeds the differences are indicative, not conclusive.

## Reproduce (from the project root)

```bash
python coreset/make_random_subsets.py                    # subsets/random_*.txt
python coreset/extract_features.py                       # features (~2 min on RTX 4090)
python coreset/make_kcenter_subsets.py                   # subsets/kcenter_*.txt (+ covering radius)
python coreset/run_coreset.py --method random            # 9 runs, ~6.5 h
python coreset/run_coreset.py --method kcenter           # 9 runs, ~6.5 h, prints the combined table
```

Files: `subsets/` (selected study ids for every method / size / seed), `results/coreset_summary.csv`
(table above), `results/coreset_runs.csv` (one row per run), `results/*.log`.

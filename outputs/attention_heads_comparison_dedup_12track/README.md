# 1 vs 4 attention heads on the deduplicated dataset

Replaces the earlier head comparisons. Do not quote
`outputs/attention_heads_comparison/` (5 seeds, random split only, trained on the
1608-sample dataset that still held 3 duplicate snapshots) or
`outputs/attention_heads_comparison_12track/` (untracked, trained on data with
duplicate snapshots).

## Setup

- **Dataset**: `data/processed/pinn_dataset.npz`, SHA-256
  `5e2f3112e15fb2458169bf9737dbdb24c43603c59de0aab2048314a861b544f4`.
  1605 snapshots from 12 MESA-Web jobs: 2 jobs dropped as identical-inlist
  duplicates, 10 jobs kept, 9 distinct stars (initial mass). 3 further
  snapshots shared by the two 0.8 Msun jobs were dropped (commit `a6821b9`).
  The script checks that no snapshot row and no (job, profile) pair appears
  twice before training.
- **Snapshots per star**: 0.8 Msun 9, 1.0 8, 1.2 288, 1.5 292, 1.8 244, 2.0 225,
  3.0 194, 4.0 173, 5.0 172.
- **Config**: `configs/pinn_training.json` unchanged (300 epochs max, batch 32,
  Adam lr 1e-3, weight decay 1e-4, LR halved every 50 epochs, early stopping
  patience 20, gradient clipping 1.0, physics-loss weight 0.01, mixed precision
  on CUDA). Only `num_heads` (1 or 4) and `seed` change between runs.
- **Seeds**: 0, 1, 2 for each head count. The same seed gives the same split and
  the same initialisation seed for both head counts, so runs are paired by seed.
- **Code**: `scripts/compare_attention_heads.py` at commit `8f39c36`.
  `results.json` records `8467e0b`, the `HEAD` when the run finished. The two
  commits after `8f39c36` (`d3734ee`, `8467e0b`) change only the Chapter 4 and
  external-validation builders, not training code, config or data.
- **Hardware**: NVIDIA GeForce RTX 5050 Laptop GPU, torch 2.12.1+cu132.
  60 trainings, 10297 s training time in total.

Command:

```powershell
.venv\Scripts\python.exe -u scripts\compare_attention_heads.py --heads 1 4 --seeds 0 1 2 --leave-one-track-out --out outputs\attention_heads_comparison_dedup_12track
```

## Evaluations

- **(a) Random per-snapshot 70/15/15 split.** Snapshots from every star are in
  both train and test, so this test loss only measures interpolation within
  known stars and is optimistic.
- **(b) Leave-one-track-out.** Each of the 9 stars is held out in turn (the
  same stars as the main PINN validation, `stellar_analyzer/ml/track_holdout.py`).
  Early stopping uses 15% of the training stars' snapshots, drawn with the
  run's seed. The held-out loss uses the same definition as the test loss:
  MSE(delta_n, sign-log) + MSE(profiles).

## Files

- `summary.md`: tables (generated).
- `results.json`: every run, summaries and paired-by-seed comparisons.
- `runs.jsonl`: one line per finished training (the resume log).
- `run.log`: console output of the run.

## Notes on individual runs

No run failed or diverged; all losses are finite. Spread is large for some runs:

- 1 head, seed 1, random split: early stopping at epoch 53, test loss 0.0270
  (the other two 1-head seeds: 0.0121 and 0.0136).
- 4 heads, seed 0, held-out 5 Msun: 0.590 (the other two seeds: 0.067 and 0.055).
- 4 heads, seed 2, held-out 1 Msun: 0.980.
- 0.8 and 1.0 Msun have only 9 and 8 snapshots, so their held-out losses are
  noisy single-fold estimates.

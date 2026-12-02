# PINN leave-one-track-out validation (multi-seed)

Dataset `data/processed/pinn_dataset.npz` (1605 snapshots, no duplicates, 9 stars). Config `pinn_training.json` (num_heads 1, epochs 300). Seeds [0, 1, 2]. Commit `5db4a0fd562a94aa0a5bf558fd7ba9637ac0bd87`. Values are mean ± sd over seeds.

## Standard random per-snapshot split (optimistic: every star is in train and test)

| seeds | val loss | test data loss | test physics residual | test total |
|---|---|---|---|---|
| 3 | 0.02418 ± 0.01182 | 0.01753 ± 0.00821 | 0.92790 ± 0.03328 | 0.02681 ± 0.00817 |

## Held-out stars

| star | snapshots | position | data loss | physics residual | total | ratio to random split | seeds worse |
|---|---|---|---|---|---|---|---|
| 0.8 Msun | 9 | extrapolation | 1.34801 ± 0.16149 | 0.95014 ± 0.17760 | 1.35751 ± 0.16191 | 88.93 ± 38.70x | 3/3 |
| 1 Msun | 8 | interpolation | 0.35009 ± 0.25538 | 0.75343 ± 0.09938 | 0.35762 ± 0.25630 | 21.02 ± 17.97x | 3/3 |
| 1.2 Msun | 288 | interpolation | 0.12058 ± 0.07259 | 0.96397 ± 0.06314 | 0.13022 ± 0.07209 | 8.57 ± 7.42x | 3/3 |
| 1.5 Msun | 292 | interpolation | 0.00984 ± 0.00090 | 0.97765 ± 0.02313 | 0.01961 ± 0.00105 | 0.64 ± 0.26x | 0/3 |
| 1.8 Msun | 244 | interpolation | 0.01287 ± 0.00152 | 0.92996 ± 0.01129 | 0.02217 ± 0.00148 | 0.81 ± 0.25x | 0/3 |
| 2 Msun | 225 | interpolation | 0.00971 ± 0.00079 | 0.94264 ± 0.00853 | 0.01913 ± 0.00085 | 0.63 ± 0.24x | 0/3 |
| 3 Msun | 194 | interpolation | 0.01737 ± 0.00609 | 0.95591 ± 0.01201 | 0.02693 ± 0.00612 | 1.21 ± 0.77x | 2/3 |
| 4 Msun | 173 | interpolation | 0.02952 ± 0.01533 | 0.94899 ± 0.01137 | 0.03901 ± 0.01528 | 1.66 ± 0.31x | 3/3 |
| 5 Msun | 172 | extrapolation | 0.10087 ± 0.10306 | 0.86744 ± 0.04471 | 0.10954 ± 0.10262 | 7.59 ± 9.25x | 3/3 |

## Groups (mean over the group's stars, then mean ± sd over seeds)

| group | stars | data loss | physics residual |
|---|---|---|---|
| all stars | 0.8, 1, 1.2, 1.5, 1.8, 2, 3, 4, 5 | 0.22210 ± 0.03114 | 0.92112 ± 0.02708 |
| interpolation stars | 1, 1.2, 1.5, 1.8, 2, 3, 4 | 0.07857 ± 0.04208 | 0.92465 ± 0.00720 |
| extrapolation stars | 0.8, 5 | 0.72444 ± 0.09214 | 0.90879 ± 0.11113 |

Median held-out data loss over stars: 0.03117 ± 0.01043.
Stars whose mean held-out data loss is above the random-split test data loss (0.01753): 5 of 9 (0.8, 1, 1.2, 4, 5).

## Why each star is held out

- **0.8 Msun** (9 snapshots): lowest mass: extrapolation below the trained mass range; small set (9 snapshots vs median 194): noisy estimate.
- **1 Msun** (8 snapshots): interior star: interpolation inside the trained mass range; original proof-of-concept star (MESA-Web_Job_03242664908); small set (8 snapshots vs median 194): noisy estimate.
- **1.2 Msun** (288 snapshots): interior star: interpolation inside the trained mass range.
- **1.5 Msun** (292 snapshots): interior star: interpolation inside the trained mass range.
- **1.8 Msun** (244 snapshots): interior star: interpolation inside the trained mass range.
- **2 Msun** (225 snapshots): interior star: interpolation inside the trained mass range; next to the largest neighbouring-mass gap (1 Msun).
- **3 Msun** (194 snapshots): interior star: interpolation inside the trained mass range; next to the largest neighbouring-mass gap (1 Msun).
- **4 Msun** (173 snapshots): interior star: interpolation inside the trained mass range; next to the largest neighbouring-mass gap (1 Msun).
- **5 Msun** (172 snapshots): highest mass: extrapolation above the trained mass range; next to the largest neighbouring-mass gap (1 Msun).

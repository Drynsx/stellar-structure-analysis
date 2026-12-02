Dataset `data/processed/pinn_dataset.npz` (1605 snapshots, no duplicates); config `pinn_training.json` (epochs 300); seeds [0, 1, 2]; commit `8467e0bc813062647c1f4087adf3745db8810027`.

## (a) Random per-snapshot split (optimistic: shares stars with training)

| heads | seeds | val loss (mean ± sd) | test loss (mean ± sd) |
|---|---|---|---|
| 1 | 3 | 0.02418 ± 0.01182 | 0.01753 ± 0.00821 |
| 4 | 3 | 0.01777 ± 0.00589 | 0.01293 ± 0.00164 |

Paired by seed (4 vs 1 heads), test loss: mean difference -0.00460 (sd 0.00885); more heads better on 2/3 seeds; paired t-test p = 0.463.

## (b) Leave-one-track-out (held-out loss, mean ± sd over seeds)

| held-out star | snapshots | 1 head(s) | 4 head(s) |
|---|---|---|---|
| 0.8 Msun | 9 | 1.34801 ± 0.16149 | 1.42123 ± 0.15248 |
| 1 Msun | 8 | 0.35009 ± 0.25538 | 0.64379 ± 0.35445 |
| 1.2 Msun | 288 | 0.12058 ± 0.07259 | 0.09280 ± 0.02446 |
| 1.5 Msun | 292 | 0.00984 ± 0.00090 | 0.01267 ± 0.00561 |
| 1.8 Msun | 244 | 0.01287 ± 0.00152 | 0.01065 ± 0.00463 |
| 2 Msun | 225 | 0.00971 ± 0.00079 | 0.01360 ± 0.00092 |
| 3 Msun | 194 | 0.01737 ± 0.00609 | 0.01556 ± 0.00031 |
| 4 Msun | 173 | 0.02952 ± 0.01533 | 0.03817 ± 0.00532 |
| 5 Msun | 172 | 0.10087 ± 0.10306 | 0.23759 ± 0.30563 |
| mean over stars | | 0.22210 ± 0.03114 | 0.27623 ± 0.07328 |
| median over stars | | 0.03117 ± 0.01043 | 0.03817 ± 0.00532 |

Paired by seed (4 vs 1 heads), held-out loss mean over stars: mean difference +0.05413 (sd 0.06321); more heads better on 1/3 seeds; paired t-test p = 0.276.

Paired by seed (4 vs 1 heads), held-out loss median over stars: mean difference +0.00700 (sd 0.00599); more heads better on 0/3 seeds; paired t-test p = 0.180.

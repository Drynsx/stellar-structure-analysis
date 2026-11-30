Config: `pinn_training.json` (epochs 300), seeds [0, 1, 2, 3, 4].

| heads | val loss (mean ± sd) | test loss (mean ± sd) |
|---|---|---|
| 1 | 0.01792 ± 0.00432 | 0.01419 ± 0.00299 |
| 4 | 0.01639 ± 0.00481 | 0.01537 ± 0.00343 |

Paired by seed (4 vs 1 heads): mean test-loss difference +0.00119; more heads better on 3/5 seeds; paired t-test p = 0.605.

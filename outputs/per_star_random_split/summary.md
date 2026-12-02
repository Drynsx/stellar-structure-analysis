# Per-star loss on the random split

Seeds 0, 1, 2; dataset `data/processed/pinn_dataset.npz` (SHA-256 `5e2f3112e15fb2458169bf9737dbdb24c43603c59de0aab2048314a861b544f4`); commit `adfdb901b095260b31c4787d08bf97bec05e0a63`. Data loss = MSE(delta_n) + MSE(profiles). Mean ± sd over seeds.

Overall random-split test data loss: 0.01753 ± 0.00821.

| Star (Msun) | Snapshots | Train snapshots / seed | Test snapshots / seed | Train loss | Test loss | Held-out loss (LOTO) | Held-out / seen |
| ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| 0.8 | 9 | 5 8 7 | 2 0 1 | 0.20083 ± 0.14214 | 0.13676 ± 0.08491 | 1.34801 ± 0.16149 | 12.6 ± 6.9 |
| 1 | 8 | 2 6 7 | 5 1 0 | 0.13949 ± 0.11265 | 0.21722 ± 0.22073 | 0.35009 ± 0.25538 | 4.6 ± 4.6 |
| 1.2 | 288 | 204 203 194 | 47 43 47 | 0.01346 ± 0.00335 | 0.01075 ± 0.00305 | 0.12058 ± 0.07259 | 13.5 ± 12.5 |
| 1.5 | 292 | 202 196 207 | 51 50 42 | 0.01255 ± 0.00325 | 0.01535 ± 0.01058 | 0.00984 ± 0.00090 | 0.9 ± 0.5 |
| 1.8 | 244 | 167 166 177 | 30 35 32 | 0.01309 ± 0.00408 | 0.00974 ± 0.00277 | 0.01287 ± 0.00152 | 1.4 ± 0.3 |
| 2 | 225 | 162 166 159 | 32 27 39 | 0.01398 ± 0.00500 | 0.01200 ± 0.00561 | 0.00971 ± 0.00079 | 0.9 ± 0.3 |
| 3 | 194 | 134 136 131 | 23 31 29 | 0.01471 ± 0.00355 | 0.02416 ± 0.02729 | 0.01737 ± 0.00609 | 1.7 ± 1.6 |
| 4 | 173 | 127 118 116 | 25 27 33 | 0.02492 ± 0.01716 | 0.01868 ± 0.01160 | 0.02952 ± 0.01533 | 2.1 ± 1.4 |
| 5 | 172 | 120 124 125 | 26 27 18 | 0.04497 ± 0.00280 | 0.02821 ± 0.02231 | 0.10087 ± 0.10306 | 7.0 ± 9.6 |

Median training loss over stars: 0.01471; stars above it: 0.8, 1, 4, 5 Msun.

- Seed 0: 158 epochs; reproduces the LOTO random-split run: True.
- Seed 1: 53 epochs; reproduces the LOTO random-split run: True.
- Seed 2: 85 epochs; reproduces the LOTO random-split run: True.

Checkpoint `models/pinn_checkpoint.pt` (seed 42): test data loss 0.00818, reproduces stored test loss: True.

| Star (Msun) | Train n | Train loss | Test n | Test loss |
| ---: | ---: | ---: | ---: | ---: |
| 0.8 | 9 | 0.08805 | 0 | - |
| 1 | 6 | 0.05375 | 1 | 0.05176 |
| 1.2 | 197 | 0.00728 | 46 | 0.00713 |
| 1.5 | 208 | 0.00730 | 43 | 0.00595 |
| 1.8 | 173 | 0.00654 | 33 | 0.00556 |
| 2 | 150 | 0.00639 | 37 | 0.00650 |
| 3 | 128 | 0.00869 | 35 | 0.01231 |
| 4 | 125 | 0.01347 | 23 | 0.00448 |
| 5 | 127 | 0.03340 | 23 | 0.01641 |

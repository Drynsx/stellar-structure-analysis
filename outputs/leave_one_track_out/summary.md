# PINN leave-one-track-out validation

Dataset: `data/processed/pinn_dataset.npz`. Grouping: initial mass (jobs with the same initial mass and physics are one star).
Early stopping: 15% random snapshots of the training stars.

Random per-snapshot split test loss (baseline, same code and config): **0.00904**

| Held-out star | Snapshots held out | Held-out loss | delta_n MSE | Profile MSE | Ratio to baseline | Position |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0.8 Msun | 12 | 1.23841 | 0.95214 | 0.28628 | 136.94x | edge of trained mass range (extrapolation) |
| 1 Msun | 8 | 0.22111 | 0.17453 | 0.04657 | 24.45x | inside trained mass range |
| 1.2 Msun | 288 | 0.05238 | 0.03613 | 0.01625 | 5.79x | inside trained mass range |
| 1.5 Msun | 292 | 0.01055 | 0.00534 | 0.00521 | 1.17x | inside trained mass range |
| 1.8 Msun | 244 | 0.00808 | 0.00385 | 0.00422 | 0.89x | inside trained mass range |
| 2 Msun | 225 | 0.00957 | 0.00320 | 0.00637 | 1.06x | inside trained mass range |
| 3 Msun | 194 | 0.01638 | 0.00666 | 0.00971 | 1.81x | inside trained mass range |
| 4 Msun | 173 | 0.03478 | 0.01822 | 0.01656 | 3.85x | inside trained mass range |
| 5 Msun | 172 | 0.05788 | 0.03160 | 0.02628 | 6.40x | edge of trained mass range (extrapolation) |

Held-out loss: mean 0.18324, median 0.03478, max 1.23841. 8 of 9 held-out stars have a higher loss than the random-split test loss.

Losses are MSE(delta_n, sign-log transformed) + MSE(profiles), the same definition as the training test loss. Stars with very few snapshots (0.8 and 1.0 Msun) give noisy single-fold estimates.

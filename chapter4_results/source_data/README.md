# Model Checkpoints

`*.pt` files here are gitignored, so no checkpoint is committed. The current local checkpoint
`models/pinn_checkpoint.pt` was retrained on 2026-12-02 on the deduplicated dataset
(Phase 5 `RadialAttention`, 1 head):

- Data: `data/processed/pinn_dataset.npz` (sha256 `5e2f3112...b544f4`), 1605 snapshots from 10 MESA-Web
  jobs = 9 distinct stars (initial masses 0.8, 1.0, 1.2, 1.5, 1.8, 2, 3, 4, 5 Msun; the two 0.8 Msun jobs
  are the same run saved at different profile cadences), 500 radial points x 15 features. Snapshots older
  than 14 Gyr are excluded (793, all from the 0.8 Msun jobs); the duplicate runs `07072672334` and
  `08042673002` (identical inlists) are dropped automatically, and so are the 3 snapshots both 0.8 Msun
  jobs saved (commit `a6821b9`).
- Config: `configs/pinn_training.json` = Chapter 3 step 6 (max 300 epochs, batch 32, Adam lr 1e-3 with
  weight decay 1e-4, LR halved every 50 epochs, early stopping patience 20, gradient clipping 1.0, mixed
  precision on CUDA, lambda_physics 0.01, 1 attention head, seed 42).
- Split: random 70/15/15 per snapshot, 1123 / 241 / 241.
- Ran all 300 epochs (early stopping did not trigger): **best validation loss 0.00722, test loss 0.00818**.
  The previous checkpoint (1608 snapshots, 3 of them duplicated across train/test) gave 0.00835 / 0.00904.

## Generalization to unseen stars (leave-one-track-out)

The random split puts neighbouring snapshots of every star in both train and test, so its test loss
measures interpolation within known stars. `scripts/loto_validation.py` holds out every snapshot of one
star, trains the final configuration (1 head) on the other eight (early stopping on 15% random snapshots
of the training stars), and evaluates on the held-out star only; every star, seeds 0, 1, 2, 1605
snapshots. Data loss = MSE(delta_n) + MSE(profiles); mean over seeds. Full table (sd, physics residual,
total loss): `outputs/loto_validation/summary.md`.

| Held-out star (Msun) | 0.8 | 1.0 | 1.2 | 1.5 | 1.8 | 2 | 3 | 4 | 5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Snapshots held out | 9 | 8 | 288 | 292 | 244 | 225 | 194 | 173 | 172 |
| Held-out data loss | 1.348 | 0.350 | 0.121 | 0.0098 | 0.0129 | 0.0097 | 0.0174 | 0.0295 | 0.101 |
| Ratio to random-split test data loss | 89x | 21x | 8.6x | 0.64x | 0.81x | 0.63x | 1.2x | 1.7x | 7.6x |
| Seeds worse than random split | 3/3 | 3/3 | 3/3 | 0/3 | 0/3 | 0/3 | 2/3 | 3/3 | 3/3 |

Random-split test data loss over the same seeds: 0.01753 +- 0.00821. 5 of 9 held-out stars are worse
(0.8, 1, 1.2, 4, 5 Msun); mean over stars 0.222 +- 0.031, median 0.0312 +- 0.0104. Held-out loss is at
or below the random-split loss for 1.5, 1.8 and 2 Msun on every seed, close to it at 3 Msun, and well
above it at the extrapolation stars (0.8, 5 Msun) and at 1.0-1.2 Msun. The 0.8 and 1.0 Msun stars have
only 9 and 8 snapshots, so their estimates are noisy.

Per-star loss on the random split (`scripts/per_star_random_split.py`, same seeds; full table in
`outputs/per_star_random_split/summary.md`) separates the two failure kinds. 1.2 Msun is fitted well when its
snapshots are in training (test loss 0.0108, below the overall 0.0175) but is 6-28x worse when held out, so it
lacks coverage from neighbouring stars (below it only 0.8 and 1.0 Msun, 17 snapshots). 0.8 and 1.0 Msun have
high training loss even when seen (0.20 and 0.14 vs median 0.0147 over stars) and only 0-5 test snapshots per
seed, so the random-split baseline barely measures them. In this checkpoint (seed 42) the 0.8 Msun star has no
test snapshot and 1.0 Msun has one.

## Attention heads

See `outputs/attention_heads_comparison_dedup_12track/summary.md` (1 vs 4 heads, 3 seeds, 1605 snapshots,
random split and every star held out). No difference is significant; the checkpoint uses 1 head.

Reproduce:

```powershell
.venv\Scripts\python.exe -m stellar_analyzer prepare-pinn --job data\raw\MESA-Web_Job_03242664908 --job data\raw\MESA-Web_Job_07072672332  # ...one --job per raw job (raw jobs are not in git)
.venv\Scripts\python.exe -m stellar_analyzer train-pinn --config configs\pinn_training.json
.venv\Scripts\python.exe -u scripts\loto_validation.py --seeds 0 1 2
```

Checkpoints store the model state, architecture, training configuration, loss history, split sizes,
split method, validation loss and held-out test loss.

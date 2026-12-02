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

> Superseded: the table below is single-seed on the old 1608-snapshot dataset. The 3-seed rerun on the
> deduplicated data goes to `outputs/loto_validation/`; this section will be replaced from it.

The random split puts neighbouring snapshots of every star in both train and test, so 0.00904 measures
interpolation within known stars. `scripts/leave_one_track_out_pinn.py` holds out every snapshot of one
star, trains on the other eight (early stopping on 15% of the training stars), and evaluates on the
held-out star only. Full table: `outputs/leave_one_track_out/summary.md`.

| Held-out star (Msun) | 0.8 | 1.0 | 1.2 | 1.5 | 1.8 | 2 | 3 | 4 | 5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Snapshots held out | 12 | 8 | 288 | 292 | 244 | 225 | 194 | 173 | 172 |
| Held-out loss | 1.238 | 0.221 | 0.0524 | 0.0106 | 0.0081 | 0.0096 | 0.0164 | 0.0348 | 0.0579 |
| Ratio to random-split test loss | 137x | 24x | 5.8x | 1.2x | 0.9x | 1.1x | 1.8x | 3.8x | 6.4x |

8 of 9 held-out stars are worse than the random-split test loss (mean 0.183, median 0.0348). The PINN
generalizes to an unseen star inside the densely sampled 1.5-3 Msun range, degrades towards 1.2 and
4-5 Msun, and fails at 0.8-1.0 Msun, where the training set has almost no low-mass coverage (12 and 8
snapshots). A "generalizes to unseen stars" claim is only supported for 1.5-3 Msun.

## Attention heads

See `outputs/attention_heads_comparison_dedup_12track/summary.md` (1 vs 4 heads, 3 seeds, 1605 snapshots,
random split and every star held out). No difference is significant; the checkpoint uses 1 head.

Reproduce:

```powershell
.venv\Scripts\python.exe -m stellar_analyzer prepare-pinn --job data\raw\MESA-Web_Job_03242664908 --job data\raw\MESA-Web_Job_07072672332  # ...one --job per raw job (raw jobs are not in git)
.venv\Scripts\python.exe -m stellar_analyzer train-pinn --config configs\pinn_training.json
.venv\Scripts\python.exe scripts\leave_one_track_out_pinn.py
```

Checkpoints store the model state, architecture, training configuration, loss history, split sizes,
split method, validation loss and held-out test loss.

# Model Checkpoints

`*.pt` files here are gitignored, so no checkpoint is committed. The current local checkpoint
`models/pinn_checkpoint.pt` was trained on 2026-11-27:

- Data: `data/processed/pinn_dataset.npz`, 1608 snapshots from 10 independent MESA-Web tracks
  (initial masses 0.8-5.0 Msun), 500 radial points x 15 features. Snapshots older than 14 Gyr are excluded;
  the duplicate runs `07072672334` and `08042673002` are dropped automatically (identical inlists).
- Config: `configs/pinn_training.json` (max 300 epochs, batch 32, lr 1e-3, AdamW weight decay 1e-4,
  lambda_physics 0.01, patience 20, 1 attention head, seed 42), trained on CUDA.
- Split: random 70/15/15 per snapshot, 1126 / 241 / 241.
- Early stopping at epoch 250 (best validation at epoch 230): best validation loss 0.00835, held-out
  test loss 0.00904.

Caveat: the split is per snapshot, so neighbouring snapshots of one track land in both train and test.
The test loss measures interpolation within known tracks, not generalisation to an unseen star.
Leave-one-track-out (`stellar_analyzer/core/validation.py`) has not been run.

Reproduce:

```powershell
.venv\Scripts\python.exe -m stellar_analyzer prepare-pinn --job data\raw\MESA-Web_Job_03242664908 --job data\raw\MESA-Web_Job_07072672332  # ...one --job per track
.venv\Scripts\python.exe -m stellar_analyzer train-pinn --config configs\pinn_training.json
```

Checkpoints store the model state, architecture, training configuration, loss history, split sizes,
validation loss and held-out test loss.

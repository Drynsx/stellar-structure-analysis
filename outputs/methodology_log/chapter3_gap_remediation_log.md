# Chapter 3 gap remediation: procedure log

Plan followed: `plans/01-chapter3-gap-remediation.md`. Environment: Windows, `.venv` (Python 3.12), pytest.
Run tests with `.venv\Scripts\python.exe -m pytest -q --basetemp .pytest-tmp-run`.

**Provenance warning.** Phases 1-4 and 6 were done in an earlier session and no step-by-step notes were saved
to `outputs/` at the time. Their entries below are reconstructed from the git diff and the session record, and
marked "(reconstructed)". Phases 5 and 7 were logged as they were done. From here on, every phase appends here.

## Status

| Phase | Topic | Status |
|---|---|---|
| 1 | Error propagation, five drivers + local n(r) | done (reconstructed) |
| 2 | Global vs local-average consistency (Section 1.5a) | done (reconstructed) |
| 3 | Relative contribution % as core function | done (reconstructed) |
| 4 | PINN training regimen | done (reconstructed) |
| 5 | Multi-head additive attention | done |
| 6 | HDF5 gzip level 6 | done (reconstructed) |
| 7 | FITS / VOTable readers | done |
| 8 | External comparison (SSM / asteroseismology) | code done; no real reference data, PSI not implemented |
| 9 | PostgreSQL storage module | code done; not yet run on a real PostgreSQL server |
| Final | Verification sweep | pending (see "Open items") |

## Phase 1 (reconstructed): error propagation
- `stellar_analyzer/core/uncertainty.py`: finite-difference propagators `propagate_delta_n_{rad,mu,conv,nuc,deg}_error`
  and `propagate_local_n_error`. `stellar_analyzer/core/local_fit.py` gained the supporting diagnostics.
- Tests in `tests/test_cli_and_pinn.py` import each propagator.
- `scripts/build_paper_report_data.py` emits `driver_error_propagation.csv` and `local_n_error_propagation.csv`.

## Phase 2 (reconstructed): local vs global consistency
- Added `compute_local_global_consistency(n_local, radius_fraction, n_global)` to `core/deviation_drivers.py`.
  It takes the trapezoid average of `n_local` over radius fraction (NaNs dropped) and returns
  `n_local_avg`, `n_global`, `delta_local_global = n_global - n_local_avg`.
- `core/pipeline.py::_analyze_profile` calls it and stores `result["local_global_consistency"]`.
- Test: `tests/test_smoke.py::test_local_global_consistency_is_finite_and_near_zero_for_synthetic_star`
  (finite, |delta| < 1.0 for the synthetic Sun).

## Phase 3 (reconstructed): contribution percent
- `result["contribution_percent"]` is produced in the core pipeline and consumed by
  `scripts/build_paper_report_data.py` (writes `contribution_percentages.csv`).

## Phase 4 (reconstructed): PINN training regimen (`ml/pinn_model.py`)
batch size 32, Adam weight decay 1e-4, `StepLR(step_size=50, gamma=0.5)`, early-stopping patience 20,
gradient clipping at norm 1.0, mixed precision (autocast + GradScaler) enabled only on CUDA.
Verification at the time: `tests/test_cli_and_pinn.py` all passing.

## Phase 5: multi-head additive attention
Decision (user, this session): additive (Bahdanau tanh) multi-head; default `num_heads=1` must reproduce the
current model exactly, because the drafted results chapter was produced with single-head attention.

Steps:
1. Read `RadialAttention` / `StellarPINN` in `stellar_analyzer/ml/pinn_model.py`.
2. `RadialAttention(width, num_heads=1)`: the score MLP's last layer now outputs `num_heads` scores
   (one softmax over radius per head); the value projection stays `Linear(width, width)` and is split into
   `num_heads` slices of `width/num_heads`; each head pools its own slice; the outputs are concatenated and
   added to the input (residual kept). Raises `ValueError` if `width % num_heads != 0`; raises if the output
   shape differs from the input. Layer order, parameter names and shapes are the same as before, so under the same
   seed the initial weights are identical and old checkpoints load unchanged.
3. `last_weights` (detached, `[batch, radius, heads]`) is stored on each forward for plotting per-head attention.
4. `StellarPINN(..., num_heads=1)`; `architecture` dict now includes `num_heads`. `load_pinn_weights` rebuilds with
   `StellarPINN(**architecture)`, and old checkpoints without the key fall back to 1.
5. `TrainingConfig.num_heads = 1`; `train_pinn` builds `StellarPINN(num_heads=config.num_heads)`;
   CLI flag `train-pinn --num-heads N` (config JSON key `num_heads` also works).

Tests (`tests/test_cli_and_pinn.py`):
- `test_single_head_attention_reproduces_legacy_model_exactly`: a frozen copy of the pre-change layer vs the new one,
  same seed, same input, `torch.equal` (bitwise) at layer level and at full `StellarPINN` level. **Passed.**
- `test_multi_head_attention_preserves_shape_and_head_weights_normalise`: shape kept, weights sum to 1 over radius
  per head, bad divisibility rejected, `num_heads` in `architecture`. **Passed.**
- Existing `test_pinn_forward_and_physics_loss_are_differentiable` still passes.

Comparison 1 vs 4 heads: `scripts/compare_attention_heads.py` (width 128, depth 5, 100 epochs max, CPU, seeds 0-4,
dataset `data/processed/pinn_dataset.npz`: 8 profiles, split 6/1/1). Raw: `outputs/attention_heads_comparison/results.json`.

| heads | val loss (mean ± sd) | test loss (mean ± sd) |
|---|---|---|
| 1 | 0.04690 ± 0.01121 | 0.08554 ± 0.04144 |
| 4 | 0.04141 ± 0.00694 | 0.07492 ± 0.04228 |

Conclusion: not reportable as an improvement. The difference (0.011 in test loss) is about a quarter of the
seed-to-seed standard deviation, the test split is a single profile, and 4 heads wins on only some seeds.
Keep `num_heads=1` for all thesis numbers. Revisit only after more tracks are added (more than 8 profiles).

## Phase 6 (reconstructed): HDF5 gzip level 6
`ml/training_data.py::prepare_hdf5_grid_dataset` uses `compression="gzip", compression_opts=6` on `features`
and `profiles`. Covered by the existing HDF5 dataset test.

## Phase 7: FITS / VOTable readers
Decision (user): install astropy; import lazily; minimum version in requirements; synthetic round-trip test that
skips without astropy.

Steps:
1. Installed `astropy>=6.0` into `.venv` (resolved to 8.0.2).
2. `requirements.txt`: `astropy>=6.0`. `pyproject.toml`: new `astro` extra and added to `dev`; it is **not** a hard
   dependency, so the package still works without it.
3. `core/data_loader.py`: `_read_astropy_table(path, fmt)` (astropy imported inside it only; a clear
   `ImportError` message if absent). `load_stellar_model` dispatches `.fits/.fit/.fts` to FITS and
   `.vot/.votable/.xml` to VOTable. Only 1-D numeric columns are read; masked values become NaN; columns are
   canonicalised through the same alias table as the HDF5 reader; a table lacking radius, density or pressure
   raises `ValueError`.
4. Units are recorded, not converted: `metadata["column_units"]` (by normalised source column) and
   `metadata["units"]` (by canonical name). Consequence: a file in non-CGS units is loaded as is. Add conversion
   before analysing real Kepler/Gaia data if their columns are not already in CGS.
5. Tests, `tests/test_astropy_readers.py`: write a synthetic table (cm, g/cm3, dyn/cm2, K) as FITS and as VOTable, read
   back, compare values and units; reject a table without profile columns; the module skips via
   `pytest.importorskip` when astropy is missing. **Passed.**
6. Not done: no real Kepler/Gaia file has been tried. The readers handle profile tables only, not catalogue
   columns such as asteroseismic frequencies.

## Phase 8: external comparison (code done; reference data and PSI still missing)
Claim from user: Model S + Kepler LEGACY data and `external_validation.py` / `validate-external` already exist in
`data/reference/` and `stellar_analyzer/db/`. Checked the working tree, `git branch -a`, stash and worktrees:
**none of it exists here** (no `data/reference/`, no `stellar_analyzer/db/`, no such module or CLI command, no tests). Built what
could be built honestly, with no fabricated numbers.
- `stellar_analyzer/core/external_comparison.py`: `compute_external_deviation` (delta_n, relative), `rms`,
  `log_density_rms` (RMS of log10 rho difference on the overlapping radius grid), `load_reference_profile`
  (any format `load_stellar_model` reads), `compare_to_reference(result, reference, teff=None)` (fits the reference's
  n_global, then compares). Named per the plan (`external_comparison`), not `external_validation`.
- CLI: `validate-external --reference FILE [--profile N] [--job DIR] [--teff K] [--output FILE]`, with a guide card
  and an interactive guide branch. Errors out if `--reference` is missing (no data is bundled).
- **PSI is not computed** (`psi: null`): the thesis definition is not in the repo; the plan says to re-read the PDF
  first. The RMS here is a plain RMS of log10-density differences, which may differ from the thesis RMS.
- Not wired into `pipeline.py` as an automatic step; it is a separate command.
- Tests (`tests/test_external_and_storage.py`): arithmetic checks, self-comparison (delta_n = 0, RMS = 0; a
  self-consistency check only, not validation against a real model), CLI run and missing-reference failure.
- STILL NEEDED from user: the real Model S table and Kepler LEGACY values from their published sources, plus the thesis
  RMS/PSI formulas.

## Phase 9: PostgreSQL storage (code done; never run against a real server)
- `stellar_analyzer/storage/schema.sql`: tables `stars`, `analyses`, `deviations`, `profile_blobs`, `profile_chunks`;
  indexes on star name, `analyses.star_id`, status and driver. Idempotent (`IF NOT EXISTS`).
- `stellar_analyzer/storage/database.py`: `connect` (psycopg 3 or psycopg2, imported lazily), `apply_schema`,
  `save_result_to_db(result, conn)` (single transaction, rollback on error), `load_profile_from_db`. The profile is an
  in-memory HDF5 file (`h5py` fileobj driver), gzip level 6, split into 1 MiB BYTEA chunks, sha256 checked on reload.
- `pyproject.toml`: optional extra `db = ["psycopg[binary]>=3.1"]`; `schema.sql` registered as package data.
- Tests: blob round trip/compression/chunking, schema contents, and the save/reload sequence against a **fake
  connection**; plus one real-Postgres test that is skipped unless `STELLAR_TEST_DATABASE_URL` is set.
  Result: 6 passed, 1 skipped. **The SQL has not been executed on PostgreSQL**; the skipped test must be run
  against a disposable database before this is called verified.
- Directory name `storage/` follows the plan, not `db/` as the user described.

## Verification so far
Before regeneration: 42 passed, 2 failed (`tests/test_paper_report_data.py`, `FileNotFoundError:
paper_report_data/MANIFEST.csv`, because the folder was deleted in the working tree). After regeneration: 44 passed. After Phases 8-9 code: 50 passed, 1 skipped (Postgres integration).

## Evidence regeneration (user-approved)
Ran `$env:PYTHONPATH="."; .venv\Scripts\python.exe scripts\build_paper_report_data.py` with default arguments
(single bundled job, 8 profiles, no bootstrap).
- Result: `paper_report_data/` recreated, including the new files `local_n_error_propagation.csv`,
  `driver_error_propagation.csv` and the `plots/` folders.
- Spot check of `global_fits.csv` against the committed version: `n_global`, `K`, `rho_c`, `alpha` and
  reduced chi2 are identical. The only change is the `star_id` / profile file names, which now carry a job prefix
  (`mesa_model_j00_0001_profile_01` instead of `mesa_model_0001_profile_01`). Any thesis text or table that quotes
  the old IDs needs updating. I did not diff every file in the package.
- Full suite afterwards: **44 passed, 0 failed.**

## Open items
- `outputs/paper_report_data_bundle/` (and `.zip`) is a separate older snapshot and was **not** regenerated.
- Grep for leftover TODOs; re-diff against the plan checklist.
- Phases 8 and 9 need input from the user.

## Session 2026-11-26: multitrack expansion, PINN training, evidence metadata
Goal: use all 12 bundled MESA-Web tracks (`data/raw/mesa_web_jobs_manifest.csv`, 0.55-2.88 Msun) instead of the
single 1 Msun track, train the PINN, and remove stale hard-coded values from the evidence builder.

Starting state: evidence package and `data/processed/pinn_dataset.npz` built from 1 track / 8 profiles;
`models/pinn_checkpoint.pt` trained on that 8-profile set with the old config (batch 4, patience 30);
`configs/pinn_training.json` still held batch 4 / patience 30. Full suite: 50 passed, 1 skipped.

Changes:
1. `configs/pinn_training.json`: batch 32, patience 20, `weight_decay` 1e-4, `num_heads` 1 (now matches
   `TrainingConfig` and the Phase 4 regimen).
2. `ml/training_data.py::prepare_mesa_datasets`: skips snapshots with `star_age` outside [0, 14] Gyr and records
   `excluded_age_over_14_gyr_per_job` in the dataset metadata; `snapshots_per_job` now counts used snapshots.
   Reason: low-mass tracks run into white-dwarf cooling (last snapshot of `MESA-Web_Job_08042672988` is 44.0 Gyr,
   `07072672332/4` 28.1 Gyr), which the pipeline's age validation rejects. Same rule the evidence builder already used.
3. `core/piecewise_fit.py`: SLSQP stopping at its iteration limit (status 9) is no longer a hard error when the
   continuity constraint is met (max error <= 1e-8). The fit is kept with `success=False` and the SLSQP message,
   both written to `piecewise_fits.csv`. Any other SLSQP failure, or a constraint violation, still raises.
   Trigger: a late-evolution snapshot stopped at the limit with continuity error 3.7e-10.
   Consequence for the thesis: piecewise rows with `success=False` are not fully converged in chi2 and should be
   flagged or excluded where piecewise n values are quoted.
4. `scripts/build_paper_report_data.py`:
   - `training_readiness.json` no longer hard-codes `pinn_trained: false`, batch 4 / patience 30, or the
     "one track" blocking reason. It reads `configs/pinn_training.json`, the dataset metadata, and, if a checkpoint
     exists, its stored metrics, architecture, config and sha256. Adds `split_method` (random per-snapshot split; see
     caveat below). Keys renamed: `available_models` -> `evidence_package_models`, `available_stellar_tracks` ->
     `evidence_package_tracks`.
   - `storage_evidence.json`: input formats now include FITS and VOTable; lists the HDF5 gzip-6 grid and the optional
     `stellar_analyzer.storage` PostgreSQL module (`database_required` stays false).
   - Section 4.3 markdown: the sentence about "additional 0.8, 2.0 and 5.0 Msun tracks" is now generated from the
     source manifest (track count, mass range, uncovered target masses).
   - Package README: PINN note and the >14 Gyr exclusion are stated from actual state.
5. `tests/test_paper_report_data.py`: no longer hard-codes 8 profiles or `pinn_trained is False`; checks counts against
   `source_manifest.csv`, that each classification equals `|delta_global| > 5`, and finite checkpoint metrics if trained.

Verification after changes 1-3: `tests/test_smoke.py` + `tests/test_cli_and_pinn.py` 37 passed.

### PINN dataset (12 tracks)
Command: `prepare-pinn --job <each of the 12 data/raw/MESA-Web_Job_* dirs> --output data/processed/pinn_dataset.npz`.
First attempt failed on age > 14 Gyr (change 2), second on the piecewise iteration limit (change 3); third succeeded.
- Result: 1779 snapshots x 500 radial points x 15 features; all features, profile targets and delta_n finite.
- Excluded for age > 14 Gyr: 1290 snapshots (`07072672332`: 497, `07072672334`: 497, `08042672988`: 296; 0 elsewhere).
- Consequence: the three 0.55 Msun tracks contribute only 3, 3 and 9 snapshots, so the lowest-mass bin is
  thinly sampled. The other nine tracks keep every snapshot (168-292 each; the 1 Msun reference track has 8).
- Previous 8-profile checkpoint backed up outside the repo before retraining (not part of the evidence).

### Interruption and restart
The first background runs of PINN training and the evidence rebuild were killed when the Claude session ended
(no output written; `paper_report_data/` was left holding only its README and the checkpoint was untouched).
Both were relaunched as detached processes with logs kept outside the repo.

### PINN training (12-track dataset)
Command: `train-pinn --data data/processed/pinn_dataset.npz --config configs/pinn_training.json`.
Ran on CUDA (a GPU is available; mixed precision active), about 9 minutes.
- Split 1245 / 267 / 267 (train / validation / test), seed 42.
- Best validation loss 0.01043 (epoch 284); held-out test loss 0.01943.
- Ran all 300 epochs: early stopping (patience 20) never triggered and validation loss was still falling
  (0.0241 at epoch 50, 0.0122 at 200, 0.0107 at 300). The model is not fully converged; more epochs would
  likely lower the loss further. Numbers above are for the 300-epoch regimen as specified.
- Caveat: the split is random per snapshot, so neighbouring snapshots of the same track sit in train and test.
  The test loss is therefore an interpolation-within-track score, not generalisation to an unseen star.
  Leave-one-track-out (`core/validation.py::leave_one_track_out`) is the stricter test and has not been run.
- Earlier 8-profile checkpoint (val 0.0620, test 0.0415, split 6/1/1) is superseded.

### Attention heads, rerun on 12 tracks
`scripts/compare_attention_heads.py` gained `--device` (default stays `cpu`, so earlier runs reproduce).
Rerun: heads 1 vs 4, seeds 0-4, 300 epochs, CUDA, output `outputs/attention_heads_comparison_12track/`
(the 8-profile result in `outputs/attention_heads_comparison/` is kept as is).

Result (5 seeds each, test loss on the same random 70/15/15 split per seed):

| heads | val loss (mean ± sd) | test loss (mean ± sd) |
|---|---|---|
| 1 | 0.01966 ± 0.01292 | 0.02512 ± 0.00561 |
| 4 | 0.01736 ± 0.01325 | 0.02096 ± 0.00771 |

- 4 heads had the lower test loss in 4 of 5 seeds; paired mean difference -0.0042 (sd 0.0043),
  paired t = -2.2 with 4 df, two-sided p about 0.10. Not significant at 0.05, and the gap is smaller than
  the seed-to-seed spread of either setting.
- Decision: default stays `num_heads = 1`. The thesis can report multi-head attention as implemented and
  tested with a small, non-significant improvement; more seeds or a leave-one-track-out split would be
  needed to claim a benefit.

## Session 2026-11-27: merge with origin/main, evidence rebuild

### Evidence rebuild, first attempt (failed)
The detached 12-track build (`--max-snapshots-per-job 8 --bootstrap 1000`) ran about 57 minutes, then a
bootstrap worker process died (`BrokenProcessPool`). The bootstrap step kept results only in memory, so
nothing was saved and `paper_report_data/` held only its README. Likely cause: the attention-head
comparison was training on the same machine at the same time; not confirmed.

Fix in `scripts/build_paper_report_data.py::_bootstrap_evidence`: each profile's bootstrap result is
appended to `data/processed/bootstrap_partial.jsonl` (gitignored) as it finishes, keyed by track,
profile, resample count and base seed. A rerun skips finished profiles, and a dead worker pool is
rebuilt up to three times before the build fails. Results and seeds are unchanged by this.

### Merge with origin/main
`origin/main` had two commits not in the local branch (made 2026-11-10/12 in another session):
`d703290` (multi-head attention, FITS/VOTable catalog readers, `core/external_validation.py` with
bundled Model S and Kepler LEGACY reference samples, `stellar_analyzer/db/` PostgreSQL storage) and
`7e8a067` (`--bundle` option for the evidence package). The local branch had `446b409` (11 extra MESA
tracks), so the histories had diverged.

Steps: local uncommitted work stashed (diff also saved outside the repo), `git pull --no-rebase origin main`
(clean merge commit, not pushed), stash reapplied. Conflicts and how they were resolved:
- `ml/pinn_model.py`, `tests/test_cli_and_pinn.py`: kept the local `RadialAttention` (one score network with
  `num_heads` outputs, value channels split across heads). It keeps the original parameter names, so the
  8-profile checkpoint and the new 12-track checkpoint load, and it is the version the head comparison
  above measured. The upstream version (separate `scores`/`values` lists per head) was dropped along with
  its tests. A duplicate `num_heads` field in `TrainingConfig` and a duplicate `--num-heads` flag were removed.
- `cli.py`: both sides registered `validate-external`. Kept upstream's (`validate-external mesa|profile`,
  uses `core/external_validation.py` and `data/reference/`); removed the local one that took `--reference`.
  The local `core/external_comparison.py` module and its unit tests stay but are no longer wired to the CLI.
- `scripts/build_paper_report_data.py`: kept both `--bundle/--bundle-dir` and `--max-snapshots-per-job`.
- `pyproject.toml`: extras merged (`fits`, `astro`, `db` with both psycopg2 and psycopg 3, `full`).
- `paper_report_data/*`: being regenerated, so the conflict there does not matter.
- `tests/test_cli_and_pinn.py::test_prepared_dataset_has_expected_schema`: now checks shapes against the
  dataset's own sample count instead of a hard-coded 8.

Open after the merge:
- Two storage modules now exist (`stellar_analyzer/db/`, upstream, psycopg2; `stellar_analyzer/storage/`,
  local, psycopg 3). Keep one.
- Upstream's `external_validation.py` computes PSI and ships `data/reference/model_s_profile.csv`
  (34 rows; its header then said 33) and `kepler_legacy_sample.csv`, citing Christensen-Dalsgaard et al. 1996 and Lund /
  Silva Aguirre et al. 2017 (via Bellinger et al. 2020). These values and the PSI formula have not been
  checked against the cited sources or the thesis text in this session. Check them before quoting any
  external-validation number.
  - Update 2026-12-02: Model S checked row by row against `cptrho.l5bi.d.15c` (commit `d3734ee`); one row's
    Gamma_1 and T were corrected, and the header now says 34 rows. Kepler LEGACY was re-verified in `db19fdd`.
    PSI remains an operational definition with no source to check against.

Tests after the merge: 69 passed, 6 skipped (`test_paper_report_data.py` excluded until the rebuild finishes).

### Evidence rebuild, second attempt
Relaunched detached with `--bundle`. 86 profiles across the 12 tracks (tracks with fewer than 8 valid
snapshots after the 14 Gyr cut contribute all they have). Results to follow.

Result (2026-11-27, about 40 minutes, no worker failures, exit 0; bundle zip written to
`outputs/paper_report_data_bundle.zip`):
- 86 profiles from 12 tracks: 8 per track except `07072672332` and `07072672334` (3 each, the rest are
  older than 14 Gyr). All 86 piecewise fits converged (`success=True`). Bootstrap: 1000 resamples per profile.
- Screening: 67 Normal, 19 Anomaly (`|delta_global| > 5`). delta_global ranges from -15.48 to +1.28, median |delta_global| 3.05.
- `training_readiness.json` picks up the 12-track checkpoint (split 1245/267/267, test loss 0.01943).
- `multitrack_readiness.json`: ready, all four target masses (0.8, 1.0, 2.0, 5.0 Msun) covered, 12 leave-one-track-out folds.
- Full test suite after the rebuild: 73 passed, 6 skipped (the skips need astropy/PostgreSQL extras or a live server).

Findings that change earlier statements:
1. **Mass column is current mass, not initial mass.** `mass_msun` in `source_manifest.csv` (and in
   `data/raw/mesa_web_jobs_manifest.csv`) is each snapshot's `star_mass`. Initial masses (largest per track)
   are 0.8, 0.8, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 3.0, 4.0, 5.0 and 5.0 Msun. The earlier "0.55-2.88 Msun, no 5 Msun
   track" statement in this log came from the final masses and is wrong: two 5 Msun tracks exist
   (`07232672690`, `08042673002`). The coverage gate measures the largest mass per track, so it counts 5 Msun correctly.
   `mesa_web_jobs_manifest.csv` should be relabelled as final mass, or given an initial-mass column.
2. **Duplicate tracks.** `07072672332` and `07072672334` have identical inlists and byte-identical profiles,
   so they are one run uploaded twice. `07232672690` and `08042673002` have identical inlists and near-identical
   results (172 vs 168 profiles, delta_global equal to about 1e-4). So there are 10 independent tracks, not 12.
   Consequences: the 12 leave-one-track-out folds leak (a held-out duplicate's twin stays in training), and
   the PINN random split already mixes them. Drop one of each pair, or group each pair as one track.
3. **Where the anomalies are.** 12 of the 19 anomalies have n_global pinned at about 8.0, the upper bound of the
   global fit, with delta_global about -15.4. These are the final snapshots of the 4 and 5 Msun tracks, where the
   star has shed mass down to a 0.78-0.89 Msun remnant at 0.106-0.193 Gyr (post-AGB / white-dwarf structure).
   These are fit-bound cases outside the regime the five-driver model covers, not new physics. The other 7
   anomalies (delta_global -5.1 to -6.9) are evolved snapshots of the 1.2-5 Msun tracks. For the thesis, report
   the bound-pinned remnants separately, or exclude snapshots past the AGB, so they don't count as discoveries.
4. **Evolution-stage label is crude.** `evolution_stage` is "pre-main-sequence" if age < 1e8 yr, otherwise
   "main-sequence" (`scripts/build_paper_report_data.py`, around line 458). That mislabels every late stage,
   including the remnants above, as main-sequence. A label based on central H/He abundance would be needed
   before stage is quoted in the thesis.

Status: the evidence package is regenerated and consistent with the current code, but findings 1-4 should be
resolved (or stated as limitations) before its numbers go into Chapter 4.

## Session 2026-11-27 (cont.): fixes for findings 1, 2 and 4, then rebuild and retrain

### Finding 1: initial vs current mass
- `source_manifest.csv` gains `initial_mass_msun` (header `initial_mass`). `mass_msun` stays the snapshot's
  current mass, because that is the physical input the fits and drivers use.
- `core/validation.py::assess_multitrack_manifest` judges target-mass coverage on `initial_mass_msun` when
  present (it falls back to `mass_msun`). The Section 4.3 coverage sentence quotes initial masses.
- `data/raw/mesa_web_jobs_manifest.csv` rewritten with columns `job_dir, initial_mass_msun,
  final_mass_msun, mass_bin, snapshots, duplicate_of`. Mass bins are now based on initial mass. The old
  `mass_msun` column held final masses.

### Finding 2: duplicate tracks
- `core/data_loader.py`: `mesa_job_fingerprint` (SHA-256 of the job's `inlist`) and `deduplicate_mesa_jobs`
  (keeps the first job with each inlist and returns `{dropped: kept}`). A byte-identical inlist means the same
  run: same initial mass, metallicity and controls.
- Used by `prepare_mesa_datasets` (metadata key `excluded_duplicate_jobs`) and by the evidence build
  (prints the skip and writes `excluded_duplicate_tracks` to `multitrack_readiness.json`). No data deleted.
- Bundled result: `07072672334` dropped (duplicate of `07072672332`), `08042673002` dropped (duplicate of
  `07232672690`). 10 independent tracks remain, with initial masses 0.8, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 3.0, 4.0 and 5.0 Msun.
  `07072672332` and `08042672988` are both 0.8 Msun but have different inlists, so both are kept.

### Finding 4: evolution-stage label
New `core/evolution_stage.py::classify_evolution_stage`. It replaces the age < 1e8 yr rule and uses only
header quantities, applying these rules in order:
- X_c > 1e-4 and still within 1e-3 of the track's initial X_c, with L_nuc/L < 0.9: pre-main-sequence.
- X_c > 1e-4 otherwise: main-sequence.
- X_c <= 1e-4, Y_c > 1e-4: core-helium-burning if L_He/L_nuc > 0.1, else post-main-sequence (H-shell / RGB).
- Both exhausted: remnant-cooling if L_nuc/L < 0.1 and center_eta > 5, else post-core-helium-burning (AGB).
The thresholds are conventional order-of-magnitude choices, not taken from the thesis, and are module constants.
Checked against every profile header of all 12 tracks: each track runs PMS -> MS -> post-MS ->
core-He -> post-core-He in order. The 0.8 Msun tracks show brief core-He / post-MS alternation (helium
flashes) and end in remnant-cooling past 28 Gyr; those snapshots are excluded by the 14 Gyr cut anyway.
The 4-5 Msun end states (the n = 8 anomalies) are labelled post-core-helium-burning, not remnant-cooling,
because shell burning still supplies more than 10% of L.

Tests: new `tests/test_evolution_stage_and_tracks.py` (stage rules, duplicate detection on synthetic and bundled
jobs, header reader, initial-mass coverage). `test_multi_job_mesa_dataset_records_track_metadata` now builds
its second track from a copy with a changed inlist, and checks that the same job passed twice is deduplicated.
Suite: 80 passed, 6 skipped.

Previous 12-track checkpoint and dataset (with duplicates) backed up outside the repo before retraining.

### Rebuild and retrain results (2026-11-27, 21:20-21:43)
Chain: `prepare-pinn` (all 12 job folders given, duplicates removed automatically) -> `train-pinn` -> evidence
build (`--max-snapshots-per-job 8 --bootstrap 1000 --seed 42 --bundle`). Bootstrap reused the per-profile cache.

PINN dataset and training:
- 1608 snapshots (was 1779) from 10 tracks; `excluded_duplicate_jobs` records the two dropped jobs.
- Split 1126 / 241 / 241. Early stopping triggered at epoch 250 (best validation at epoch 230), so this run
  converged under the patience-20 rule, unlike the 300-epoch run with duplicates.
- Best validation loss 0.00835; held-out test loss 0.00904 (was 0.01043 / 0.01943).
- The random per-snapshot split still lets neighbouring snapshots of one track sit in train and test, so the
  loss is still within-track interpolation. Leave-one-track-out has not been run.

Evidence package:
- 75 profiles from 10 tracks, initial masses 0.8-5.0 Msun. `multitrack_readiness.json`: ready, all four
  target masses covered, 10 leave-one-track-out folds, duplicates listed under `excluded_duplicate_tracks`.
- 75/75 piecewise fits converged.
- Screening: 62 Normal, 13 Anomaly. Stage vs classification:

| stage | Anomaly | Normal |
|---|---|---|
| pre-main-sequence | 0 | 17 |
| main-sequence | 0 | 9 |
| post-main-sequence | 0 | 15 |
| core-helium-burning | 0 | 4 |
| post-core-helium-burning | 13 | 17 |

- Every anomaly is in the post-core-helium-burning (AGB / post-AGB) stage; none occur from the PMS through
  core helium burning. By initial mass: 1.5, 2.0 and 3.0 Msun one each, 4.0 Msun four, 5.0 Msun six. Four of the 13 have
  n_global pinned at the fit's upper bound (about 8). This is the clearest statement for Chapter 4: the five-driver model
  accounts for structure through core helium burning, and its residual grows past the threshold in late
  shell-burning phases of intermediate-mass stars, where n_global approaches the bound.
- Section 4.3 coverage sentence now reads "75 imported MESA-Web snapshots from 10 evolutionary tracks (initial
  masses 0.8-5 Msun). All target masses of the multitrack design are covered."

Tests after rebuild: 84 passed, 6 skipped (full suite, including `test_paper_report_data.py`).

Still open: finding 3 (decide whether AGB / bound-pinned snapshots are reported separately or excluded);
leave-one-track-out PINN validation; the PSI formula and the Model S / Kepler values from `origin/main`;
choosing one storage module; committing.

## Session 2026-12-03: Chapter 4 open items 1-4 (hydrostatic check, chi^2, fitter bound, nuclear error)

### Hydrostatic check (was: 46/73 regridded profiles fail)
- Diagnosis: the same pointwise test on each MESA model's native grid passed 55/73 vs 27/73 on the 500-point
  uniform regrid. An integral form (integrate dP/dr = -G m rho / r^2 inward from the surface, compare |P_int - P|/P)
  gives native-grid median residuals of 0.3-0.9% for every snapshot (max 8.6%, from MESA's cell-centre vs cell-face
  staggering). On the regrid the worst-point error reaches about 100-200% for evolved stars: the uniform grid's first step
  (R/499) is larger than a giant's core.
- Change (`core/preprocess.py`): `hydrostatic_pressure_residual` (integral form) and `check_hydrostatic_equilibrium`
  now use it with the same thresholds as before (median <= 5%, p95 <= 25%, r/R <= 0.98). `preprocess_profile` judges the
  input on its native grid (`hydrostatic_ok`) and reports the regrid separately (`regrid_hydrostatic_*`).
- Result: 73/73 native pass. The regrid passes the bulk criterion 73/73, but its worst-point error median by stage is
  3% (PMS), 5% (MS), 113% (post-MS), 95% (core-He), 102% (post-core-He).

### Grid sensitivity of n_global (new finding)
Refitting the Lane-Emden model on the native grid changes n_global by stage median +0.35 (PMS), -1.63 (MS), +5.27
(post-MS), +3.76 (core-He), +4.97 (post-core-He). 41 native fits sit at the n = 8 bound. The fit weights every point
equally, so n_global depends on radial sampling. New `grid_sensitivity.csv` and Chapter 4 Table 4.4b. Chapter 4 now says
only the stage trends of the uniform-grid n_global are robust for evolved stars; a mass- or log-r-uniform grid would
fix resolution but means regenerating everything, including the PINN dataset. Not done; it's a methods decision for the author.

### Piecewise vs single polytrope, like-for-like (was: chi^2 on different quantities)
`fit_piecewise` now also fits a single polytrope ln P = ln K + gamma ln rho on the same residuals and weights and runs a
nested F-test (2 vs 4 free parameters; the 6 piecewise parameters minus 2 continuity constraints). New columns
`chi2_single_polytrope`, `n_single_polytrope`, `f_statistic`, `f_test_p_value`. Result: the three-zone fit is better at
p < 0.05 for 71/73 snapshots (median F 133.8; median reduced chi^2 0.23 single vs 0.14 piecewise). This supports the
Chapter 3 claim on a like-for-like basis.

### Fitter bound
`GlobalFitResult.at_bound` (n_global >= 8 - 0.01) is now written to `global_fits.csv`; Chapter 4 already reported these
5 fits as a lower bound. Raising the bound makes no physical sense (n >= 5 has no finite surface), so it was left at 8.

### Nuclear-concentration error (was: sigma 1.64 > term <= 0.5)
Cause: `propagate_delta_n_nuc_error` added a constant (1% of peak epsilon, 1% of median rho, 1% of R) to every zone,
adding luminosity to the envelope. The term is a ratio of integrals, so a correlated relative error cancels exactly.
New `propagate_delta_n_nuc_error_relative`: 500 seeded Monte Carlo draws of independent 1% per-zone multiplicative errors
on epsilon and rho. Median sigma about 1e-16, max 3.7e-4. 49/73 snapshots have the term at its 0.5 cap (all burning inside
0.1 R), where it is insensitive. The old value is kept as `sigma_delta_n_nuc_additive_offset`.

Evidence rebuilt twice (bootstrap cached); anomaly screening unchanged. Chapter 4 regenerated. Tests: 107 passed,
5 skipped (PostgreSQL integration only). New `tests/test_hydrostatic_and_fit_checks.py` uses an exact n = 1 polytrope.

Not done:
- Model S full-resolution file: needs a download from the source site, so the author's OK is required.
- Dropping the 2026-11-27 stash: blocked by the session's permission classifier, left for the author. A patch copy is
  in the session scratchpad.

### Model S at full resolution (same session, author approved the download)
- Downloaded `cptrho.l5bi.d.15c` (Christensen-Dalsgaard et al. 1996) from
  https://users-phys.au.dk/~jcd/solar_models/ on 2026-12-03: 193,762 bytes, 2482 rows, sha256
  65ecb920ed81b6b41f733cb8ab6f8c30941f7c743b0b6fec831de30e9a7322cc. Kept unchanged in
  `data/reference/model_s_full/` and converted row-for-row to `data/reference/model_s_profile_full.csv`.
  All 34 rows of the bundled subset match the full file exactly.
- Finding: the earlier delta_n = +0.62 ("not consistent") came from fitting the two sides on different grids,
  not from the 34-row sampling. MESA 1 Msun at 4.6 Gyr: n = 3.085 on the 500-point uniform grid, 1.273 on its
  native grid. Model S: 3.071 (34 rows) and 3.098 (full) on a 500-point uniform grid, 2.469 (34 rows) and 1.273 (full)
  on their native grids.
- Change (`core/external_validation.py`): Model S defaults to the full table and is fitted on a grid matched to the
  computed star (same point count, uniform in r/R). The native-grid value is kept in
  `details["ssm_n_global_native_grid"]`, and `external_validation.csv` and the summary gain `reference_n_global_native_grid`,
  `reference_fit_grid` and `reference_rows`.
- Result: delta_n = -0.013, density RMS 2.9% (was 4.7%), PSI 0.987, central-pressure error 2.2%, **consistent**
  (threshold 0.25). Chapter 4 Section 4.5, Figure 4.9 (now the full profile) and limitation 8 regenerated.
- Tests: self-match test now uses the matched grid; a new test checks that the sparse and full files agree on it.
  108 passed, 5 skipped.

### Full radial error propagation for the driver terms (2026-12-03, item 4)
- Gap: the radiation, composition, convection and degeneracy error estimates were evaluated at the innermost
  processed layer only. The anomaly score uses mass-weighted averages over every zone, and the convection,
  composition and degeneracy terms are zero at the centre, so the single-layer sigma did not describe the quantity
  entering delta_global.
- Change: new `propagate_weighted_driver_error` in `core/uncertainty.py`. It recomputes the radial driver from
  perturbed inputs and takes the same mass-weighted average as the pipeline (weights |dM/dr| on the processed grid),
  500 seeded Monte Carlo draws, under two error models: independent per-zone 1% factors, and zone-correlated 1%
  factors (one per input, shared by all zones). Inputs perturbed: radiation (beta, T, rho; beta re-clipped to <= 1),
  composition (mu, H_rho), convection (grad_rad, grad_ad, tau_conv, tau_dyn), degeneracy (T, rho, X = 0.70).
- `driver_error_propagation.csv`: `delta_n_*` / `sigma_delta_n_*` are now the mass-weighted values with per-zone
  sigma, plus `sigma_delta_n_*_correlated`; the old single-layer values are kept as `*_center` columns. The
  propagated base values equal `deviation_summary.csv` exactly for all 73 snapshots.
- Results (medians over 73 snapshots, per-zone / correlated): radiation 0.025 / 0.033 on 2.05; convection 7.1e-4 /
  0.012 on 0.85; degeneracy 2.5e-6 / 3.9e-6 on 0.37; composition 5.5e-3 / 4.1e-5 on 0.004. The composition term is
  built on d ln mu / d ln r, so per-zone noise is amplified by the inverse grid spacing (sigma ~ 1.2x the term),
  while a correlated mu error cancels in the derivative; the term stays negligible either way (max 0.027).
  Largest quadrature sum of driver sigmas on any snapshot: 0.188, far below the anomaly threshold of 5, so the
  screening conclusions are unchanged.
- Chapter 4: error paragraph in 4.2 rewritten, Table 4.7 now has per-zone and zone-correlated sigma columns,
  Figure 4.x (driver error propagation) relabelled as mass-weighted. Rest of the evidence package rebuilt
  byte-identical (bootstrap from cache).
- Tests: new test in `tests/test_hydrostatic_and_fit_checks.py` (base equals the weighted mean, sigma scales
  linearly with input error, per-zone < correlated for a flat profile, correlated mu error cancels). 109 passed,
  5 skipped (PostgreSQL only).
- Not done (deferred by the author): item 3, mass- or log-r-uniform radial grid.

### Radial-grid robustness check instead of a grid switch (2026-12-03, item 3)
- Question: switch the 500-point analysis grid from uniform in r to uniform in mass or log r?
- Test (all 73 snapshots, n_global refitted on each grid built from the native profile): median n_global per stage
  does not converge. Main sequence: 2.72 (uniform r), 2.97 (uniform mass), 2.98 (log r), 1.23 (native). Post-core-He:
  3.03, 3.11, 8.00, 8.00. For evolved stars one Lane-Emden index cannot describe both core and envelope, so a new
  grid would give different, not better, values, and would cost a full bootstrap rerun, PINN retraining and a
  Chapter 4 rewrite.
- Decision (author): keep the uniform-r grid, report grid dependence as a robustness check.
- Change: `scripts/build_paper_report_data.py::_alternative_grid_fits` refits on 500-point log-r and uniform-mass
  grids. `grid_sensitivity.csv` gains n_global and at-bound flags per grid, delta_global per grid (delta_global
  shifts by exactly the change in n_global; drivers kept from the analysis grid), anomaly verdict per grid,
  `anomaly_grid_count` and `anomaly_verdict_robust`.
- Result: anomalies 13 (uniform r), 12 (uniform mass), 5 (log r), 5 (native). 5 of the 13 are anomalous on every
  grid, 4 of those at n = 8 on every grid (lowest n on any grid 7.04), so their |delta_global| is partly set by
  the cap. 8 are grid-dependent. No snapshot normal on the analysis grid becomes anomalous on another grid.
- Chapter 4: new Tables 4.4c (n_global per grid and stage), 4.10b (anomaly count per grid) and 4.10c (per-snapshot
  delta_global per grid); robustness bullet in Section 4.3; limitations 4 and 5 rewritten.
- Tests: exact n = 1 polytrope recovered on both new grids; grid columns internally consistent. 111 passed,
  5 skipped (PostgreSQL only).

### PostgreSQL integration tests (2026-12-03, item 6)
- Author installed PostgreSQL 17 locally (winget), created database `stellar`, and ran `tests/test_db_storage.py`
  with `STELLAR_ANALYZER_DATABASE_URL` set: 14 passed, 0 skipped (author-reported). Credentials are not stored in
  the repository.
- Chapter 4 limitation 9 ("integration tests have not yet run against a live database") removed.

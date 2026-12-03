# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Stellar Structure Analyzer — computational astrophysics CLI. Fits global/local
polytropic indices to stellar radial profiles (from MESA-Web snapshots,
uploaded MIST/MESA profile files, or CSV catalogs), evaluates five physical
deviation drivers (radiation pressure, composition gradient, convection,
nuclear concentration, degeneracy), and screens for anomalies using:

```
delta_global = (n_observed - n_base) - sum(<delta_n_i>)
```

A star is anomalous only when `|delta_global| > 5.0` (see
`stellar_analyzer/core/deviation_drivers.py` `ANOMALY_THRESHOLD`). Also
includes PINN (physics-informed neural net) dataset prep/training scaffolding
for the same profiles.

## Setup

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Requires Python >=3.10. Key deps: numpy, scipy, pandas, h5py, torch, rich,
matplotlib.

## Running the CLI

Installed console command, module form, or the bundled Windows launcher are
equivalent:

```powershell
stellar-analyzer --help
python -m stellar_analyzer --help
.\stellar --help
```

Interactive guided workflows exist per-command via `--guide` (e.g.
`.\stellar screen --guide`) and a full step-by-step builder via `.\stellar guide`.

## Test

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Run a single test file/case:

```powershell
.venv\Scripts\python.exe -m pytest -q tests/test_cli_and_pinn.py::test_name
```

If pytest temp-dir cleanup fails on Windows (locked folders), use a
workspace-owned base temp:

```powershell
.venv\Scripts\python.exe -m pytest -q --basetemp .pytest-tmp-run
```

Tests live in `tests/`. The 5 `test_db_storage.py` integration tests skip
unless `STELLAR_ANALYZER_DATABASE_URL` points at a live PostgreSQL (all 14 pass
against local PostgreSQL 17, database `stellar`, checked 2026-12-03); every
other skip is a bug.

## Architecture

**Entry point**: `stellar_analyzer/cli.py` (`main()`, exposed as the
`stellar-analyzer` console script) builds an `argparse` subcommand tree
(`analyze`, `screen`, `plot`, `batch`, `uncertainty`, `prepare-pinn`,
`train-pinn`, `predict`, `validate-pinn`, `guide`, `help`, ...) and dispatches
into `stellar_analyzer.core.pipeline`. `COMMAND_GUIDES` in `cli.py` drives both
`--guide` question flows and `help` reference cards — keep entries in sync
with actual argparse options when adding/changing flags.

**Core analysis pipeline** (`stellar_analyzer/core/`):
- `pipeline.py` — orchestrates a full analysis: builds/loads a radial profile,
  calls `global_fit`, `local_fit`, `piecewise_fit`, computes the five deviation
  deltas, and assembles the final result dict. Two entry paths: `analyze_star`
  (synthetic surrogate profile from mass/teff/metallicity/age via
  `generate_surrogate_profile`) and `analyze_profile`/`analyze_mesa_job`
  (real imported profiles, normalized through `preprocess.py`).
  `batch_analyze` uses a separate fast vectorized approximation
  (`_fast_row`), not the full physics pipeline — intentional for large CSVs.
- `data_loader.py` — reads MESA-Web job folders and MIST/MESA/BaSTI profile
  files into a `StellarModel`.
- `preprocess.py` — regrids/normalizes a loaded profile onto a common radius
  grid. The hydrostatic check (integral form) judges the input on its native
  grid; `regrid_hydrostatic_*` reports separately how well the 500-point
  uniform grid preserves balance (it under-resolves evolved-star cores, and
  n_global is grid-sensitive: see `grid_sensitivity.csv`, which also refits
  on uniform-mass, log-r and native grids and records the anomaly verdict on
  each. The uniform-r grid is kept on purpose: no grid gives "the" n_global for
  evolved stars, so grid dependence is reported, not corrected).
- `global_fit.py` / `local_fit.py` / `piecewise_fit.py` — the three polytropic
  fitting strategies (single global n, pointwise local n with diagnostics,
  equality-constrained piecewise n).
- `deviation_drivers.py` — the five `calculate_delta_n_*` physics functions
  plus `calculate_global_residual` (the anomaly-score math) and
  `ANOMALY_THRESHOLD`.
- `uncertainty.py` — bootstrap resampling for global-fit uncertainty.
- `constants.py` — CGS physical constants used throughout.
- `validation.py` — input validation helpers.
- `external_validation.py` — the one Phase 8 implementation (Model S +
  Kepler LEGACY, `data/reference/`). Its PSI is an operational definition,
  not a cited formula; label it that way in any report. Model S defaults to
  the full 2482-row table (`model_s_profile_full.csv`, converted from
  `model_s_full/cptrho.l5bi.d.15c`) and is fitted on a grid matched to the
  computed star, because n_global depends on radial sampling.
- `evolution_stage.py` — classifies a snapshot's evolutionary stage.

**Storage** (`stellar_analyzer/db/`): the one PostgreSQL module (psycopg2).
Never add a second storage module.

**ML** (`stellar_analyzer/ml/`): `training_data.py` prepares PINN
datasets (`.npz`/`.h5`) from one or more MESA-Web jobs; `pinn_model.py`
defines and trains the physics-informed network, used by the `train-pinn`,
`predict`, and `validate-pinn` CLI commands. `track_holdout.py` runs
leave-one-track-out validation (`scripts/loto_validation.py`, multi-seed), holding
out one *star* per fold — jobs are grouped by initial mass because some
MESA-Web jobs are the same run saved at a different profile cadence.

**Data**: only `data/raw/MESA-Web_Job_03242664908` (1.0 Msun) is in git; the
other raw jobs (~6.5 GB) live on the author's disk, listed in
`data/raw/mesa_web_jobs_manifest.csv`. Snapshots older than 14 Gyr are
excluded everywhere, and excluded snapshots (age, piecewise success=False) are
reported as their own line item in Section 4.3, never dropped silently.

**UI/output**: `ui.py` wraps `rich` console output (tables, guides, error
formatting) used by the CLI; `cli_art.py` holds every piece of beginner ASCII
art (welcome banner, `help star` diagram, analyze card, anomaly gauge, screen
table, `[ ! ]` error notices, stderr progress bar) and the rules for showing it
(`art_enabled`: never with machine output or non-TTY stdout; `--no-art` /
`STELLAR_NO_ART`; 72 columns; pure ASCII unless `--fancy`). New art goes there
and into `ART_PIECES` so `tests/test_cli_art.py` checks it; `visualization.py` (`PLOT_FIELDS`) renders
Tkinter desktop graph windows and terminal/PNG plots for radial profiles;
`stellar-graphs.pyw` is a no-terminal Windows entry point into the same
graph workspace.

**Evidence/report generation**: `scripts/build_paper_report_data.py`
regenerates the `paper_report_data/` Chapter 3 evidence package (global fits,
deviation profiles, anomaly screening, traceability manifest) from bundled and
`--extra-job` MESA-Web tracks — run after any change to fitting/deviation math
that should be reflected in the thesis evidence. It also picks up
`outputs/loto_validation/results.json` (from `scripts/loto_validation.py`),
`outputs/per_star_random_split/results.json` (from `scripts/per_star_random_split.py`, which
reads the LOTO results) and
`outputs/attention_heads_comparison_dedup_12track/results.json` if present, so run those
first. The thesis build (needs the raw jobs on disk; bootstrap results are
cached in `data/processed/bootstrap_partial.jsonl`):

```powershell
$jobs = Get-ChildItem data/raw -Directory -Filter 'MESA-Web_Job_*' | Where-Object Name -ne 'MESA-Web_Job_03242664908' | ForEach-Object { '--extra-job'; $_.FullName }
.venv\Scripts\python.exe scripts\build_paper_report_data.py @jobs --max-snapshots-per-job 8 --bootstrap 1000 --seed 42 --bundle
```

`src/` contains older standalone scripts (`calc_polytrope.py`,
`data_prep_mesa.py`, `result_saver.py`) predating the `stellar_analyzer`
package; prefer the package code for new work.

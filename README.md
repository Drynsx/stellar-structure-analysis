# Stellar Structure Analyzer

A computational astrophysics toolkit for stellar-structure analysis, anomaly
screening, and physics-informed machine-learning preparation using polytropic
indices.

The system analyzes stellar profiles from MESA-Web, uploaded MIST/MESA-style
radial profile files, and simple CSV catalogs. It fits global and local
polytropic structure, evaluates five physical deviation drivers, and screens
stars for unresolved anomalies using the master residual

\[
\delta_{global} = (n_{observed} - n_{base}) - \sum \langle \Delta n_i \rangle .
\]

A star is classified as anomalous only when

```text
|delta_global| > 5.0
```

Large convection or surface spikes are not automatically anomalies if the
physical drivers explain them.

## Current capabilities

- Global polytropic fitting with physical \(n\), \(\rho_c\), \(\alpha\), and \(K\).
- Local polytropic-index calculation with fallback diagnostics.
- Equality-constrained piecewise polytropic fitting.
- Five deviation drivers:
  - radiation pressure
  - composition gradient
  - convection
  - nuclear concentration
  - degeneracy
- Batch anomaly screening with JSON/CSV output.
- Desktop anomaly-array table using Tkinter.
- Desktop radial-profile graph window for density, pressure, temperature, and local \(n\).
- Question-style CLI guides for common workflows.
- Reproducible bootstrap uncertainty summaries.
- PINN dataset preparation and training scaffolding, with optional
  multi-head additive attention (`num_heads` in `configs/pinn_training.json`).
- FITS (Kepler asteroseismic) and VOTable (Gaia benchmark) observational
  catalog readers (requires the optional `fits` extra: `pip install -e ".[fits]"`).
- External validation against a Standard Solar Model profile and the
  Kepler Asteroseismic LEGACY sample (`stellar validate-external`; see
  "External validation" below).
- PostgreSQL storage module (schema, indexing, gzip-compressed/chunked
  binary storage) for the three Chapter 3 data levels, alongside the
  existing local HDF5/CSV outputs (requires the optional `db` extra:
  `pip install -e ".[db]"`; see "Database storage" below).
- Chapter 3 evidence package under `paper_report_data/`.

## Prerequisites

- Python 3.10 or newer ([python.org/downloads](https://www.python.org/downloads/))
- git (to clone the repository)
- Windows, macOS, or Linux

Check your Python version first:

```powershell
python --version
```

## Install and run

Clone the repository:

```powershell
git clone https://github.com/Drynsx/stellar-structure-analysis.git
cd stellar-structure-analysis
```

Recommended local setup on Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Recommended local setup on macOS/Linux:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
```

After installation, every user can run the installed console command:

```powershell
stellar-analyzer --help
```

If the console command is not on PATH, use the universal Python module form:

```powershell
python -m stellar_analyzer --help
```

On Windows, this repository also includes a shortcut launcher:

```powershell
.\stellar --help
```

For a user-level install outside this repository, install directly from GitHub:

```powershell
python -m pip install "git+https://github.com/Drynsx/stellar-structure-analysis.git"
stellar-analyzer --help
```

For isolated command-line installation with `pipx`:

```powershell
python -m pip install --user pipx
python -m pipx ensurepath
pipx install "git+https://github.com/Drynsx/stellar-structure-analysis.git"
stellar-analyzer --help
```

For a guided workflow:

```powershell
.\stellar guide
```

For a command-specific question guide:

```powershell
.\stellar screen --guide
.\stellar analyze --guide
.\stellar batch --guide
```

For quick reference cards:

```powershell
.\stellar help
.\stellar help screen
.\stellar help all
```

## Analyze stellar profiles

List bundled MESA-Web snapshots:

```powershell
.\stellar profiles
```

Analyze a MESA-Web snapshot:

```powershell
.\stellar analyze mesa --profile 8
```

Save machine-readable JSON:

```powershell
.\stellar analyze mesa --profile 8 --output outputs\profile8.json
```

Analyze a manually uploaded radial profile file:

```powershell
.\stellar analyze profile data\uploads\mist\profile1.data
```

Analyze stellar parameters directly:

```powershell
.\stellar analyze star --name Sun --mass 1 --teff 5778 --age 4.6
```

## Screen for anomaly candidates

The main user-facing workflow is:

```text
upload star/profile data -> analyze all entries -> output anomaly array
```

Users can upload MIST/MESA-style profile files by placing them in a folder such
as:

```text
data\uploads\mist\
```

Then run:

```powershell
.\stellar screen folder data\uploads\mist
```

Without `--output`, this opens a Tkinter desktop anomaly-array table. The table
shows the star/profile ID, mass, age, effective temperature, global \(n\),
\(\delta_{global}\), classification, and diagnostic reason. Rows classified as
anomalies are highlighted.

To save the anomaly array instead:

```powershell
.\stellar screen folder data\uploads\mist --output outputs\mist_anomaly_array.json
.\stellar screen folder data\uploads\mist --format csv --output outputs\mist_anomaly_array.csv
```

Screen bundled MESA-Web snapshots:

```powershell
.\stellar screen mesa
.\stellar screen mesa --profile 2 --profile 8
```

Screen a CSV catalog with columns `name`, `mass`, `teff`, `metallicity`, and
`age`:

```powershell
.\stellar screen catalog stars.csv --output outputs\anomaly_array.json
```

## Visualize radial structure

Open the desktop graph window:

```powershell
.\stellar plot density --profile 8
.\stellar plot local-n --profile 8
```

Save a graph as PNG:

```powershell
.\stellar plot temperature --profile 8 --save outputs\temperature.png
```

Use a terminal-only graph:

```powershell
.\stellar plot density --profile 8 --terminal
```

On Windows, double-click:

```text
stellar-graphs.pyw
```

to open the graph workspace without a terminal.

## Batch analysis

For a simple catalog, provide CSV columns `mass`, `teff`, `metallicity`, and
`age`:

```powershell
.\stellar batch stars.csv --output outputs\catalog_results.csv
```

Use `screen catalog` when the desired output is an anomaly-candidate array.

## Uncertainty analysis

Run a reproducible 1,000-resample bootstrap analysis:

```powershell
.\stellar uncertainty --profile 8 --bootstrap 1000 --seed 42 --output outputs\profile8_uncertainty.json
```

The result records the success count, success rate, mean, standard deviation,
95% confidence interval, and seed.

## Prepare and train the PINN

The bundled dataset is generated from one solar-mass MESA-Web track with eight
snapshots. It is suitable for validating the pipeline, not for claiming a
generalizable production PINN.

Prepare the bundled dataset:

```powershell
.\stellar prepare-pinn
.\stellar dataset-info
```

For the thesis training target, use at least eight MESA-Web tracks and at least
150 total profiles. Job folders live under `data\raw\` (see
`data\raw\mesa_web_jobs_manifest.csv` for the initial mass of each bundled job).
Only the small 1.0 \(M_\odot\) job `MESA-Web_Job_03242664908` is versioned in git;
the other eleven job folders (about 6.5 GB) are kept outside the repository and
must be copied into `data\raw\` before re-running the multitrack commands. The
derived `data\processed\pinn_dataset.npz` and `paper_report_data\` are versioned,
so the reported numbers can be inspected without the raw jobs:

```powershell
.\stellar prepare-pinn `
  --job data\raw\MESA-Web_Job_07072672332 `
  --job data\raw\MESA-Web_Job_08042673000 `
  --job data\raw\MESA-Web_Job_07232672690 `
  --job data\raw\MESA-Web_Job_03242664908 `
  --job data\raw\MESA-Web_Job_08042672992 `
  --job data\raw\MESA-Web_Job_08042672994 `
  --job data\raw\MESA-Web_Job_08042672996 `
  --job data\raw\MESA-Web_Job_08042672998 `
  --min-samples 150
```

Train and validate:

```powershell
.\stellar train-pinn --config configs\pinn_training.json
.\stellar validate-pinn --profile 8
```

Prediction example:

```powershell
.\stellar predict --mass 1 --teff 5778 --age 4.6 --output outputs\sun_pinn.json
```

## MIST and MESA data note

This program requires internal radial structure profiles containing at least
radius, density, and pressure. Public MIST packaged grids are usually
evolutionary-track tables, not full internal radial profiles. If using MIST,
provide exported structure/profile files or a radial-profile HDF5 grid.

For a large HDF5 radial-profile grid:

```powershell
.\stellar prepare-pinn --grid data\raw\mist_grid\profiles.h5
.\stellar train-pinn --data data\processed\pinn_grid.h5 --config configs\pinn_training.json
```

See:

```text
data\raw\mist_grid\README.md
```

## External validation

Chapter 3 calls for checking agreement (via Δn, RMS, and PSI) between this
project's computed results and (a) a Standard Solar Model and (b) stars with
asteroseismic data. Real, cited reference data for both ships under
`data/reference/`:

- `model_s_profile.csv`: a sampled radial profile of Model S
  (Christensen-Dalsgaard et al. 1996), used for a full profile-level
  comparison (Δn from the project's own global fit, density-profile RMS,
  and PSI).
- `kepler_legacy_sample.csv`: published mass/radius/age for a handful of
  Kepler Asteroseismic LEGACY sample stars (Lund et al. 2017; Silva
  Aguirre et al. 2017), used for a fundamental-parameter consistency
  check, since asteroseismic catalogs give global parameters rather than
  internal radial profiles.

```powershell
.\stellar validate-external mesa --profile 8
.\stellar validate-external profile data\uploads\mist\profile1.data --kic 2837475
```

See `stellar_analyzer/core/external_validation.py` for the exact metric
definitions (PSI in particular has no single standard formula in the
literature; the docstring there states the operational definition used).
To validate against the full-resolution Model S grid instead of the
bundled sample, download `cptrho.l5bi.d.15c` from
<https://users-phys.au.dk/~jcd/solar_models/> and pass its path to
`external_validation.load_ssm_profile`.

## Database storage

The three data levels from Chapter 3 step 1 (global parameters, radial
profiles, derived quantities), plus gzip(6)-compressed, chunked binary
storage of large arrays, can be persisted to PostgreSQL alongside the
existing local HDF5/CSV outputs:

```powershell
$env:STELLAR_ANALYZER_DATABASE_URL = "postgresql://user:password@localhost:5432/stellar_analyzer"
```

```python
from stellar_analyzer.db import connection, repository, schema

conn = connection.connect()
schema.create_schema(conn)
star_id = repository.insert_star(conn, {"name": "Sun", "source": "mesa", "mass_msun": 1.0, "teff_k": 5778.0, "metallicity_feh": 0.0, "age_gyr": 4.6})
repository.insert_radial_profile(conn, star_id, {"r_over_r": r, "rho_g_cm3": rho, "pressure_dyn_cm2": pressure})
repository.insert_binary_array(conn, star_id, "density_profile", rho)
```

The compression/chunking helpers in `stellar_analyzer/db/binary_store.py`
are pure NumPy and unit-tested without a database. The schema/repository
tests in `tests/test_db_storage.py` skip cleanly when no PostgreSQL
instance is reachable at `STELLAR_ANALYZER_DATABASE_URL`.

## Report evidence

Regenerate the Chapter 3 evidence package:

```powershell
.venv\Scripts\python.exe scripts\build_paper_report_data.py
```

Include additional MESA-Web tracks:

```powershell
.venv\Scripts\python.exe scripts\build_paper_report_data.py `
  --extra-job data\raw\MESA-Web_Job_08042672992 `
  --extra-job data\raw\MESA-Web_Job_08042672998
```

Important files:

- `paper_report_data/METHOD_TRACEABILITY.csv`
- `paper_report_data/MANIFEST.csv`
- `paper_report_data/03_part3_global_comparison/section_4_3_anomaly_screening.md`
- `paper_report_data/03_part3_global_comparison/anomaly_screening.csv`

## Test

```powershell
.venv\Scripts\python.exe -m pytest -q
```

On some Windows systems, pytest temporary-directory cleanup can fail because of
locked folders. In that case, run with a fresh workspace-owned base temp:

```powershell
.venv\Scripts\python.exe -m pytest -q --basetemp .pytest-tmp-run
```

## Current evidence status

- Bundled MESA evidence: 12 MESA-Web job folders under `data\raw\`, of which two
  are duplicate runs (identical inlists, skipped automatically), leaving 10
  independent tracks with initial masses 0.8-5.0 \(M_\odot\). See
  `data\raw\mesa_web_jobs_manifest.csv` for initial and final mass, snapshot
  count and duplicates.
- Current anomaly screening output (75 snapshots, up to 8 per track): 62 normal
  and 13 anomalous under \(|\delta_{global}| > 5.0\). All 13 anomalies are in the
  post-core-helium-burning (AGB) stage of 1.5-5 \(M_\odot\) tracks.
- PINN trained on 1608 snapshots from the 10 tracks (test loss 0.00904 on a
  random per-snapshot split; see `models\README.md` for caveats).
- A scientifically generalizable PINN benefits from at least eight
  stars/tracks and at least 150 total profiles; the bundled jobs meet this
  target.

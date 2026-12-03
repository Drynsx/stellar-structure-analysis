# Stellar Structure Analyzer

**A command-line tool that looks inside stars and tells you whether their
structure makes sense.**

Give it a model of a star (the bundled example is a Sun-like star), and it:

1. measures how "squeezable" the star's gas is, using one number called the
   **polytropic index, n**;
2. works out how much of that is explained by five known pieces of physics
   (radiation, composition, convection, nuclear burning, and degeneracy);
3. flags the star as an **anomaly candidate** only if something is left over
   that known physics does not explain.

You do not need to be an astrophysicist to try it. Example data is included,
and the tool explains its own results in plain English.

```text
           .----------.
       .--'  ~  ~  ~   '--.           A star cut in half, inside out:
     .'  ~  .--------.  ~  '.         1 core: nuclear burning (H to He)
    /  ~  .'    2     '.  ~  \        2 radiative zone: heat leaks out
   |  ~  |   .------.   |  ~  |         as light; the gas stays put
   | ~ 3 |   |  1   |   |  ~  |<- 4   3 convective zone: hot gas rises,
   |  ~  |   '------'   |  ~  |         cool gas sinks, like boiling
    \  ~  '.          .'  ~  /        4 surface: light escapes to space
     '.  ~  '--------'  ~  .'
       '--.  ~  ~  ~   .--'
           '----------'
```

*(Output of `.\stellar help star`.)*

---

**Contents**

- [Quick start (about 10 minutes)](#quick-start-about-10-minutes)
- [Your first analysis, step by step](#your-first-analysis-step-by-step)
- [The ideas in plain English](#the-ideas-in-plain-english)
- [Using your own data](#using-your-own-data)
- [Cheat sheet: "I want to..."](#cheat-sheet-i-want-to)
- [Troubleshooting](#troubleshooting)
- [Display options (beginner mode / ASCII art)](#display-options-beginner-mode--ascii-art)
- [For researchers: full reference](#for-researchers-full-reference)

---

## Quick start (about 10 minutes)

### What you need

- **Python 3.10 or newer.** Download it from
  [python.org/downloads](https://www.python.org/downloads/). On Windows, tick
  **"Add python.exe to PATH"** in the installer.
- **git**, to download this project ([git-scm.com](https://git-scm.com/downloads)).
  No git? On GitHub, click **Code > Download ZIP** and unzip it instead.
- Windows, macOS, or Linux. Commands below are for **Windows PowerShell**;
  macOS/Linux versions follow.

Check Python is installed (it should print 3.10 or higher):

```powershell
py --version
```

### Windows (PowerShell)

```powershell
# 1. Download the project and go into its folder
git clone https://github.com/Drynsx/stellar-structure-analysis.git
cd stellar-structure-analysis

# 2. Make a private Python environment for this project
py -m venv .venv

# 3. Install the tool and its libraries (large download: includes PyTorch)
.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 4. Say hello
.\stellar
```

Step 3 can take several minutes the first time. Run every `.\stellar` command
from inside the `stellar-structure-analysis` folder.

### macOS / Linux

```bash
git clone https://github.com/Drynsx/stellar-structure-analysis.git
cd stellar-structure-analysis
python3 -m venv .venv
source .venv/bin/activate          # do this again in every new terminal
python -m pip install -e ".[dev]"
stellar-analyzer
```

> **macOS/Linux users:** this guide writes commands as `.\stellar ...` (the
> Windows shortcut). Type `stellar-analyzer ...` instead, for example
> `stellar-analyzer analyze mesa --profile 8`.

### What you should see

```text
   +       \    |    /       +
            \   |   /             STELLAR STRUCTURE ANALYZER
   . - - ----+--*--+---- - - .    version 0.3.0
            /   |   \             how stars hold themselves up
   +       /    |    \       +

First steps
  1. See example stars:    .\stellar profiles
  2. Analyze one star:     .\stellar analyze mesa --profile 8
  3. Find unusual stars:   .\stellar screen mesa

Stuck? .\stellar guide asks one question at a time; .\stellar --help
```

If you see this, the installation worked. If not, see
[Troubleshooting](#troubleshooting).

**Prefer to be asked questions instead of typing commands?** Run
`.\stellar guide` and answer each question (press Enter to accept the
suggested value).

---

## Your first analysis, step by step

The project ships with one example: a computer model of a star with the same
mass as the Sun, saved at **8 moments of its life** (called *profiles* or
*snapshots*). Profile 1 is the newborn star; profile 8 is the star at 4.6
billion years old, about the Sun's age today.

### Step 1: list the example snapshots

```powershell
.\stellar profiles
```

This shows profiles 1 to 8 of the bundled star.

### Step 2: analyze one snapshot

```powershell
.\stellar analyze mesa --profile 8
```

After the detailed tables, you get a summary card:

```text
+----------------------------------------------------------------------+
| MESA profile8.data | 0.9999 solar masses | 4.6 Gyr | 5748 K          |
| Global n = 3.085   close to the Sun-like value (n = 3)               |
| Largest driver: Nuclear (delta n = 0.2185)                           |
| delta_global = 1.279   verdict: NORMAL                               |
| 0 [======..................|........................] 10             |
|          ^ you are here    ^ anomaly line (5.0)                      |
| Normal: the physical drivers explain this star's structure.          |
| Note: big convection or surface spikes alone are NOT anomalies.      |
+----------------------------------------------------------------------+
What next? .\stellar plot local-n --profile 8   (see where n changes inside the star)
```

How to read it, line by line:

| Line | Meaning |
|---|---|
| `0.9999 solar masses`, `4.6 Gyr`, `5748 K` | The star's mass (Sun = 1), age in billions of years, and surface temperature in kelvin. |
| `Global n = 3.085` | One number for how squeezable the whole star's gas is. About 3 is typical for a Sun-like star. |
| `Largest driver` | Which of the five physical effects shifts n the most here. |
| `delta_global = 1.279` | What is left over after the five effects are subtracted. Small = explained. |
| The gauge | Where that leftover sits on a 0 to 10 scale. Past the anomaly line at **5.0**, the star is an *anomaly candidate*. |

### Step 3: see what happens inside the star

```powershell
.\stellar plot local-n --profile 8 --terminal
```

```text
Local polytropic index vs radius - MESA profile8.data
How squeezable the gas is, layer by layer (higher n = softer).
y: local polytropic index n (no units)
        8 +    ***
          |      *
          |      *
          |      **
          |       *
          |        *          *****************
          |         **********                *****
          |- - - - - - - - - - - - - - - - - - - -***- - - - - - - - -**
          |                                         ***               *
          |                                           *****************
          |
          |
          |
       -1 +*****
          +-------------------------------------------------------------
           0.0009                   x: radius (r/R)                    1
* local n    - - - global n = 3.085   (outside -1..8: drawn at edge)
```

The left edge is the star's center, the right edge is its surface. Stars are
the `local n` of each layer; the dashed line is the single `global n`. Leave
out `--terminal` to open a proper graph window instead. Other quantities:
`density`, `pressure`, `temperature`.

### Step 4: check all snapshots for anomalies

```powershell
.\stellar screen mesa
```

```text
   Star/profile Mass   Age Gyr   Teff K Global n delta_global Verdict
   profile_1    1      1e-14     4520   1.923    -0.5937      normal
   profile_2    1      4.55e-10  3829   1.922    -0.9088      normal
   ...
   profile_8    0.9999 4.6       5748   3.085    1.279        normal

Checked 8 stars:  8 normal   0 anomaly candidates
No surprises: every star's structure is explained by known physics.
That is a valid result.
```

A desktop table window also opens with the same results. Anomaly candidates
would be marked with `!!` at the start of their row.

**Finding no anomalies is a real, useful result.** It means known physics
explains the star.

---

## The ideas in plain English

**Polytropic index (n).** Squeeze a gas and its pressure rises. The index n
describes *how fast* pressure rises as the gas gets denser. Small n means
stiff gas that resists squeezing; large n means soft gas that squeezes
easily. Textbook values: about 1.5 for a star that is convective all the way
through, about 3 for a Sun-like star.

**Global n vs local n.** *Global n* is one best-fit number for the whole star.
*Local n* is worked out layer by layer, so you can see where the gas becomes
stiffer or softer.

**The five drivers.** Real stars are not perfect textbook gas balls. Five
physical effects push n away from its simple value:

| Driver | Plain meaning |
|---|---|
| Radiation pressure | Light itself pushing outward on the gas (matters in hot, heavy stars). |
| Composition gradient | The core fills with helium "ash", so the gas changes with depth. |
| Convection | Gas boiling: hot blobs rise, cool blobs sink. |
| Nuclear concentration | Energy is produced in a small, very hot core. |
| Degeneracy | Electrons packed so tightly they resist further squeezing (old, dense cores). |

**delta_global and the anomaly line.** The program takes the n it measured,
subtracts what the simple model and the five drivers explain, and calls the
leftover `delta_global`:

$$\delta_{global} = (n_{observed} - n_{base}) - \sum \langle \Delta n_i \rangle$$

If `|delta_global|` (its size, ignoring the sign) is **greater than 5.0**, the
star is an *anomaly candidate*: something the five drivers do not explain.
A large convection value or a spike near the surface is **not** an anomaly on
its own, as long as the drivers account for it.

### Glossary

| Word | Meaning |
|---|---|
| MESA, MESA-Web | Widely used stellar-evolution software (and its free web service) that produces star models. |
| Profile / snapshot | The inside of a star at one moment: radius, density, pressure, and temperature for each layer. |
| MIST | A public library of star models, mostly *evolutionary tracks* (see [Using your own data](#using-your-own-data)). |
| Evolutionary track | How a star's *surface* properties change over its life. Not a profile. |
| Solar masses | Mass in units of the Sun's mass (Sun = 1). |
| Teff | Effective (surface) temperature in kelvin (Sun ~ 5778 K). |
| Gyr | Billions of years (the Sun is ~4.6 Gyr old). |
| Metallicity, [Fe/H] | How rich the star is in elements heavier than helium, compared with the Sun (Sun = 0). |
| r/R | Distance from the center as a fraction of the star's radius (0 = center, 1 = surface). |
| PINN | Physics-informed neural network: a machine-learning model trained to respect the physics (advanced, optional). |

---

## Using your own data

### What files work

The tool needs a **radial profile**: a table with one row per layer inside
the star, and at least **radius, density, and pressure** columns. MESA
`profileN.data` files work, as do CSV/text tables with those columns.

**MIST evolutionary-track tables (`.track.eep`) do not work.** They describe
a star's surface over time, not its inside layers. The tool will tell you:

```text
[ ! ] No radius, density or pressure columns in track.eep
      MIST track tables are not radial profiles (no layer data).
      Which files work: data\raw\mist_grid\README.md
```

### Analyze or screen your files

Put your files in a folder (any name; `data\uploads\` is used below), then:

```powershell
.\stellar analyze profile data\uploads\my_star.data         # one file
.\stellar screen folder data\uploads                         # every file in the folder
.\stellar screen folder data\uploads --format csv --output outputs\results.csv
```

### Analyze from basic numbers only

No profile file? Give mass, temperature, metallicity, and age, and the tool
builds an approximate model:

```powershell
.\stellar analyze star --name Sun --mass 1 --teff 5778 --metallicity 0 --age 4.6
```

### A list of stars (CSV catalog)

Make a CSV file whose first line is exactly:

```text
name,mass,teff,metallicity,age
Sun,1,5778,0,4.6
Hotter star,1.5,6500,0,1.0
```

Then:

```powershell
.\stellar screen catalog stars.csv --output outputs\anomaly_array.json
```

---

## Cheat sheet: "I want to..."

| I want to... | Command |
|---|---|
| See the welcome screen and first steps | `.\stellar` |
| Be guided with questions | `.\stellar guide` |
| Learn what the program measures | `.\stellar help star` |
| See help for one command | `.\stellar help screen` (or `.\stellar screen --guide`) |
| List the example snapshots | `.\stellar profiles` |
| Analyze one example snapshot | `.\stellar analyze mesa --profile 8` |
| Analyze my own profile file | `.\stellar analyze profile path\to\file.data` |
| Analyze a star from basic numbers | `.\stellar analyze star --mass 1 --teff 5778 --age 4.6` |
| Check many stars for anomalies | `.\stellar screen mesa` / `screen folder FOLDER` / `screen catalog FILE.csv` |
| See a graph in a window | `.\stellar plot density --profile 8` |
| See a graph in the terminal | `.\stellar plot temperature --profile 8 --terminal` |
| Save a graph as an image | `.\stellar plot local-n --profile 8 --save outputs\local_n.png --save-only` |
| Save results for Excel / Python | add `--output outputs\file.json` (or `--format csv --output outputs\file.csv` for `screen`) |
| Estimate how certain global n is | `.\stellar uncertainty --profile 8 --bootstrap 1000 --seed 42` |
| See every command | `.\stellar --help` |

Windows users can also double-click **`stellar-graphs.pyw`** to open the graph
window without a terminal.

---

## Troubleshooting

**`.\stellar` says "Stellar Analyzer is not installed in .venv".**
Step 3 of the Quick start did not finish, or you are in a different folder.
`cd` into the `stellar-structure-analysis` folder and run step 3 again.

**`stellar : The term 'stellar' is not recognized`.**
In PowerShell, type `.\stellar` (with `.\` in front), from inside the project
folder.

**`py` or `python` is not recognized.**
Python is not installed or not on PATH. Reinstall it from python.org and tick
"Add python.exe to PATH", then open a new PowerShell window.

**`No module named stellar_analyzer` (macOS/Linux).**
Run `source .venv/bin/activate` in this terminal first.

**The desktop window does not open** (remote machine, WSL, or SSH; on Linux you
may need `sudo apt install python3-tk`).
`screen` still prints its results table in the terminal. For graphs, add
`--terminal` or `--save outputs\graph.png --save-only`.

**The pictures look garbled, or you just want plain text.**
Add `--no-art` to any command, or turn the art off for the session:
`$env:STELLAR_NO_ART = "1"` (PowerShell) or `export STELLAR_NO_ART=1`
(macOS/Linux).

**A command seems stuck.**
Long jobs (`screen`, `batch`, `uncertainty`, `prepare-pinn`) show a progress
bar. To try something quicker, use fewer resamples, for example
`--bootstrap 100`.

**An error notice is not enough to fix the problem.**
Add `--debug` to the command to see the full Python error, and include it if
you open an issue.

---

## Display options (beginner mode / ASCII art)

In an interactive terminal the tool draws small ASCII pictures that explain
results: the welcome banner, the `help star` diagram, the analysis card and
gauge, the `screen` table and tally, progress bars, and three-line `[ ! ]`
error notices.

- The art is plain ASCII and at most 72 columns wide, so it works in Windows
  PowerShell with the default (cp1252) encoding.
- `--no-art` or `STELLAR_NO_ART=1`: turn the art off. Key information is still
  printed as plain text.
- `--fancy`: allow Unicode box-drawing where a picture offers it, and only if
  your terminal can display it.
- `--debug`: show the full Python error behind a friendly error notice.
- Art never mixes with data meant for other programs. Nothing is drawn with
  `--json`, `--output`, `--format json/csv`, or `screen --terminal`, or when the
  output is piped or redirected to a file. Progress bars go to stderr, so saved
  output stays clean. `NO_COLOR` turns off colour but keeps the ASCII art.

---

## For researchers: full reference

Everything below is for users who want the full method, the PINN workflow, or
to reproduce the thesis evidence.

### Capabilities

- Global polytropic fitting with physical $n$, $\rho_c$, $\alpha$, and $K$.
- Local polytropic-index calculation with fallback diagnostics.
- Equality-constrained piecewise polytropic fitting.
- Five deviation drivers: radiation pressure, composition gradient,
  convection, nuclear concentration, degeneracy.
- Batch anomaly screening with JSON/CSV output.
- Desktop anomaly-array table and radial-profile graph window (Tkinter).
- Question-style CLI guides and beginner ASCII explanations.
- Reproducible bootstrap uncertainty summaries.
- PINN dataset preparation and training scaffolding, with optional
  multi-head additive attention (`num_heads` in `configs/pinn_training.json`).
- FITS (Kepler asteroseismic) and VOTable (Gaia benchmark) observational
  catalog readers (requires the optional `fits` extra: `pip install -e ".[fits]"`).
- External validation against a Standard Solar Model profile and the
  Kepler Asteroseismic LEGACY sample (`stellar validate-external`).
- PostgreSQL storage module (schema, indexing, gzip-compressed/chunked
  binary storage) for the three Chapter 3 data levels, alongside the
  existing local HDF5/CSV outputs (requires the optional `db` extra:
  `pip install -e ".[db]"`).
- Chapter 3 evidence package under `paper_report_data/`.

### Other ways to install and run

The installed console command, the module form, and the Windows launcher are
equivalent:

```powershell
stellar-analyzer --help
python -m stellar_analyzer --help
.\stellar --help
```

Install directly from GitHub, outside a clone:

```powershell
python -m pip install "git+https://github.com/Drynsx/stellar-structure-analysis.git"
stellar-analyzer --help
```

Isolated command-line installation with `pipx`:

```powershell
python -m pip install --user pipx
python -m pipx ensurepath
pipx install "git+https://github.com/Drynsx/stellar-structure-analysis.git"
stellar-analyzer --help
```

### Machine-readable analysis output

```powershell
.\stellar analyze mesa --profile 8 --json
.\stellar analyze mesa --profile 8 --output outputs\profile8.json
.\stellar analyze mesa --profile 8 --full --output outputs\profile8_full.json   # includes radial arrays
.\stellar screen mesa --profile 2 --profile 8 --terminal --format csv
```

`screen` records contain the star/profile ID, mass, age, effective
temperature, global $n$, the five $\Delta n$ values, $\delta_{global}$, the
threshold, the classification, and a diagnostic reason.

### Batch analysis

For a simple catalog with CSV columns `mass`, `teff`, `metallicity`, and `age`:

```powershell
.\stellar batch stars.csv --output outputs\catalog_results.csv
```

`batch` uses a fast vectorized approximation suited to large catalogs, not the
full physics pipeline. Use `screen catalog` when the desired output is an
anomaly-candidate array.

### Uncertainty analysis

Run a reproducible 1,000-resample bootstrap analysis:

```powershell
.\stellar uncertainty --profile 8 --bootstrap 1000 --seed 42 --output outputs\profile8_uncertainty.json
```

The result records the success count, success rate, mean, standard deviation,
95% confidence interval, and seed.

### Prepare and train the PINN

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
Only the small 1.0 $M_\odot$ job `MESA-Web_Job_03242664908` is versioned in git;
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

### MIST and HDF5 radial-profile grids

Public MIST packaged grids are usually evolutionary-track tables, not internal
radial profiles. If using MIST, provide exported structure/profile files or a
radial-profile HDF5 grid (format described in `data\raw\mist_grid\README.md`):

```powershell
.\stellar prepare-pinn --grid data\raw\mist_grid\profiles.h5
.\stellar train-pinn --data data\processed\pinn_grid.h5 --config configs\pinn_training.json
```

### External validation

Chapter 3 calls for checking agreement (via $\Delta n$, RMS, and PSI) between
this project's computed results and (a) a Standard Solar Model and (b) stars
with asteroseismic data. Real, cited reference data for both ships under
`data/reference/`:

- `model_s_profile.csv`: a sampled radial profile of Model S
  (Christensen-Dalsgaard et al. 1996), used for a full profile-level
  comparison ($\Delta n$ from the project's own global fit, density-profile RMS,
  and PSI).
- `kepler_legacy_sample.csv`: published mass/radius/age for a handful of
  Kepler Asteroseismic LEGACY sample stars (Lund et al. 2017; Silva
  Aguirre et al. 2017), used for a fundamental-parameter consistency
  check, since asteroseismic catalogs give global parameters rather than
  internal radial profiles.

```powershell
.\stellar validate-external mesa --profile 8
.\stellar validate-external profile path\to\profile.data --kic 2837475
```

See `stellar_analyzer/core/external_validation.py` for the exact metric
definitions (PSI in particular has no single standard formula in the
literature; the docstring there states the operational definition used).
To validate against the full-resolution Model S grid instead of the
bundled sample, download `cptrho.l5bi.d.15c` from
<https://users-phys.au.dk/~jcd/solar_models/> and pass its path to
`external_validation.load_ssm_profile`.

### Database storage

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

### Report evidence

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

### Run the tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

On some Windows systems, pytest temporary-directory cleanup can fail because of
locked folders. In that case, run with a fresh workspace-owned base temp:

```powershell
.venv\Scripts\python.exe -m pytest -q --basetemp .pytest-tmp-run
```

### Current evidence status

- Bundled MESA evidence: 12 MESA-Web job folders under `data\raw\`, of which two
  are duplicate runs (identical inlists, skipped automatically), leaving 10
  independent tracks with initial masses 0.8-5.0 $M_\odot$. See
  `data\raw\mesa_web_jobs_manifest.csv` for initial and final mass, snapshot
  count and duplicates.
- Current anomaly screening output (75 snapshots, up to 8 per track): 62 normal
  and 13 anomalous under $|\delta_{global}| > 5.0$. All 13 anomalies are in the
  post-core-helium-burning (AGB) stage of 1.5-5 $M_\odot$ tracks.
- PINN trained on 1608 snapshots from the 10 tracks (test loss 0.00904 on a
  random per-snapshot split; see `models\README.md` for caveats).
- A scientifically generalizable PINN benefits from at least eight
  stars/tracks and at least 150 total profiles; the bundled jobs meet this
  target.

# Plan: Chapter 3 Methodology Gap Remediation

Source: `chapter3_summary.pdf` methodology vs. `stellar_analyzer` implementation audit.
Target repo: `C:\Users\Lenovo\PycharmProjects\PythonProject`

## Phase 0: Documentation Discovery (DONE — see fact-gathering report)

Allowed APIs / exact copy sources, confirmed by direct file reads:

- `deviation_drivers.py`: driver signatures (`calculate_delta_n_rad/mu/conv/nuc/deg`), `_weighted_mean`, `calculate_global_residual`, `ANOMALY_THRESHOLD` (deviation_drivers.py:12).
- `uncertainty.py:63-116` `propagate_delta_n_rad_error` — finite-difference block (lines 74-91, 101) is the reusable template; analytical-partial block (93-100) is driver-specific, optional to replicate.
- `pipeline.py:116-182` `_analyze_profile` — exact insertion points for cross-check and new deltas.
- `data_loader.py:250-270` `load_stellar_model` dispatcher, `CANONICAL_COLUMNS` (13-24), `StellarModel` (85-101) — pattern new readers must follow.
- `pinn_model.py:189-198` `TrainingConfig`, `:229-286` `train_pinn`, `:86-96` `RadialAttention`.
- `training_data.py:156-159` the two `compression="gzip"` `create_dataset` calls.
- `scripts/build_paper_report_data.py:372-383` contribution-percent block — pure function, no other deps.
- Confirmed absent (grep, zero matches): SSM/asteroseismology/external-comparison code anywhere in `stellar_analyzer/`, `scripts/`, `data/`.
- Test homes: `tests/test_smoke.py` (physics/pipeline), `tests/test_cli_and_pinn.py` (uncertainty/PINN/training_data), `tests/test_paper_report_data.py` (report-data functions).

Anti-patterns to avoid: don't invent a `num_heads` param pattern without checking torch's actual multi-head conventions; don't assume `h5py.create_dataset(compression_opts=...)` works without `compression="gzip"` set (it already is); don't fabricate SSM reference numbers — this phase only builds the comparison mechanism, real reference data must come from the user or a cited external source.

---

## Phase 1: Reusable error propagation for all 5 drivers + local n(r)

**What**: Generalize `uncertainty.py:63-116`'s finite-difference block into a driver-agnostic helper, then wire it to `delta_n_mu/conv/nuc/deg` and to local n(r).

**Steps**:
1. In `uncertainty.py`, extract a new function `propagate_error_finite_difference(fn: Callable, nominal_kwargs: dict[str, float], sigma_kwargs: dict[str, float], step_floors: dict[str, float] | None = None) -> dict[str, float]` — copy the loop structure from lines 74-91 and quadrature sum from line 101. Keep `propagate_delta_n_rad_error` as a thin wrapper calling this + its existing analytical partials (lines 93-100), so the existing test `test_radiation_analytical_derivatives_match_finite_difference` (test_cli_and_pinn.py:44) still passes unchanged.
2. Add `propagate_delta_n_mu_error`, `propagate_delta_n_conv_error`, `propagate_delta_n_deg_error` as thin wrappers around the new generic function, passing the corresponding `calculate_delta_n_*` from `deviation_drivers.py`. Skip analytical partials — finite-difference only.
3. `delta_n_nuc` returns a scalar from an integral (deviation_drivers.py:66) — its "inputs" are full arrays (epsilon, rho, r), not scalars, so finite-difference must perturb one array at a time by a relative epsilon (reuse the same step-floor pattern but apply `arr * (1 + step)` elementwise). Add `propagate_delta_n_nuc_error(epsilon_array, rho_array, r_array, sigma_epsilon, sigma_rho, sigma_r)`.
4. For local n(r): add `propagate_local_n_error(pressure: np.ndarray, rho: np.ndarray, sigma_pressure: np.ndarray, sigma_rho: np.ndarray) -> np.ndarray` in `uncertainty.py`, applying finite differences to `local_fit.calculate_local_n_with_diagnostics` pointwise (perturb pressure/rho arrays by relative step, refit, central-difference divide). Returns a per-point sigma array matching `n_local` shape.

**Verification**:
- New tests in `tests/test_cli_and_pinn.py` alongside line 44: one per new function, asserting output has expected keys (`sigma`, `base`) and `sigma >= 0`.
- Run: `.venv\Scripts\python.exe -m pytest -q tests/test_cli_and_pinn.py`

**Guard**: don't hand-derive new analytical partials for mu/conv/nuc/deg — finite-difference only, scoped to avoid re-deriving four new closed-form formulas that the thesis doesn't require verbatim.

---

## Phase 2: Global vs. Local Average cross-check (1.5a)

**What**: Add mass/radius-weighted average of `n_local` and compare to `n_global`, matching the pattern already used ad hoc in `scripts/build_paper_report_data.py:399` (`np.trapezoid(n_local[finite_local], profile["radius_fraction"][finite_local])`), but move it into `core/` so it's reusable, not report-script-only.

**Steps**:
1. Add `compute_local_global_consistency(n_local: np.ndarray, radius_fraction: np.ndarray, n_global: float) -> dict` to `deviation_drivers.py` (or a new `core/consistency.py` if the file is getting crowded — prefer `deviation_drivers.py` since `calculate_global_residual` already lives there and this is conceptually similar). Compute `n_local_avg = trapezoid(n_local[finite], radius_fraction[finite]) / (radius_fraction[finite][-1] - radius_fraction[finite][0])` (normalize by integration span, not raw integral), `delta_local_global = n_global - n_local_avg`.
2. Wire into `pipeline.py` `_analyze_profile`, right after line 131 (`local_n, local_n_diagnostics = ...`) — call the new function, store result under new key `"local_global_consistency"` in the return dict (near line 176-179).

**Verification**:
- New test in `tests/test_smoke.py` near line 74's integration test: assert `result["local_global_consistency"]["delta_local_global"]` is finite and near 0 for a well-behaved synthetic polytrope (global and local fits should broadly agree away from anomalies).
- `.venv\Scripts\python.exe -m pytest -q tests/test_smoke.py`

---

## Phase 3: Relative contribution % as reusable core function (Section 3)

**What**: Extract `scripts/build_paper_report_data.py:372-383`'s inline block into `core/deviation_drivers.py`.

**Steps**:
1. Add `compute_relative_contributions(factors: dict[str, float]) -> dict[str, float]` to `deviation_drivers.py` — copy the exact denominator/percent logic from build_paper_report_data.py:374-383 verbatim (don't alter the `if denominator else 0.0` guard).
2. In `pipeline.py`, call it after `deltas` dict is built (after line 167) and store under `result["contribution_percent"]`.
3. In `scripts/build_paper_report_data.py`, replace the inline block (372-383) with a call to `compute_relative_contributions(factors)` (import from `stellar_analyzer.core.deviation_drivers`), keep `star_id`/`driver` bookkeeping loop-local as before.

**Verification**:
- Existing test `test_paper_report_data.py` (line 37-39 area, per prior audit note "verified summing to 100") must still pass unchanged — confirms the extraction preserved exact behavior.
- `.venv\Scripts\python.exe -m pytest -q tests/test_paper_report_data.py`

---

## Phase 4: PINN training regimen — match thesis hyperparameters

**What**: Fix `pinn_model.py` `TrainingConfig`/`train_pinn` to match spec: batch size 32, LR halving every 50 epochs, patience 20, mixed precision, gradient clipping norm=1.0, weight decay 1e-4.

**Steps** (all in `stellar_analyzer/ml/pinn_model.py`):
1. `TrainingConfig` (lines 189-198): change `batch_size: int = 4` → `32`, `patience: int = 30` → `20`. Add `weight_decay: float = 1e-4` field.
2. Line 246: `optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)`.
3. Line 247: replace `ReduceLROnPlateau(optimizer, patience=5, factor=0.5)` with `torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)` (fixed halving every 50 epochs, matching spec literally). Update the `scheduler.step(...)` call site (need to check exact call — `ReduceLROnPlateau.step(val_loss)` vs `StepLR.step()` takes no arg, adjust accordingly).
4. Add gradient clipping: after `loss.backward()` and before `optimizer.step()` in the batch loop, insert `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.
5. Add mixed precision: wrap forward/loss computation in `torch.autocast(device_type=..., enabled=config.device != "cpu")` and use `torch.cuda.amp.GradScaler()` for `scaler.scale(loss).backward()` / `scaler.step(optimizer)` / `scaler.update()`, guarded so CPU-only runs (`device="auto"` resolving to cpu) skip the scaler cleanly — check how `config.device` resolves to `torch.device` earlier in `train_pinn` (need to re-read lines 229-250 in detail before editing, not fully captured in Phase 0 report).

**Verification**:
- Existing test `test_pinn_forward_and_physics_loss_are_differentiable()` (test_cli_and_pinn.py:218) must still pass.
- Run a short training smoke test (`epochs` overridden low in test config) to confirm no crash from autocast/GradScaler/clip_grad_norm_ additions on CPU.
- `.venv\Scripts\python.exe -m pytest -q tests/test_cli_and_pinn.py`

**Guard**: don't enable GradScaler unconditionally — it errors/no-ops differently on CPU vs CUDA; gate on device, verify with an actual CPU test run since dev machine likely has no CUDA.

---

## Phase 5: Multi-head attention in PINN

**What**: Replace single-head `RadialAttention` (pinn_model.py:86-96) with a multi-head variant.

**Steps**:
1. Add `num_heads: int` param to `RadialAttention.__init__`, default matching whatever `StellarPINN` passes (check `StellarPINN.__init__` line 112 call site for what config value is available, likely need to thread `num_heads` through `StellarPINN.__init__` and `TrainingConfig`/model-config too — re-check `StellarPINN.__init__` signature before implementing, not fully captured in Phase 0 report).
2. Split `width` into `num_heads` chunks (`head_dim = width // num_heads`), replace single `self.score`/`self.value` with `nn.ModuleList` of per-head projections or a single `nn.Linear(width, width)` reshaped to `[batch, seq, num_heads, head_dim]` (standard multi-head pattern) — use `torch.nn.MultiheadAttention` directly instead of hand-rolling, if the additive-attention (Tanh-based score) style isn't a hard thesis requirement; confirm with user which the thesis actually specifies (dot-product multi-head vs. additive multi-head) before implementing, since the doc audit only said "Multi-head Attention" generically.
3. Keep the residual connection (`x + context`) from the original (line 96).

**Verification**:
- `test_pinn_forward_and_physics_loss_are_differentiable()` must pass with new shapes.
- Add assertion that attention output shape matches input shape regardless of `num_heads`.

**Guard**: ambiguous spec (additive vs. dot-product multi-head) — flag to user, don't guess silently.

---

## Phase 6: HDF5 gzip level 6

**What**: `training_data.py:156-159` — add explicit `compression_opts=6` to both `create_dataset` calls.

**Steps**:
1. Edit `training_data.py:156-157` and `:158-159`: add `compression_opts=6` kwarg to both `create_dataset` calls for `features` and `profiles` datasets.

**Verification**:
- `test_hdf5_profile_grid_is_prepared_and_read_lazily()` (test_cli_and_pinn.py:256) must still pass unchanged (compression level doesn't change dataset shape/dtype/read behavior).
- `.venv\Scripts\python.exe -m pytest -q tests/test_cli_and_pinn.py::test_hdf5_profile_grid_is_prepared_and_read_lazily`

---

## Phase 7: FITS / VOTable readers (Kepler asteroseismic, Gaia)

**What**: New `data_loader.py` readers following the `load_stellar_model` dispatcher pattern (line 250-270).

**Steps**:
1. Add `astropy` to dependencies (`pyproject.toml` — check current `[project.dependencies]` / `[project.optional-dependencies]` block before editing, not read in Phase 0).
2. Add `_read_fits(path: Path) -> StellarModel` using `astropy.io.fits`, canonicalizing columns via existing `CANONICAL_COLUMNS`/`_canonicalize_frame` helpers (data_loader.py:13-24).
3. Add `_read_votable(path: Path) -> StellarModel` using `astropy.io.votable`, same canonicalization.
4. Extend `load_stellar_model`'s suffix dispatch (lines 262-270) with `.fits/.fit` → `_read_fits`, `.vot/.xml` → `_read_votable`.

**Verification**:
- New test in `tests/test_smoke.py` or a new `tests/test_data_loader.py`: round-trip a small synthetic FITS/VOTable file through `load_stellar_model`, assert `StellarModel.arrays` has canonical keys.
- Needs a real or synthetic Kepler/Gaia sample file — ask user if they have one, or construct a minimal synthetic FITS table in the test itself via `astropy.io.fits`.

**Guard**: don't fabricate real Kepler/Gaia file format assumptions — confirm actual column naming conventions against a real sample file before finalizing `CANONICAL_COLUMNS` aliases for these formats.

---

## Phase 8: External comparison (SSM / asteroseismology, RMS, PSI)

**What**: New comparison mechanism — confirmed zero existing code or reference data (Phase 0, item 8).

**Steps**:
1. **Blocked on user input**: no SSM or asteroseismic reference dataset exists anywhere in the repo (`data/`, `paper_report_data/`). Need the user to supply: (a) an SSM reference `n_global`/sound-speed profile, or (b) asteroseismic large/small frequency separations for target stars, before this can be implemented meaningfully.
2. Once data source is confirmed, add `core/external_comparison.py` with a loader (following `data_loader.py` patterns) and `compute_external_deviation(n_global: float, reference_n: float) -> dict` (delta_n, RMS, PSI per thesis formula — re-read the methodology PDF's exact RMS/PSI definitions before implementing, not fully captured in this audit).
3. Wire into `pipeline.py` as an optional post-fit step (only runs if reference data is supplied), matching the plug-in point identified in Phase 0 item 8 (after line 159).

**Verification**: test against a known reference case once data is available.

**Guard**: do not implement with placeholder/fabricated reference numbers — this phase cannot be completed without real external data.

---

## Phase 9: PostgreSQL / DB storage module

**What**: Section 4 spec requires a 5th module (DB/storage) with PostgreSQL, indexing, BYTEA HDF5 storage, chunking. Confirmed fully absent (Phase 0: only CSV/HDF5/npz exist).

**Steps**:
1. **Ask user first**: this is a significant new dependency (psycopg2/asyncpg + a running Postgres instance) — confirm whether this is actually required for the thesis deliverable or whether the existing CSV/HDF5 storage is an accepted substitution, before building it. Large scope, don't build silently.
2. If confirmed: add `stellar_analyzer/storage/` module, `schema.sql` for star/profile/deviation tables with indexes on `star_id`, connection helper, `save_result_to_db(result: dict, conn) -> None`, BYTEA column storing gzip-compressed HDF5 blob of the profile (reuse `training_data.py`'s HDF5-write pattern in-memory via `io.BytesIO` + `h5py.File(..., driver="fileobj")`).

**Verification**: integration test requiring a test Postgres instance (or `testcontainers`/sqlite fallback — confirm with user which is acceptable for CI).

**Guard**: don't silently pick Postgres vs. sqlite vs. "skip and document as future work" — ask.

---

## Final Phase: Verification sweep

1. Run full suite: `.venv\Scripts\python.exe -m pytest -q --basetemp .pytest-tmp-run`
2. Re-run `scripts/build_paper_report_data.py` to confirm Phase 2/3 additions don't break the paper-evidence regeneration (per CLAUDE.md: "run after any change to fitting/deviation math").
3. Grep for leftover TODOs/placeholders introduced during phases 7-9 (which are blocked/ask-first) to ensure nothing half-finished ships silently.
4. Re-diff against original chapter3_summary.pdf checklist to confirm each MISSING/PARTIAL/MISMATCH item now reads DONE or has an explicit "blocked on user" note (Phases 8, 9).

---

## Sequencing note

Phases 1, 2, 3, 6 are self-contained, no external deps — do first, any order.
Phase 4, 5 touch the same file (`pinn_model.py`) — do sequentially, not parallel, to avoid merge conflicts; re-read current file state before Phase 5 since Phase 4 changes the training loop it doesn't touch attention, but stay safe.
Phase 7 needs a new dependency (astropy) — confirm before installing.
Phase 8, 9 are blocked on user-supplied data/decisions — do not start implementation until answered.

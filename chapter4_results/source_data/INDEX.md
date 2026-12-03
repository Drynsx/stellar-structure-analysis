# Source data

Copies of the evidence files the Chapter 4 numbers are read from.

| File | Origin | Content |
| :--- | :--- | :--- |
| `global_fits.csv` | `paper_report_data/01_part1_polytropic_indices/global_fits.csv` | Global n fits per snapshot |
| `piecewise_fits.csv` | `paper_report_data/01_part1_polytropic_indices/piecewise_fits.csv` | Piecewise fits per snapshot |
| `internal_consistency.csv` | `paper_report_data/01_part1_polytropic_indices/internal_consistency.csv` | Global vs local n, chi^2 comparison |
| `local_indices.csv` | `paper_report_data/01_part1_polytropic_indices/local_indices.csv` | n_local(r) for every snapshot (500 points each) |
| `local_n_error_propagation.csv` | `paper_report_data/01_part1_polytropic_indices/local_n_error_propagation.csv` | n_local with propagated uncertainty |
| `bootstrap_protocol.json` | `paper_report_data/01_part1_polytropic_indices/bootstrap_protocol.json` | Bootstrap sigma_n per snapshot (1000 resamples) |
| `global_parameters.csv` | `paper_report_data/01_part1_polytropic_indices/global_parameters.csv` | Mass, radius, Teff, L, age, stage per snapshot |
| `quality_checks.csv` | `paper_report_data/01_part1_polytropic_indices/quality_checks.csv` | Preprocessing / hydrostatic checks (native grid and 500-point regrid) |
| `grid_sensitivity.csv` | `paper_report_data/01_part1_polytropic_indices/grid_sensitivity.csv` | n_global and anomaly verdict on the uniform-r, uniform-mass, log-r and native grids |
| `source_manifest.csv` | `paper_report_data/01_part1_polytropic_indices/source_manifest.csv` | Provenance and SHA-256 of every raw profile |
| `deviation_summary.csv` | `paper_report_data/02_part2_physical_deviations/deviation_summary.csv` | Mass-weighted delta_n_i per snapshot |
| `driver_error_propagation.csv` | `paper_report_data/02_part2_physical_deviations/driver_error_propagation.csv` | Driver uncertainties (1% input error) |
| `radiation_error_propagation.csv` | `paper_report_data/02_part2_physical_deviations/radiation_error_propagation.csv` | Radiation-term error propagation |
| `global_residuals.csv` | `paper_report_data/03_part3_global_comparison/global_residuals.csv` | delta_global per snapshot |
| `contribution_percentages.csv` | `paper_report_data/03_part3_global_comparison/contribution_percentages.csv` | f_i per driver per snapshot |
| `anomaly_screening.csv` | `paper_report_data/03_part3_global_comparison/anomaly_screening.csv` | Classification per snapshot |
| `anomaly_rate_summary.json` | `paper_report_data/03_part3_global_comparison/anomaly_rate_summary.json` | Anomaly rate and exclusion counts |
| `excluded_snapshots.csv` | `paper_report_data/03_part3_global_comparison/excluded_snapshots.csv` | Excluded snapshots with reasons |
| `duplicate_snapshots.csv` | `paper_report_data/03_part3_global_comparison/duplicate_snapshots.csv` | Snapshots dropped as copies of an earlier track's snapshot |
| `section_4_3_anomaly_screening.md` | `paper_report_data/03_part3_global_comparison/section_4_3_anomaly_screening.md` | Full Section 4.3 text and table |
| `training_readiness.json` | `paper_report_data/04_part4_computational_implementation/machine_learning/training_readiness.json` | PINN metrics, LOTO, attention comparison |
| `external_validation.csv` | `paper_report_data/04_part4_computational_implementation/validation/external_validation.csv` | Model S / Kepler LEGACY comparison |
| `external_validation_summary.json` | `paper_report_data/04_part4_computational_implementation/validation/external_validation_summary.json` | External validation summary and PSI status |
| `validation_summary.json` | `paper_report_data/04_part4_computational_implementation/validation/validation_summary.json` | Validation summary |
| `results.json` | `outputs/loto_validation/results.json` | Leave-one-track-out results (multi-seed) |
| `per_star_random_split_results.json` | `outputs/per_star_random_split/results.json` | Per-star loss on the random split (multi-seed) |
| `attention_heads_comparison_dedup_12track_results.json` | `outputs/attention_heads_comparison_dedup_12track/results.json` | Attention-head comparison raw results |
| `mesa_web_jobs_manifest.csv` | `data/raw/mesa_web_jobs_manifest.csv` | MESA-Web jobs, masses, duplicates |
| `model_s_profile_full.csv` | `data/reference/model_s_profile_full.csv` | Model S reference (full 2482-row table) |
| `kepler_legacy_sample.csv` | `data/reference/kepler_legacy_sample.csv` | Kepler LEGACY reference sample |
| `pinn_training.json` | `configs/pinn_training.json` | PINN training configuration |
| `README.md` | `models/README.md` | Checkpoint description |

Not copied (large): `paper_report_data/02_part2_physical_deviations/radial_deviation_profiles.csv` (driver profiles, 500 points x every snapshot) and the per-snapshot radial profiles in `paper_report_data/01_part1_polytropic_indices/profiles/`.

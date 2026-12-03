# Chapter 4 - Results

*Generated 2026-12-03 by `scripts/build_chapter4_results.py` from commit `feae66e`. Every number below is read from the files in `source_data/` and `tables/`; re-run the script after regenerating the evidence package instead of editing numbers by hand.*

## 4.0 Data actually analysed

The results come from **9 distinct MESA-Web stellar evolution tracks** (initial masses 0.8, 1, 1.2, 1.5, 1.8, 2, 3, 4, 5 Msun, Z = 0.02, MESA r12778), stored as 10 MESA-Web jobs. Two further jobs were byte-identical re-runs (identical inlists) and were dropped automatically; the two 0.8 Msun jobs use identical physics and differ only in profile cadence, so they are treated as one star wherever stars are counted.

* **Evidence package (Sections 4.1-4.3):** 73 snapshots, at most 8 evenly spaced in model number per track, each regridded to 500 radial points.
* **PINN dataset (Section 4.4):** 1605 snapshots (every snapshot of every track younger than 14 Gyr).
* **Excluded:** of the 89 screened snapshots, 16 are older than 14 Gyr (all in the 0.8 Msun jobs) and 0 have a non-converged piecewise fit (Section 4.3.2).
* **Duplicate snapshots:** 267 snapshots are the same MESA model saved by two jobs of one star; only the first copy is sampled, so none is screened or counted twice (Section 4.3.2).

**Scope statement for Chapter 1/4.** The analysed sample covers 0.8-5 Msun at solar metallicity from MESA-Web only. The originally planned 0.1-10 Msun range and the >50,000-model MIST/BaSTI grid were not analysed and belong in the limitations / future-work section (Section 4.7).

Table 4.1 - Stars in the sample (`tables/t4_01_dataset_by_star.csv`)

| Initial mass (Msun) | MESA-Web jobs used | Duplicate jobs dropped | Final mass (Msun) | Snapshots in evidence package | Stages covered | Age range (Gyr) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8 | 07072672332, 08042672988 | 07072672334 | 0.548 | 9 | pre-main-sequence, main-sequence | <0.001 to 13.7 |
| 1 | 03242664908 | - | 1.000 | 8 | pre-main-sequence, main-sequence | <0.001 to 4.6 |
| 1.2 | 08042672990 | - | 0.575 | 8 | pre-main-sequence, post-main-sequence, core-helium-burning, post-core-helium-burning | <0.001 to 6.43 |
| 1.5 | 08042672992 | - | 1.205 | 8 | pre-main-sequence, post-main-sequence, core-helium-burning, post-core-helium-burning | <0.001 to 2.98 |
| 1.8 | 08042672994 | - | 1.717 | 8 | pre-main-sequence, post-main-sequence, core-helium-burning, post-core-helium-burning | <0.001 to 1.65 |
| 2 | 08042672996 | - | 1.901 | 8 | pre-main-sequence, post-main-sequence, core-helium-burning, post-core-helium-burning | <0.001 to 1.22 |
| 3 | 08042672998 | - | 2.884 | 8 | pre-main-sequence, post-core-helium-burning | <0.001 to 0.451 |
| 4 | 08042673000 | - | 0.777 | 8 | pre-main-sequence, post-core-helium-burning | <0.001 to 0.193 |
| 5 | 07232672690 | 08042673002 | 0.893 | 8 | pre-main-sequence, post-core-helium-burning | <0.001 to 0.106 |

## 4.1 Part 1 - Polytropic indices of real stellar models

### 4.1.1 Global polytropic index

Across all 73 snapshots the fitted global index spans n_global = 1.64-8.00 (median 2.47). No single n describes the sample: the index rises with evolutionary stage, from a near-convective n = 1.90 (median, pre-main-sequence) to 2.72 on the main sequence and 3.03 after core helium burning, as the core becomes centrally condensed (Figures 4.1-4.2, Tables 4.2-4.3).

Bootstrap resampling (1,000 resamples per snapshot, seed 42) completed with a 100% success rate for every snapshot. The median bootstrap uncertainty is sigma_n = 0.033 (75th percentile 0.049, maximum 0.391), so the stage-to-stage changes in n_global are far larger than the fit uncertainty.

**Caveat - fits at the bound.** 5 snapshots (1.2 Msun, 5 Msun, all post-core-helium-burning) returned n_global = 8.000, the upper limit the fitter allows. For these profiles the true best-fit index is not constrained (the giant envelopes are far less centrally condensed than any polytrope with n <= 8 can represent); treat their n_global as a lower bound, not a measurement.

![Figure 4.1](figures/fig4_01_n_global_vs_age.png)

Figure 4.1 - Global polytropic index along each track (snapshots in evolutionary order). Dotted lines: n = 1.5 and n = 3; dashed: fitter bound.

![Figure 4.2](figures/fig4_02_n_global_by_stage.png)

Figure 4.2 - Global index by evolutionary stage.

Table 4.2 - Global index per star (`tables/t4_02_global_index_by_star.csv`)

| initial_mass_msun | snapshots | n_global_mean | n_global_min | n_global_max | fits_at_n_upper_bound | bootstrap_sigma_n_median | reduced_chi2_median |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8 | 9 | 2.142 | 1.680 | 2.716 | 0 | 0.049 | 75.8 |
| 1 | 8 | 2.195 | 1.640 | 3.085 | 0 | 0.046 | 65.1 |
| 1.2 | 8 | 3.349 | 1.921 | 8.000 | 1 | 0.022 | 87.9 |
| 1.5 | 8 | 2.587 | 1.912 | 3.625 | 0 | 0.024 | 85.5 |
| 1.8 | 8 | 2.438 | 1.911 | 3.285 | 0 | 0.023 | 79.5 |
| 2 | 8 | 2.370 | 1.909 | 3.044 | 0 | 0.022 | 84.0 |
| 3 | 8 | 2.413 | 1.898 | 2.709 | 0 | 0.028 | 75.5 |
| 4 | 8 | 3.351 | 1.849 | 7.041 | 0 | 0.054 | 79.0 |
| 5 | 8 | 5.624 | 1.802 | 8.000 | 4 | 0.006 | 100.7 |

Table 4.3 - Global index per evolutionary stage (`tables/t4_03_global_index_by_stage.csv`)

| evolution_stage | snapshots | n_global_mean | n_global_median | n_global_min | n_global_max | fits_at_n_upper_bound |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| pre-main-sequence | 17 | 1.832 | 1.898 | 1.640 | 1.934 | 0 |
| main-sequence | 7 | 2.698 | 2.716 | 2.418 | 3.085 | 0 |
| post-main-sequence | 15 | 2.381 | 2.344 | 2.010 | 3.025 | 0 |
| core-helium-burning | 4 | 2.209 | 2.125 | 2.013 | 2.572 | 0 |
| post-core-helium-burning | 30 | 3.977 | 3.027 | 2.181 | 8.000 | 5 |

### 4.1.2 Local and piecewise indices

The local index n(r) = (dlnP/dlnrho - 1)^-1 (Savitzky-Golay derivative, core extrapolated below r/R = 0.032 where dlnrho/dr -> 0) and its 1%-input-error propagation are shown in the evidence-package figure below. The piecewise fit (core r/R < 0.25, radiative 0.25-0.70, convective > 0.70, pressure-continuity enforced) converged for 73 of 73 snapshots. Averaged per star, the envelope index n_conv = 1.86-3.04 and the radiative-zone index n_rad = 1.53-2.04; neither zone sits at the textbook values (1.5 and 3) because each zone average mixes stages with very different structure (Figure 4.3).

![Figure 4.3](figures/fig4_03_piecewise_by_star.png)

Figure 4.3 - Mean piecewise index per zone and star.

![Local n with propagated error](figures/pkg_01_local_n_error_propagation.png)

Figure 4.3b - Local index n(r) with propagated uncertainty (evidence package).

### 4.1.3 Internal consistency

* **Global vs radially averaged local index.** |n_global - <n_local>| has mean 1.19 and median 0.65; it is below 0.5 for 30 of 73 snapshots. By stage the median is pre-main-sequence 0.40, main-sequence 0.14, post-main-sequence 0.46, core-helium-burning 0.24, post-core-helium-burning 1.31: agreement is best on the main sequence and worst after core helium burning, where n_local varies strongly across the star and a single n is not representative.
* **Piecewise vs single polytrope (like-for-like).** The reported global n comes from a Lane-Emden fit to rho(r), while the piecewise fit works on ln P versus ln rho, so their chi^2 values are not comparable. The test is therefore run on the piecewise fit's own residuals and error model: a single polytrope P = K rho^gamma (2 free parameters) against the continuous three-zone fit (6 parameters, 2 continuity constraints, so 4 free). The models are nested, so an F-test applies. The three-zone fit is significantly better (p < 0.05) for 71 of 73 snapshots; median F = 133.8, median reduced chi^2 0.23 (single) vs 0.14 (piecewise). By stage: pre-main-sequence 17/17, main-sequence 7/7, post-main-sequence 14/15, core-helium-burning 4/4, post-core-helium-burning 29/30.
* **Hydrostatic equilibrium.** The check integrates dP/dr = -G m rho / r^2 inward from the surface on each model's own (native) MESA grid and compares the result with the tabulated pressure (pass: median |P_int - P|/P <= 5% and 95th percentile <= 25%, r/R <= 0.98). All MESA inputs are in balance: 73 of 73 pass, median residual 0.68% (max over all points and snapshots 8.6%, from mixing MESA's cell-centre and cell-face quantities). An earlier version of this check used pointwise finite differences on the regridded profile and failed most evolved snapshots; those failures came from the regridding (below), not from the models.
* **Regridding fidelity.** The same test on the 500-point uniform radial grid used for every fit passes the bulk criterion for 73 of 73 snapshots, but the worst-point error grows with evolution (median per stage: pre-main-sequence 3%, main-sequence 5%, post-main-sequence 113%, core-helium-burning 95%, post-core-helium-burning 102%). A uniform grid in r has its first step at R/(N-1); in evolved stars the dense core is smaller than that, so the core is represented by one or two points.
* **Grid sensitivity of n_global.** Refitting the same Lane-Emden model to the native MESA grid instead of the uniform grid changes n_global (Table 4.4b): median change pre-main-sequence +0.35, main-sequence -1.63, post-main-sequence +5.27, core-helium-burning +3.76, post-core-helium-burning +4.97; 41 native-grid fits sit at the n = 8 bound. The fit weights every grid point equally, so n_global depends on how the radius is sampled; the uniform-grid values are the ones reported throughout this chapter, and only their stage-to-stage trends (not their absolute values for evolved stars) should be treated as robust. Grids uniform in enclosed mass and in log r (Table 4.4c) do not converge on one value either; their effect on the anomaly screen is in Section 4.3.

Table 4.4 - Piecewise indices and internal consistency per star (`tables/t4_04_piecewise_and_internal_consistency_by_star.csv`)

| initial_mass_msun | n_core_mean | n_rad_mean | n_conv_mean | piecewise_success | mean_abs_n_global_minus_mean_n_local | hydrostatic_pass_native | hydrostatic_pass_regrid | f_test_p_below_0_05 | snapshots |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8 | 4.075 | 1.935 | 2.339 | 9 | 0.278 | 9 | 9 | 9 | 9 |
| 1 | 1.824 | 2.045 | 2.352 | 8 | 0.324 | 8 | 8 | 8 | 8 |
| 1.2 | 2.326 | 1.530 | 2.009 | 8 | 1.593 | 8 | 8 | 7 | 8 |
| 1.5 | 2.169 | 1.668 | 2.193 | 8 | 0.774 | 8 | 8 | 8 | 8 |
| 1.8 | 2.015 | 1.664 | 2.205 | 8 | 0.692 | 8 | 8 | 7 | 8 |
| 2 | 2.101 | 1.605 | 2.187 | 8 | 0.675 | 8 | 8 | 8 | 8 |
| 3 | 1.976 | 1.770 | 1.860 | 8 | 0.788 | 8 | 8 | 8 | 8 |
| 4 | 2.118 | 1.772 | 1.863 | 8 | 1.769 | 8 | 8 | 8 | 8 |
| 5 | 2.522 | 1.889 | 3.038 | 8 | 3.901 | 8 | 8 | 8 | 8 |

Table 4.4b - n_global on the uniform analysis grid vs the native MESA grid, by stage (`tables/t4_04b_grid_sensitivity_by_stage.csv`)

| evolution_stage | snapshots | n_global_uniform_median | n_global_native_median | delta_n_median | delta_n_min | delta_n_max | native_at_bound | regrid_hydrostatic_max_error_median |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pre-main-sequence | 17 | 1.90 | 2.24 | +0.35 | -1.42 | +0.50 | 0 | 0.03 |
| main-sequence | 7 | 2.72 | 1.23 | -1.63 | -2.17 | -1.18 | 0 | 0.05 |
| post-main-sequence | 15 | 2.34 | 8.00 | +5.27 | +0.13 | +5.70 | 9 | 1.13 |
| core-helium-burning | 4 | 2.13 | 6.11 | +3.76 | +0.94 | +5.88 | 2 | 0.95 |
| post-core-helium-burning | 30 | 3.03 | 8.00 | +4.97 | -0.00 | +5.82 | 30 | 1.02 |

Table 4.4c - Median n_global per stage on each radial grid, eligible snapshots (`tables/t4_04c_n_global_by_grid_and_stage.csv`)

| evolution_stage | n_global_uniform_r_500 | n_global_uniform_mass_500 | n_global_log_r_500 | n_global_native_grid |
| :--- | ---: | ---: | ---: | ---: |
| pre-main-sequence | 1.90 | 1.88 | 1.80 | 2.24 |
| main-sequence | 2.72 | 2.97 | 2.98 | 1.23 |
| post-main-sequence | 2.34 | 2.32 | 3.52 | 8.00 |
| core-helium-burning | 2.13 | 2.16 | 6.02 | 6.11 |
| post-core-helium-burning | 3.03 | 3.11 | 8.00 | 8.00 |

![Internal consistency](figures/pkg_01_internal_external_validation.png)

Figure 4.3c - Internal-consistency checks (evidence package).

## 4.2 Part 2 - Physical drivers of the deviation

Each driver's mass-weighted <delta_n_i> was converted into a relative contribution f_i = |<delta_n_i>| / sum |<delta_n_j>| x 100% (sums to 100% for every snapshot).

* **Overall ranking (mean f_i):** Radiation pressure 44.0%; Convection 32.6%; Nuclear concentration 14.4%; Degeneracy 8.7%; Composition gradient 0.2%.
* **Dominant driver per snapshot:** Radiation pressure in 48; Convection in 18; Nuclear concentration in 7 of 73 snapshots.
* **By evolutionary stage** (Table 4.6): pre-main-sequence: convection 91%, then nuclear concentration 8%; main-sequence: nuclear concentration 61%, then degeneracy 26%; post-main-sequence: radiation pressure 51%, then convection 23%; core-helium-burning: radiation pressure 46%, then convection 24%; post-core-helium-burning: radiation pressure 74%, then convection 11%. Convection controls the fully convective pre-main-sequence models, central energy concentration (with degeneracy) the main sequence, and radiation pressure every post-main-sequence stage.
* **By mass** (Table 4.5): the radiation-pressure share grows with mass among the evolved-track stars, from 56% at 1.2 Msun to 75% at 5 Msun, while the 0.8 and 1.0 Msun samples (pre-main-sequence and main-sequence only) are convection-dominated.
* The composition-gradient term is negligible everywhere (mean f_mu = 0.25%); with the Chapter 3 coefficient (0.8) and H_rho in units of R it cannot compete with the other drivers.
* **Error propagation** (1% input uncertainty, 500 seeded Monte Carlo draws per snapshot, propagated over every zone of the profile; Table 4.7). Each radial driver is propagated through the same mass-weighted average that enters delta_global, under two error models: independent per-zone errors (every zone of every input gets its own factor) and zone-correlated errors (one factor per input, shared by all zones). Radiation pressure: median sigma 2.5e-02 per-zone and 3.3e-02 correlated on a median <delta_n_rad> of 2.047. Convection: 7.1e-04 per-zone, 1.2e-02 correlated, on a median term of 0.855. Degeneracy: 2.5e-06 per-zone, 3.9e-06 correlated, on 0.372. Composition gradient: the term is built on d ln mu / d ln r, so independent per-zone noise is amplified by the inverse grid spacing (median sigma 5.5e-03, median ratio sigma/term 1.2), while a zone-correlated error in mu cancels in the derivative and leaves only the H_rho scaling (median 4.1e-05). The composition term is too small to matter either way (max 0.027 + per-zone sigma 0.014). The nuclear-concentration term is a ratio of two radial integrals (core vs total nuclear luminosity): a 1% relative error that is the same in every zone cancels exactly (sigma 2.8e-16), and independent 1% per-zone errors give a median sigma of 2.5e-16 (max 3.7e-04) on a median term of 0.500. The term is capped at 0.5 when all nuclear burning lies inside 0.1 R, which holds for 49 of 73 snapshots; there the ratio is insensitive to input errors. An earlier nuclear estimate that shifted every zone by 1% of the peak value (kept as `sigma_delta_n_nuc_additive_offset`, median 1.64) overstated the error by adding luminosity to the envelope. The earlier single-layer (innermost zone) values are kept as `*_center` columns in `driver_error_propagation.csv`; they are not the quantity used in delta_global. Summed in quadrature, the largest per-zone driver sigma on any snapshot is 0.188, against the anomaly threshold of 5.

![Figure 4.4](figures/fig4_04_driver_contribution_by_star.png)

Figure 4.4 - Mean relative contribution of each driver per star.

Table 4.5 - Mean contribution per star, % (`tables/t4_05_driver_contribution_by_star.csv`)

| initial_mass_msun | Radiation pressure (%) | Composition gradient (%) | Convection (%) | Nuclear concentration (%) | Degeneracy (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0.8 | 1.7 | 0.8 | 55.2 | 28.7 | 13.6 |
| 1 | 1.3 | 0.4 | 58.8 | 30.0 | 9.5 |
| 1.2 | 56.1 | 0.1 | 23.0 | 10.5 | 10.3 |
| 1.5 | 50.1 | 0.1 | 27.6 | 12.7 | 9.5 |
| 1.8 | 48.6 | 0.1 | 29.9 | 12.1 | 9.3 |
| 2 | 47.8 | 0.1 | 30.7 | 12.4 | 9.1 |
| 3 | 56.7 | 0.1 | 27.1 | 9.6 | 6.4 |
| 4 | 64.6 | 0.2 | 22.4 | 7.4 | 5.4 |
| 5 | 74.6 | 0.1 | 15.7 | 4.7 | 4.9 |

Table 4.6 - Mean contribution per evolutionary stage, % (`tables/t4_06_driver_contribution_by_stage.csv`)

| evolution_stage | Radiation pressure (%) | Composition gradient (%) | Convection (%) | Nuclear concentration (%) | Degeneracy (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| pre-main-sequence | 0.3 | 0.3 | 90.8 | 7.7 | 0.9 |
| main-sequence | 3.6 | 1.1 | 8.0 | 61.3 | 26.0 |
| post-main-sequence | 51.3 | 0.1 | 23.3 | 13.6 | 11.7 |
| core-helium-burning | 45.9 | 0.1 | 23.9 | 18.2 | 12.0 |
| post-core-helium-burning | 74.4 | 0.1 | 11.1 | 7.2 | 7.2 |

Table 4.7 - Driver statistics (`tables/t4_07_driver_statistics.csv`)

| Driver | Mean delta_n (mass-weighted) | Median delta_n | Max delta_n | Mean contribution (%) | Snapshots where dominant | Median sigma, per-zone 1% error (all zones) | Median sigma, zone-correlated 1% error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Radiation pressure | 3.383 | 2.047 | 18.766 | 44.0 | 48 | 0.025 | 0.033 |
| Composition gradient | 0.005 | 0.004 | 0.027 | 0.2 | 0 | 0.005 | 0.000 |
| Convection | 0.723 | 0.855 | 1.260 | 32.6 | 18 | 0.001 | 0.012 |
| Nuclear concentration | 0.372 | 0.500 | 0.500 | 14.4 | 7 | 0.000 | 0.000 |
| Degeneracy | 0.362 | 0.372 | 1.125 | 8.7 | 0 | 0.000 | 0.000 |

![Driver values with propagated uncertainty (evidence package).](figures/pkg_02_driver_error_propagation.png)

Figure - Driver values with propagated uncertainty (evidence package).

![Correlation of each driver with delta_global (evidence package).](figures/pkg_02_driver_delta_global_correlation.png)

Figure - Correlation of each driver with delta_global (evidence package).

![Contribution percentages per snapshot (evidence package).](figures/pkg_03_contribution_percentages.png)

Figure - Contribution percentages per snapshot (evidence package).

## 4.3 Part 3 - Global comparison and anomaly screening

The master residual delta_global = (n_observed - n_base) - sum <delta_n_i> was evaluated for every snapshot (n_base = 1.5 for 68 snapshots and 3.0 for 5); a snapshot is anomalous when |delta_global| > 5.

### 4.3.1 Anomaly rate

* **Eligible snapshots:** 73; **anomalous:** 13; **anomaly rate 17.8%**.
* **Denominator:** N_main = N_total - N_late - N_stuck = 89 - 16 - 0 = 73, so the rate is 13/73.
* **Sensitivity check:** with both excluded groups included, 14 of 89 screened snapshots are anomalous (15.7%).
* All 13 anomalies are **post-core-helium-burning** snapshots of the 1.5, 2, 3, 4, 5 Msun tracks; no pre-main-sequence, main-sequence or core-helium-burning snapshot is anomalous (max |delta_global| among the 24 pre-MS/MS snapshots: 1.28).
* Every anomaly has **delta_global < 0**: the five-driver model *over*-predicts the deviation (mean delta_n_theory 12.56 vs observed 3.06), driven by the radiation-pressure term (mean delta_n_rad 10.84 in anomalies). 4 of the 13 anomalies also have n_global at the fitter bound.
* **Robustness to the radial grid** (Tables 4.10b and 4.10c). n_global was refitted on 500-point grids uniform in enclosed mass and in log r and on the native MESA grid, and delta_global recomputed with the driver terms unchanged (delta_global shifts by exactly the change in n_global). uniform in r (analysis grid): 13 anomalous; uniform in mass: 12 anomalous; uniform in log r: 5 anomalous; native MESA grid: 5 anomalous. **5 of the 13 anomalies are anomalous on every grid**; 4 of them have n_global at the n = 8 bound on every grid (lowest n_global of the 5 on any grid: 7.04), so their |delta_global| is set partly by the cap and is a lower limit on how far the driver model misses, not a measured value. The other 8 depend on the grid: the log-r and native grids, which sample the core densely, raise n_global (towards or onto the bound) and bring delta_global back inside the threshold; the uniform-mass grid barely changes n_global. No snapshot that is normal on the analysis grid becomes anomalous on another grid. The anomaly rate is therefore reported with this range, not as a single number.

**Interpretation.** In this sample the screen flags giants whose structure lies outside the validity of the five-driver corrections (and partly outside the fitter's n range), not stars with unexplained missing physics. These are the expected failure modes of the method and should be reported as such; the screen correctly returns *normal* for every main-sequence and pre-main-sequence model.

![Figure 4.5](figures/fig4_05_delta_global_by_star.png)

Figure 4.5 - delta_global for every eligible snapshot; dashed lines at +/-5.

Table 4.8 - Global residual per star (`tables/t4_08_global_residual_by_star.csv`)

| initial_mass_msun | snapshots | n_base_3_count | delta_n_observed_mean | delta_n_theory_mean | delta_global_median | max_abs_delta_global | anomalies |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8 | 9 | 0 | 0.642 | 0.743 | -0.337 | 1.065 | 0 |
| 1 | 8 | 0 | 0.695 | 0.778 | -0.440 | 1.279 | 0 |
| 1.2 | 8 | 0 | 1.849 | 5.060 | -3.302 | 4.930 | 0 |
| 1.5 | 8 | 0 | 1.087 | 4.250 | -3.080 | 6.226 | 1 |
| 1.8 | 8 | 0 | 0.938 | 3.890 | -2.858 | 4.769 | 0 |
| 2 | 8 | 0 | 0.870 | 3.978 | -2.609 | 5.116 | 1 |
| 3 | 8 | 0 | 0.913 | 4.714 | -4.222 | 5.101 | 1 |
| 4 | 8 | 1 | 1.664 | 7.472 | -5.050 | 15.475 | 4 |
| 5 | 8 | 4 | 3.374 | 13.243 | -11.151 | 15.391 | 6 |

Table 4.9 - Anomalies per evolutionary stage (`tables/t4_09_anomaly_by_stage.csv`)

| evolution_stage | snapshots | anomalies | delta_global_median | max_abs_delta_global |
| :--- | ---: | ---: | ---: | ---: |
| pre-main-sequence | 17 | 0 | -0.823 | 1.100 |
| main-sequence | 7 | 0 | 0.928 | 1.279 |
| post-main-sequence | 15 | 0 | -2.891 | 3.330 |
| core-helium-burning | 4 | 0 | -2.436 | 2.940 |
| post-core-helium-burning | 30 | 13 | -4.872 | 15.475 |

Table 4.10 - Anomalous snapshots (`tables/t4_10_anomalous_snapshots.csv`)

| star_id | initial_mass_msun | age_gyr | evolution_stage | n_global | at_n_bound | delta_n_observed | delta_n_theory | delta_global | delta_n_rad |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mesa_model_j05_14300_profile_292 | 1.5 | 2.985 | post-core-helium-burning | 3.625 | False | 2.125 | 8.350 | -6.226 | 6.599 |
| mesa_model_j07_10950_profile_225 | 2 | 1.216 | post-core-helium-burning | 3.044 | False | 1.544 | 6.660 | -5.116 | 4.873 |
| mesa_model_j08_9350_profile_194 | 3 | 0.451 | post-core-helium-burning | 2.576 | False | 1.076 | 6.177 | -5.101 | 4.383 |
| mesa_model_j09_4600_profile_99 | 4 | 0.193 | post-core-helium-burning | 2.893 | False | 1.393 | 6.656 | -5.263 | 4.862 |
| mesa_model_j09_5850_profile_124 | 4 | 0.193 | post-core-helium-burning | 3.433 | False | 1.933 | 7.591 | -5.657 | 5.797 |
| mesa_model_j09_7050_profile_148 | 4 | 0.193 | post-core-helium-burning | 4.042 | False | 2.542 | 9.244 | -6.703 | 7.461 |
| mesa_model_j09_8300_profile_173 | 4 | 0.193 | post-core-helium-burning | 7.041 | False | 4.041 | 19.516 | -15.475 | 17.891 |
| mesa_model_j02_2150_profile_50 | 5 | 0.106 | post-core-helium-burning | 3.298 | False | 1.798 | 7.295 | -5.497 | 5.515 |
| mesa_model_j02_3350_profile_74 | 5 | 0.106 | post-core-helium-burning | 4.879 | False | 3.379 | 10.323 | -6.945 | 8.511 |
| mesa_model_j02_4600_profile_99 | 5 | 0.106 | post-core-helium-burning | 8.000 | True | 5.000 | 20.381 | -15.381 | 18.756 |
| mesa_model_j02_5800_profile_123 | 5 | 0.106 | post-core-helium-burning | 8.000 | True | 5.000 | 20.391 | -15.391 | 18.766 |
| mesa_model_j02_7050_profile_148 | 5 | 0.106 | post-core-helium-burning | 8.000 | True | 5.000 | 20.385 | -15.385 | 18.760 |
| mesa_model_j02_8250_profile_172 | 5 | 0.106 | post-core-helium-burning | 8.000 | True | 5.000 | 20.358 | -15.358 | 18.732 |

Table 4.10b - Anomaly count when n_global is fitted on each radial grid (`tables/t4_10b_anomaly_count_by_grid.csv`)

| Grid for n_global | Anomalous snapshots | Also anomalous on the analysis grid | n_global at the n = 8 bound |
| :--- | ---: | ---: | ---: |
| uniform in r (analysis grid) | 13 | 13 | 5 |
| uniform in mass | 12 | 12 | 6 |
| uniform in log r | 5 | 5 | 18 |
| native MESA grid | 5 | 5 | 41 |

Table 4.10c - delta_global per grid for every snapshot flagged on at least one grid (`tables/t4_10c_anomaly_verdict_by_grid.csv`)

| star_id | initial_mass_msun | age_gyr | evolution_stage | n_global_uniform_r_500 | n_global_uniform_mass_500 | n_global_log_r_500 | n_global_native_grid | delta_global_uniform_r | delta_global_uniform_mass | delta_global_log_r | delta_global_native | anomaly_grid_count | anomaly_verdict_robust |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mesa_model_j05_14300_profile_292 | 1.5 | 2.985 | post-core-helium-burning | 3.62 | 3.97 | 8.00 | 8.00 | -6.23 | -5.88 | -1.85 | -1.85 | 2 | False |
| mesa_model_j07_10950_profile_225 | 2 | 1.216 | post-core-helium-burning | 3.04 | 3.19 | 6.80 | 8.00 | -5.12 | -4.97 | -1.36 | -0.16 | 1 | False |
| mesa_model_j08_9350_profile_194 | 3 | 0.451 | post-core-helium-burning | 2.58 | 2.61 | 4.16 | 8.00 | -5.10 | -5.07 | -3.52 | 0.32 | 2 | False |
| mesa_model_j09_4600_profile_99 | 4 | 0.193 | post-core-helium-burning | 2.89 | 2.92 | 8.00 | 8.00 | -5.26 | -5.24 | -0.16 | -0.16 | 2 | False |
| mesa_model_j09_5850_profile_124 | 4 | 0.193 | post-core-helium-burning | 3.43 | 3.24 | 8.00 | 8.00 | -5.66 | -5.85 | -1.09 | -1.09 | 2 | False |
| mesa_model_j09_7050_profile_148 | 4 | 0.193 | post-core-helium-burning | 4.04 | 3.64 | 8.00 | 8.00 | -6.70 | -7.11 | -2.74 | -2.74 | 2 | False |
| mesa_model_j09_8300_profile_173 | 4 | 0.193 | post-core-helium-burning | 7.04 | 8.00 | 8.00 | 8.00 | -15.48 | -14.52 | -14.52 | -14.52 | 4 | True |
| mesa_model_j02_2150_profile_50 | 5 | 0.106 | post-core-helium-burning | 3.30 | 3.23 | 8.00 | 8.00 | -5.50 | -5.56 | -0.80 | -0.80 | 2 | False |
| mesa_model_j02_3350_profile_74 | 5 | 0.106 | post-core-helium-burning | 4.88 | 4.34 | 8.00 | 8.00 | -6.94 | -7.48 | -3.82 | -3.82 | 2 | False |
| mesa_model_j02_4600_profile_99 | 5 | 0.106 | post-core-helium-burning | 8.00 | 8.00 | 8.00 | 8.00 | -15.38 | -15.38 | -15.38 | -15.38 | 4 | True |
| mesa_model_j02_5800_profile_123 | 5 | 0.106 | post-core-helium-burning | 8.00 | 8.00 | 8.00 | 8.00 | -15.39 | -15.39 | -15.39 | -15.39 | 4 | True |
| mesa_model_j02_7050_profile_148 | 5 | 0.106 | post-core-helium-burning | 8.00 | 8.00 | 8.00 | 8.00 | -15.38 | -15.38 | -15.38 | -15.38 | 4 | True |
| mesa_model_j02_8250_profile_172 | 5 | 0.106 | post-core-helium-burning | 8.00 | 8.00 | 8.00 | 8.00 | -15.36 | -15.36 | -15.36 | -15.36 | 4 | True |

### 4.3.2 Excluded snapshots

Reported as their own line item, not part of the table or the rate above (`tables/t4_11_excluded_snapshots.csv`):

| Exclusion group | `exclusion_reason` | Count | Reason |
| :--- | :--- | ---: | :--- |
| Age > 14 Gyr (N_late) | `age_gt_14Gyr` | 16 | star_age > 14 Gyr, i.e. older than the universe (about 13.8 Gyr), so the snapshot cannot correspond to an observable star. MESA-Web keeps evolving low-mass tracks past this age (the 0.8 Msun tracks spend most of their snapshots there). The pipeline rejects these ages. |
| Piecewise fit success=False (N_stuck) | `piecewise_not_converged` | 0 | Piecewise fit flagged success=False: the SLSQP optimizer stopped at its iteration limit although the continuity constraint was met. The fit is retained in the Part 1 tables but the snapshot is not counted in the anomaly rate. |

**Reconciliation:** N_total = N_main + N_late + N_stuck, i.e. 89 = 73 + 16 + 0. A snapshot in both groups is counted once, under age (0 such snapshot(s) in this sample).

Age > 14 Gyr (16): `mesa_model_j01_0624_profile_28`, `mesa_model_j01_3700_profile_152`, `mesa_model_j01_5475_profile_223`, `mesa_model_j01_7250_profile_294`, `mesa_model_j01_9000_profile_364`, `mesa_model_j01_10725_profile_435`, `mesa_model_j01_12500_profile_07`, `mesa_model_j01_13644_profile_82`, `mesa_model_j03_0350_profile_10`, `mesa_model_j03_0550_profile_14`, `mesa_model_j03_0800_profile_20`, `mesa_model_j03_1050_profile_25`, `mesa_model_j03_1300_profile_30`, `mesa_model_j03_1500_profile_34`, `mesa_model_j03_1750_profile_39`, `mesa_model_j03_1950_profile_43`.

Piecewise fit not converged (0): none.

Per-track age exclusions among the screened snapshots: MESA-Web_Job_07072672332 8; MESA-Web_Job_08042672988 8.

Before sampling, 267 snapshot(s) were dropped as copies of a snapshot of an earlier track (3 aged 14 Gyr or less, 264 older): MESA-Web_Job_08042672988 267 (copies of MESA-Web_Job_07072672332). Same MESA model as a snapshot of an earlier track: the profile matches it in every header scalar and radial value (only the run date differs). This happens when one star is run twice at different profile cadences (the two 0.8 Msun jobs). The copy is dropped before the per-track subsample so no snapshot is screened or counted twice; it is not part of N_total. The list is `source_data/duplicate_snapshots.csv`.

Across every snapshot of the analysed tracks, before the per-track subsample, 529 are older than 14 Gyr: MESA-Web_Job_07072672332 497 of 500; MESA-Web_Job_08042672988 32 of 38. This track-pool count is not part of the reconciliation above.

Across every snapshot aged 14 Gyr or less, before the per-track subsample, 1 of 1605 piecewise fits are flagged success=False: MESA-Web_Job_07232672690 profile 84 (Iteration limit reached). This track-pool count is not part of the reconciliation above either.

The full Section 4.3 table with a diagnostic reason for every snapshot is `source_data/section_4_3_anomaly_screening.md`.

## 4.4 Part 4 - Physics-informed neural network

### 4.4.1 Training

The PINN (15-feature physics encoder, additive radial attention with 1 head, decoupled delta_n and profile heads) was trained with the Chapter 3 protocol: 70/15/15 split, batch 32, Adam lr 1e-3 with weight decay 1e-4, learning rate halved every 50 epochs, early stopping after 20 stale epochs (max 300), gradient clipping at 1.0, mixed precision on CUDA, physics-loss weight 0.01, seed 42.

| Snapshots (train/validation/test) | Split | Epochs run (max 300) | Best validation loss | Test loss |
| :--- | ---: | ---: | ---: | ---: |
| 1123/241/241 | random per-snapshot 70/15/15 (seeded) | 300 | 0.00722 | 0.00818 |

![Figure 4.6](figures/fig4_06_pinn_training_curve.png)

Figure 4.6 - Training history of the final checkpoint.

Losses are MSE of the sign-log-transformed delta_n plus MSE of the normalised profiles.

### 4.4.2 Generalisation to unseen stars (leave-one-track-out)

The random split above places neighbouring snapshots of every star in both training and test, so its test loss measures interpolation within known stars. To test generalisation, every snapshot of one star was held out, the model was trained on the other 8 stars (early stopping on 15% random snapshots of the training stars) and evaluated on the held-out star; this was repeated for all 9 stars and 3 seeds (seeds 0, 1, 2) with the final configuration (1 attention head, 300 epochs max). Baseline: random-split test data loss 0.01753 ± 0.00821 (mean ± sd over the same seeds). Data loss = MSE(delta_n) + MSE(profiles); the physics residual is reported separately.

* Interpolation stars (1, 1.2, 1.5, 1.8, 2, 3, 4 Msun): held-out data loss is 0.63-21.02x the baseline (group mean 0.0786 ± 0.0421).
* Extrapolation stars (0.8, 5 Msun): 0.8 Msun 88.9x; 5 Msun 7.6x (group mean 0.7244 ± 0.0921).
* Small held-out sets (noisy single-star estimates): 0.8 Msun (9 snapshots), 1 Msun (8 snapshots).
* 5 of 9 held-out stars have a mean held-out data loss above the random-split baseline (0.8, 1, 1.2, 4, 5 Msun); mean over stars 0.2221 ± 0.0311, median 0.0312 ± 0.0104.
* **The random-split test loss therefore overstates generalisation to unseen stars.**

To separate a lack of coverage from a star the model cannot fit at all, the random-split loss was broken down by star (`outputs/per_star_random_split/`, the random-split models of seeds 0, 1, 2, retrained identically). Overall random-split test data loss 0.01753 ± 0.00821; median training loss over stars 0.01471.

* The random-split test set contains 2/0/1 snapshots of the 0.8 Msun star; 5/1/0 snapshots of the 1 Msun star (per seed), so the random-split baseline hardly measures these stars.
* 0.8 Msun has a training loss above the median star even when its snapshots are in training (0.2008 ± 0.1421 vs median 0.0147), so it is fitted worse than most stars whether seen or not.
* 1 Msun has a training loss above the median star even when its snapshots are in training (0.1395 ± 0.1126 vs median 0.0147), so it is fitted worse than most stars whether seen or not.
* 1.2 Msun is fitted at least as well as the average star when its snapshots are in training (test loss 0.01075), but its held-out loss is 13.5 ± 12.5x that, 6.0-28.0x across seeds: the model can represent this star, so the held-out failure points to missing coverage by neighbouring stars rather than to the star itself.
* 4 Msun has a training loss above the median star even when its snapshots are in training (0.0249 ± 0.0172 vs median 0.0147), so it is fitted worse than most stars whether seen or not.
* 5 Msun has a training loss above the median star even when its snapshots are in training (0.0450 ± 0.0028 vs median 0.0147), so it is fitted worse than most stars whether seen or not.

![Figure 4.7](figures/fig4_07_leave_one_track_out.png)

Figure 4.7 - Held-out data loss relative to the random-split test data loss (log scale; mean ± sd over 3 seeds).

Table 4.11 - Leave-one-track-out results, mean ± sd over 3 seeds (`tables/t4_13_leave_one_track_out.csv`)

| held_out_star_msun | snapshots | position | data_loss_mean | data_loss_sd | physics_residual_mean | ratio_to_random_split_mean | ratio_to_random_split_sd | seeds_worse_than_random_split | seen_test_snapshots_per_seed | seen_train_data_loss_mean | seen_test_data_loss_mean | held_out_to_seen_ratio_mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8 | 9 | extrapolation | 1.34801 | 0.16149 | 0.9501 | 88.93 | 38.70 | 3/3 | 2 0 1 | 0.20083 | 0.13676 | 12.6 |
| 1 | 8 | interpolation | 0.35009 | 0.25538 | 0.7534 | 21.02 | 17.97 | 3/3 | 5 1 0 | 0.13949 | 0.21722 | 4.6 |
| 1.2 | 288 | interpolation | 0.12058 | 0.07259 | 0.9640 | 8.57 | 7.42 | 3/3 | 47 43 47 | 0.01346 | 0.01075 | 13.5 |
| 1.5 | 292 | interpolation | 0.00984 | 0.00090 | 0.9776 | 0.64 | 0.26 | 0/3 | 51 50 42 | 0.01255 | 0.01535 | 0.9 |
| 1.8 | 244 | interpolation | 0.01287 | 0.00152 | 0.9300 | 0.81 | 0.25 | 0/3 | 30 35 32 | 0.01309 | 0.00974 | 1.4 |
| 2 | 225 | interpolation | 0.00971 | 0.00079 | 0.9426 | 0.63 | 0.24 | 0/3 | 32 27 39 | 0.01398 | 0.01200 | 0.9 |
| 3 | 194 | interpolation | 0.01737 | 0.00609 | 0.9559 | 1.21 | 0.77 | 2/3 | 23 31 29 | 0.01471 | 0.02416 | 1.7 |
| 4 | 173 | interpolation | 0.02952 | 0.01533 | 0.9490 | 1.66 | 0.31 | 3/3 | 25 27 33 | 0.02492 | 0.01868 | 2.1 |
| 5 | 172 | extrapolation | 0.10087 | 0.10306 | 0.8674 | 7.59 | 9.25 | 3/3 | 26 27 18 | 0.04497 | 0.02821 | 7.0 |

`seen_*` columns: the same star when its snapshots are in the random split (training and test loss, test snapshots per seed); `held_out_to_seen_ratio` = held-out loss / that test loss, same seed.

### 4.4.3 Number of attention heads

Chapter 3 specifies a multi-head attention layer. 1 and 4 heads were compared with the same configuration and 3 seeds (same seed = same split for both head counts) on the 1605-snapshot dataset, on the random split and with each of the 9 stars held out in turn.

* Random split: 1 head gave test loss 0.0175 +/- 0.0082 and 4 heads 0.0129 +/- 0.0016; paired by seed, 4 heads were better on 2/3 seeds, mean difference -0.0046, paired t-test p = 0.46.
* Held-out stars: mean held-out loss over stars 0.2221 +/- 0.0311 (1 head) and 0.2762 +/- 0.0733 (4 heads); paired difference +0.0541, 4 heads better on 1/3 seeds, p = 0.28. Median over stars: paired difference +0.0070, better on 0/3 seeds, p = 0.18.

No difference is significant at p < 0.05, so more heads give no demonstrated benefit and the final model uses 1 head; the layer supports any head count (`num_heads` in `configs/pinn_training.json`).

![Figure 4.8](figures/fig4_08_attention_heads.png)

Figure 4.8 - Loss per seed for each head count on the random split (left) and held out stars, mean over stars (right); grey lines join runs with the same seed.

Table 4.12 - Random-split test loss per seed (`tables/t4_14_attention_heads.csv`)

| seed | test_loss_1_head | test_loss_4_heads |
| :--- | ---: | ---: |
| 0 | 0.01205 | 0.01474 |
| 1 | 0.02697 | 0.01252 |
| 2 | 0.01357 | 0.01153 |

Table 4.13 - Held-out loss per star, mean and sd over 3 seeds (`tables/t4_14b_attention_heads_held_out.csv`)

| held_out_initial_mass_msun | held_out_snapshots | held_out_loss_mean_1_head | held_out_loss_sd_1_head | held_out_loss_mean_4_heads | held_out_loss_sd_4_heads |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0.8 | 9 | 1.34801 | 0.16149 | 1.42123 | 0.15248 |
| 1 | 8 | 0.35009 | 0.25538 | 0.64379 | 0.35445 |
| 1.2 | 288 | 0.12058 | 0.07259 | 0.09280 | 0.02446 |
| 1.5 | 292 | 0.00984 | 0.00090 | 0.01267 | 0.00561 |
| 1.8 | 244 | 0.01287 | 0.00152 | 0.01065 | 0.00463 |
| 2 | 225 | 0.00971 | 0.00079 | 0.01360 | 0.00092 |
| 3 | 194 | 0.01737 | 0.00609 | 0.01556 | 0.00031 |
| 4 | 173 | 0.02952 | 0.01533 | 0.03817 | 0.00532 |
| 5 | 172 | 0.10087 | 0.10306 | 0.23759 | 0.30563 |

## 4.5 External validation

Following Chapter 3, the computed results were compared with the Standard Solar Model and with asteroseismic benchmark stars using `stellar_analyzer.core.external_validation` (Table 4.14).

* **Model S** vs the 1.0 Msun MESA-Web snapshot at 4.60 Gyr: delta_n = -0.013 (n_global 3.08 vs 3.10 for Model S with the same fitter); density-profile RMS 2.9%; PSI = 0.987; central-pressure error 2.2%; consistency threshold 0.25, result **consistent**. The reference is the full 2482-row Model S table, and Model S is fitted on the same kind of grid as the MESA star (500 points uniform in r/R (matches the computed profile)). Fitted on its own native grid instead, Model S gives n = 1.27; the n_global of a profile depends on its radial sampling (Section 4.1.3), so only matched-grid values are compared. An earlier version fitted Model S on a sparse 34-row subset at its native sampling and reported a spurious delta_n of about +0.6.
* **Kepler LEGACY** (Silva Aguirre et al. 2017): 2 of 4 benchmark stars consistent; mean |fractional mass offset| 5.7%, mean combined mass/age RMS 9.8%. The catalogue has no internal profiles, so this is a fundamental-parameter check (mass, age) against the nearest-mass track (1.5 Msun) at the nearest age, limited by the coarse age sampling of that track.
* **PSI status:** operational definition, not from a cited formula: PSI = 1 / (1 + RMS of log10(predicted/reference)) for Model S, and 1 / (1 + RMS of the fractional mass/age offsets) for Kepler LEGACY. Chapter 3 names PSI but gives no formula; replace this if the thesis adopts a sourced definition.

![Figure 4.9](figures/fig4_09_model_s_density.png)

Figure 4.9 - Density profile of the solar-age MESA-Web model and Model S.

Table 4.14 - External validation (`tables/t4_15_external_validation.csv`)

| benchmark_id | computed_track | computed_profile_number | computed_age_gyr | delta_n | rms | psi | central_value_error | consistent |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model S | MESA-Web_Job_03242664908 | 8 | 4.60 | -0.013 | 0.029 | 0.987 | 0.022 | True |
| KIC 2837475 | MESA-Web_Job_08042672992 | 9 | 1.42 | 0.056 | 0.086 | 0.921 | -0.108 | False |
| KIC 9206432 | MESA-Web_Job_08042672992 | 9 | 1.42 | 0.006 | 0.072 | 0.933 | -0.102 | True |
| KIC 11081729 | MESA-Web_Job_08042672992 | 10 | 2.20 | 0.087 | 0.091 | 0.916 | 0.096 | True |
| KIC 11253226 | MESA-Web_Job_08042672992 | 9 | 1.42 | 0.079 | 0.142 | 0.876 | -0.185 | False |

For Kepler rows, delta_n is the fractional mass offset and central_value_error the fractional age offset.

## 4.6 Summary against the objectives

| Objective | Result |
| :--- | :--- |
| 2.1 Quantify the polytropic deviation | n_global 1.64-8.00 with bootstrap sigma_n ~ 0.033; strong, systematic dependence on evolutionary stage and mass; no single n fits a star (local and piecewise indices). |
| 2.2 Identify the physical drivers | Radiation pressure (44%) and convection (33%) dominate on average: convection before the main sequence, nuclear concentration on it, radiation pressure after it (growing with mass); composition gradient is negligible. Anomaly screen: 17.8% anomalous, all evolved giants outside the drivers' validity. |
| 2.3 Computational package | CLI + evidence package; PINN test loss 0.00818 (random split); on 5 of 9 unseen stars the held-out loss is above the random-split loss (LOTO, 3 seeds). |

## 4.7 Limitations and open items (state these in the thesis)

1. **Sample scope.** 9 MESA-Web stars, 0.8-5 Msun, Z = 0.02 only; not 0.1-10 Msun and not the >50,000-model MIST/BaSTI grid described in Chapter 1. The scope statement must be narrowed to match.
2. **Fitter bound.** 5 evolved snapshots hit n_global = 8 (unconstrained).
3. **Piecewise vs global chi^2.** The reported chi^2 values are on different quantities; the like-for-like F-test (Section 4.1.3) favours the three-zone fit for 71 of 73 snapshots.
4. **Radial grid.** The MESA inputs are in hydrostatic balance (73/73), but the 500-point uniform grid under-resolves the cores of evolved stars, and n_global changes with the sampling (Tables 4.4b, 4.4c). No grid is preferred: for evolved stars a single Lane-Emden index does not describe both core and envelope, so a grid uniform in mass or log r would give different, not better, values. The uniform-r grid is kept and the dependence is reported as a robustness check rather than corrected.
5. **Anomalies** are all evolved giants where the driver model over-predicts the deviation; no candidate with unexplained physics was found in this sample. 5 of 13 are anomalous on every radial grid, with n_global at or near the n = 8 bound on every grid (lowest 7.04); the rest depend on the grid (Table 4.10b).
6. **PINN generalisation** to an unseen star is worse than the random-split test loss suggests for 5 of 9 stars (Section 4.4.2); under-sampled stars (0.8 Msun: 9; 1 Msun: 8 snapshots) give noisy estimates; these stars also have a training loss above the median star when their snapshots are in training.
7. **PSI** is an operational definition, not a formula from the literature.
8. **Model S comparison** covers one solar-age snapshot; delta_n = -0.013 on matched grids, but the absolute n_global of both depends on the radial grid (Section 4.1.3).
9. **PostgreSQL storage** is implemented and unit-tested, but its integration tests have not yet run against a live database.

## Files in this folder

* `tables/` - every table above as CSV.
* `figures/` - every figure above (300 dpi PNG); `pkg_*` figures come from the evidence package.
* `source_data/` - copies of the evidence files the numbers are read from (see `source_data/INDEX.md`).

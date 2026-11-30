# Driver-vs-Global-Residual Correlation

Pearson correlation between each of the five `delta_n_i` drivers and `delta_global` (the anomaly score), across all evidence stars. This is the analysis that actually tests the paper's hypothesis: that the five physical mechanisms account for observed deviations from the ideal n=1.5 polytrope, rather than leaving unexplained residual.

**Sample-size caveat**: computed over the current bundled evidence (1 MESA-Web track, 8 snapshots). Correlation coefficients on n=8 are noisy point estimates, not a statistically powered test — read as proof-of-concept, not the full 50,000-model-scope analysis in Chapter 1.

Source data: `02_part2_physical_deviations/deviation_summary.csv` joined with `03_part3_global_comparison/global_residuals.csv` on `star_id`.

Method reference: Chapter 3, Part 2, pages 24-35 (deviation drivers); Part 3, pages 36-37 (global residual).

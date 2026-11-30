# Internal Consistency / External Validation

Left: global polytropic index `n_global` vs. the radial mean of the local index `n_local(r)`, checked against the ideal n=1.5 polytrope line. Right: chi-squared goodness of fit for the single global index vs. the piecewise (equality-constrained) fit, log scale.

**Honest scope note**: this validation is internal (global vs. local vs. piecewise fits on the same MESA-Web track) plus a comparison to the ideal n=1.5 polytrope baseline. No independent Standard Solar Model or asteroseismology dataset is bundled in this evidence package yet (see `stellar_analyzer/core/data_loader.py` — external reference loaders are not implemented). Treat this as proof-of-concept internal validation, not the full external cross-check described in the methodology.

Source data: `01_part1_polytropic_indices/internal_consistency.csv`.

Method reference: Chapter 3, Part 1, pages 20-23 (fit comparison and validation).

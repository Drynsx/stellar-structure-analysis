# Local n(r) Error Propagation

Shows `n_local(r)` per star with a shaded band of +/- 1 sigma, propagated from a 1% assumed relative uncertainty on pressure and density through the local-index fit via finite differences (`stellar_analyzer.core.uncertainty.propagate_local_n_error`).

Source data: `01_part1_polytropic_indices/local_n_error_propagation.csv` (50-point radial subsample per star; full-resolution 500-point sigma is available from the same core function but not exported here for cost).

Method reference: Chapter 3, Part 1, pages 22-23 (bootstrap and propagated uncertainty).

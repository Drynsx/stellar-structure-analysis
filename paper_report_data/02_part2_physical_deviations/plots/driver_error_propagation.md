# Physical Driver Error Propagation

Bar height is each driver's `delta_n` value evaluated at the profile center point (index 0); error bars are the propagated 1-sigma uncertainty under a 1% assumed relative uncertainty on that driver's physical inputs, computed by finite-difference quadrature (`stellar_analyzer.core.uncertainty.propagate_delta_n_{rad,mu,conv,deg,nuc}_error`). Y-axis is symlog because driver magnitudes span several orders (e.g. composition-gradient ~1e-9 vs convective ~1).

Source data: `02_part2_physical_deviations/driver_error_propagation.csv`.

Method reference: Chapter 3, Part 1, pages 22-23 (bootstrap and propagated uncertainty); Part 2, pages 24-35 (per-driver deviation definitions).

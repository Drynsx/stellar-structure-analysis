# delta_global Distribution and Anomaly Screening

`delta_global` per star vs. the +/-5 anomaly threshold (`stellar_analyzer/core/deviation_drivers.py::ANOMALY_THRESHOLD`). Current evidence: 62 Normal, 13 flagged as anomalous, out of the bundled sample.

**Three interpretation cases** (Chapter 3, Part 3):
1. `|delta_global| <= threshold` and drivers explain most of the observed deviation -> Normal, structure fully accounted for by known physics.
2. `|delta_global| <= threshold` but one driver dominates the explained deviation (e.g. convective surface layer) -> Normal, attributed to that specific mechanism (see `diagnostic_reason` in `anomaly_screening.csv`).
3. `|delta_global| > threshold` -> Anomalous, deviation not accounted for by the five known drivers; candidate for further investigation (unresolved physics, data/reduction error, or a genuinely unusual star).

**Honest scope note**: all bundled snapshots currently fall under cases 1-2 (Normal) because the evidence package covers 1 MESA-Web track / 8 snapshots, not the full 50,000-model scope described in Chapter 1. No anomalous (case 3) example is yet present in this proof-of-concept package.

Source data: `03_part3_global_comparison/global_residuals.csv`, `anomaly_screening.csv`.

Method reference: Chapter 3, Part 3, pages 36-38 (anomaly screening and interpretation).

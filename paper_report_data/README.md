# Paper Report Data

This directory is generated from the bundled MESA-Web tracks by:

```powershell
.venv\Scripts\python.exe scripts\build_paper_report_data.py
```

The numbered folders follow all of Chapter 3 on PDF pages 18-42 of the provided
research-paper reference. `METHOD_TRACEABILITY.csv` maps each method to its
evidence, and `MANIFEST.csv` records file sizes and SHA-256 checksums.

Important interpretation notes:

- The validation summary reports the actual number of tracks and profiles. It
  never substitutes evolutionary tables or synthetic profiles for MESA radial data.
- The PINN checkpoint metrics in `machine_learning/training_readiness.json` are read from the
  saved checkpoint (train/validation/test = 1126/241/241 snapshots); nothing is re-derived or synthesized.
- Hydrostatic failures are retained as findings rather than silently removed.
- Snapshots older than 14 Gyr (white-dwarf cooling phases of low-mass tracks)
  are excluded, matching the pipeline's age validation.
- Radiation uncertainty uses a recorded 1% input-error assumption. Seeded
  bootstrap summaries record completion and successful-fit rates per profile.

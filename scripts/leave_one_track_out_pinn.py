"""Leave-one-track-out validation of the PINN (held-out star per fold).

Example (all stars, thesis training config, CUDA if available):

    .venv\\Scripts\\python.exe scripts\\leave_one_track_out_pinn.py

Writes ``outputs/leave_one_track_out/results.json`` and ``summary.md``. Per-fold
checkpoints (``*.pt``) are written next to them and are gitignored.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellar_analyzer.ml.pinn_model import TrainingConfig  # noqa: E402
from stellar_analyzer.ml.track_holdout import run_leave_one_track_out, write_summary  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "processed" / "pinn_dataset.npz")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "pinn_training.json")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "raw" / "mesa_web_jobs_manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "leave_one_track_out")
    parser.add_argument("--held-out", type=float, action="append", default=None, metavar="MASS_MSUN",
                        help="initial mass of a star to hold out (repeatable; default: every star)")
    parser.add_argument("--epochs", type=int, default=None, help="override the config's epoch limit")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    allowed = {field.name for field in fields(TrainingConfig)}
    config = TrainingConfig(**{k: v for k, v in json.loads(args.config.read_text(encoding="utf-8")).items() if k in allowed})
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.device is not None:
        config.device = args.device

    results = run_leave_one_track_out(args.data, args.output_dir, config, args.held_out, args.manifest)
    try:
        results["dataset"] = Path(args.data).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        pass
    write_summary(results, args.output_dir)
    print((args.output_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

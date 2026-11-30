"""Compare additive attention with 1 vs N heads over several seeds.

Usage:
    .venv\\Scripts\\python.exe scripts\\compare_attention_heads.py --heads 1 4 --seeds 0 1 2 3 4

Writes ``outputs/attention_heads_comparison/results.json`` and ``summary.md``.
Only report a head count in the paper if it beats 1 head across seeds.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from stellar_analyzer.ml.pinn_model import TrainingConfig, load_training_dataset, train_pinn

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "pinn_dataset.npz")
    parser.add_argument("--heads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "attention_heads_comparison")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    args = parser.parse_args()

    dataset = load_training_dataset(args.data)
    runs = []
    with tempfile.TemporaryDirectory() as scratch:
        for heads in args.heads:
            for seed in args.seeds:
                config = TrainingConfig(epochs=args.epochs, num_heads=heads, seed=seed, device=args.device,
                                        output_path=str(Path(scratch) / f"h{heads}_s{seed}.pt"))
                metrics = train_pinn(dataset, config)
                runs.append({"num_heads": heads, "seed": seed,
                             "best_validation_loss": metrics["best_validation_loss"],
                             "test_loss": metrics["test_loss"], "epochs_ran": metrics["epochs_ran"]})
                print(f"heads={heads} seed={seed} val={metrics['best_validation_loss']:.5f} "
                      f"test={metrics['test_loss']:.5f}", flush=True)

    summary = {}
    for heads in args.heads:
        subset = [run for run in runs if run["num_heads"] == heads]
        for key in ("best_validation_loss", "test_loss"):
            values = np.array([run[key] for run in subset])
            summary.setdefault(str(heads), {})[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))
                                                       if len(values) > 1 else 0.0}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(
        {"dataset": str(args.data.relative_to(ROOT)) if args.data.is_relative_to(ROOT) else str(args.data),
         "epochs": args.epochs, "seeds": args.seeds, "runs": runs, "summary": summary}, indent=2), encoding="utf-8")
    lines = ["| heads | val loss (mean ± sd) | test loss (mean ± sd) |", "|---|---|---|"]
    for heads, stats in summary.items():
        v, t = stats["best_validation_loss"], stats["test_loss"]
        lines.append(f"| {heads} | {v['mean']:.5f} ± {v['std']:.5f} | {t['mean']:.5f} ± {t['std']:.5f} |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Compare additive attention with 1 vs N heads over several seeds.

Usage:
    .venv\\Scripts\\python.exe scripts\\compare_attention_heads.py --heads 1 4 --seeds 0 1 2 3 4

Every run uses configs/pinn_training.json (the thesis training protocol) with
only ``num_heads`` and ``seed`` changed. Runs with the same seed share the same
random 70/15/15 split, so head counts are compared pairwise per seed.

Writes ``outputs/attention_heads_comparison/results.json`` and ``summary.md``.
Only report a head count in the paper if it beats 1 head across seeds.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import fields
from pathlib import Path

import numpy as np
from scipy import stats

from stellar_analyzer.ml.pinn_model import TrainingConfig, load_training_dataset, train_pinn

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "pinn_dataset.npz")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "pinn_training.json")
    parser.add_argument("--heads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=None, help="override the config's epoch limit")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "attention_heads_comparison")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()

    allowed = {field.name for field in fields(TrainingConfig)}
    base = {k: v for k, v in json.loads(args.config.read_text(encoding="utf-8")).items() if k in allowed}
    if args.epochs is not None:
        base["epochs"] = args.epochs
    base["device"] = args.device

    dataset = load_training_dataset(args.data)
    runs = []
    with tempfile.TemporaryDirectory() as scratch:
        for heads in args.heads:
            for seed in args.seeds:
                config = TrainingConfig(**{**base, "num_heads": heads, "seed": seed,
                                           "output_path": str(Path(scratch) / f"h{heads}_s{seed}.pt")})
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

    reference = args.heads[0]
    paired = {}
    for heads in args.heads[1:]:
        ref = {run["seed"]: run["test_loss"] for run in runs if run["num_heads"] == reference}
        alt = {run["seed"]: run["test_loss"] for run in runs if run["num_heads"] == heads}
        seeds = sorted(set(ref) & set(alt))
        diff = np.array([alt[s] - ref[s] for s in seeds])
        test = stats.ttest_rel([alt[s] for s in seeds], [ref[s] for s in seeds]) if len(seeds) > 1 else None
        paired[f"{heads}_vs_{reference}"] = {
            "seeds": seeds,
            "mean_test_loss_difference": float(diff.mean()),
            "seeds_where_more_heads_is_better": int(np.sum(diff < 0)),
            "paired_t_p_value": None if test is None else float(test.pvalue),
        }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(
        {"dataset": str(args.data.relative_to(ROOT)).replace("\\", "/") if args.data.is_relative_to(ROOT) else str(args.data),
         "training_config": {k: v for k, v in base.items() if k != "output_path"},
         "split": "random per-snapshot 70/15/15, seeded; same seed = same split across head counts",
         "seeds": args.seeds, "runs": runs, "summary": summary, "paired_comparison": paired}, indent=2),
        encoding="utf-8")
    lines = [f"Config: `{args.config.name}` (epochs {base.get('epochs')}), seeds {args.seeds}.", "",
             "| heads | val loss (mean ± sd) | test loss (mean ± sd) |", "|---|---|---|"]
    for heads, values in summary.items():
        v, t = values["best_validation_loss"], values["test_loss"]
        lines.append(f"| {heads} | {v['mean']:.5f} ± {v['std']:.5f} | {t['mean']:.5f} ± {t['std']:.5f} |")
    lines.append("")
    for name, result in paired.items():
        p = result["paired_t_p_value"]
        lines.append(
            f"Paired by seed ({name.replace('_', ' ')} heads): mean test-loss difference "
            f"{result['mean_test_loss_difference']:+.5f}; more heads better on "
            f"{result['seeds_where_more_heads_is_better']}/{len(result['seeds'])} seeds; "
            f"paired t-test p = {'n/a' if p is None else f'{p:.3f}'}."
        )
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

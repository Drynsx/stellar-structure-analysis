"""Compare additive attention with 1 vs N heads over several seeds.

Usage:
    .venv\\Scripts\\python.exe scripts\\compare_attention_heads.py --heads 1 4 --seeds 0 1 2 \\
        --leave-one-track-out --out outputs\\attention_heads_comparison_dedup_12track

Every run uses configs/pinn_training.json (the thesis training protocol) with
only ``num_heads`` and ``seed`` changed. Runs with the same seed share the same
split, so head counts are compared pairwise per seed.

Two evaluations:
  (a) random per-snapshot 70/15/15 split. Snapshots of every star are in both
      train and test, so this test loss is optimistic (interpolation only).
  (b) with ``--leave-one-track-out``: every star (initial mass) is held out in
      turn, as in stellar_analyzer.ml.track_holdout; early stopping uses 15% of
      the training stars' snapshots, drawn with the run's seed.

Writes ``results.json`` and ``summary.md`` to ``--out``. The script refuses a
dataset in which any snapshot appears twice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stellar_analyzer.ml.pinn_model import TrainingConfig, load_training_dataset, train_pinn  # noqa: E402
from stellar_analyzer.ml.track_holdout import (  # noqa: E402
    DEFAULT_MANIFEST, holdout_split, read_job_masses, star_groups,
)


def _mean_sd(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "n": int(len(values))}


def _paired(ref: dict, alt: dict) -> dict:
    keys = sorted(set(ref) & set(alt))
    diff = np.array([alt[k] - ref[k] for k in keys])
    test = stats.ttest_rel([alt[k] for k in keys], [ref[k] for k in keys]) if len(keys) > 1 else None
    return {"seeds": keys, "mean_difference": float(diff.mean()), "sd_of_difference":
            float(diff.std(ddof=1)) if len(keys) > 1 else 0.0,
            "seeds_where_more_heads_is_better": int(np.sum(diff < 0)),
            "paired_t_p_value": None if test is None else float(test.pvalue)}


def check_no_duplicate_snapshots(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        rows = np.concatenate([data["features"].reshape(len(data["features"]), -1),
                               data["profiles"].reshape(len(data["profiles"]), -1)], axis=1)
        pairs = list(zip(data["job_index"].tolist(), data["profile_number"].tolist()))
    distinct_rows = len({hashlib.sha256(row.tobytes()).digest() for row in rows})
    if distinct_rows != len(rows) or len(set(pairs)) != len(pairs):
        raise SystemExit(f"{path}: {len(rows) - distinct_rows} duplicate snapshot rows; rebuild the dataset first")
    return {"samples": len(rows), "duplicate_snapshot_rows": 0, "duplicate_job_profile_pairs": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "pinn_dataset.npz")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "pinn_training.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / DEFAULT_MANIFEST)
    parser.add_argument("--heads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--leave-one-track-out", action="store_true", help="also run evaluation (b)")
    parser.add_argument("--held-out", type=float, nargs="+", default=None, help="stars to hold out (default all)")
    parser.add_argument("--epochs", type=int, default=None, help="override the config's epoch limit")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "attention_heads_comparison_dedup_12track")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # summary uses "±"; Windows consoles default to cp1252

    dataset_check = check_no_duplicate_snapshots(args.data)
    allowed = {field.name for field in fields(TrainingConfig)}
    base = {k: v for k, v in json.loads(args.config.read_text(encoding="utf-8")).items() if k in allowed}
    if args.epochs is not None:
        base["epochs"] = args.epochs
    base["device"] = args.device

    dataset = load_training_dataset(args.data)
    groups = star_groups(args.data, read_job_masses(args.manifest)) if args.leave_one_track_out else {}
    masses = list(groups) if args.held_out is None else [float(m) for m in args.held_out]
    # Each finished training is appended to runs.jsonl, so an interrupted run
    # resumes where it stopped. Records from another dataset or config are refused.
    args.out.mkdir(parents=True, exist_ok=True)
    dataset_sha = hashlib.sha256(args.data.read_bytes()).hexdigest()
    fingerprint = {"dataset_sha256": dataset_sha, "training_config": base}
    log_path = args.out / "runs.jsonl"
    done: dict[tuple, dict] = {}
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.pop("fingerprint") != fingerprint:
                raise SystemExit(f"{log_path} was written for another dataset or config; use a new --out")
            done[(record["kind"], record["num_heads"], record["seed"],
                  record.get("held_out_initial_mass_msun"))] = record
        print(f"resuming: {len(done)} finished runs in {log_path}", flush=True)

    def record_run(record: dict) -> dict:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({**record, "fingerprint": fingerprint}) + "\n")
        return record

    random_runs, holdout_runs = [], []
    started = time.time()
    with tempfile.TemporaryDirectory() as scratch:
        for heads in args.heads:
            for seed in args.seeds:
                config = TrainingConfig(**{**base, "num_heads": heads, "seed": seed,
                                           "output_path": str(Path(scratch) / f"h{heads}_s{seed}.pt")})
                run = done.get(("random", heads, seed, None))
                if run is None:
                    t0 = time.time()
                    metrics = train_pinn(dataset, config)
                    run = record_run({"kind": "random", "num_heads": heads, "seed": seed,
                                      "best_validation_loss": metrics["best_validation_loss"],
                                      "test_loss": metrics["test_loss"], "epochs_ran": metrics["epochs_ran"],
                                      "seconds": round(time.time() - t0, 1)})
                    print(f"[random] heads={heads} seed={seed} val={run['best_validation_loss']:.5f} "
                          f"test={run['test_loss']:.5f} ({run['seconds']:.0f}s)", flush=True)
                random_runs.append({k: v for k, v in run.items() if k != "kind"})
                for mass in masses:
                    run = done.get(("holdout", heads, seed, mass))
                    if run is None:
                        train_idx, val_idx, test_idx = holdout_split(groups, mass, 0.15, seed)
                        config.output_path = str(Path(scratch) / f"h{heads}_s{seed}_m{mass:g}.pt")
                        t0 = time.time()
                        fold = train_pinn(dataset, config, split_indices=(train_idx, val_idx, test_idx))
                        run = record_run({"kind": "holdout", "num_heads": heads, "seed": seed,
                                          "held_out_initial_mass_msun": mass, "held_out_snapshots": len(test_idx),
                                          "best_validation_loss": fold["best_validation_loss"],
                                          "held_out_loss": fold["test_loss"], "epochs_ran": fold["epochs_ran"],
                                          "seconds": round(time.time() - t0, 1)})
                        print(f"[holdout] heads={heads} seed={seed} star={mass:g} Msun "
                              f"loss={run['held_out_loss']:.5f} ({run['seconds']:.0f}s)", flush=True)
                    holdout_runs.append({k: v for k, v in run.items() if k != "kind"})

    reference = args.heads[0]
    random_summary = {str(h): {key: _mean_sd([r[key] for r in random_runs if r["num_heads"] == h])
                               for key in ("best_validation_loss", "test_loss")} for h in args.heads}
    random_paired = {f"{h}_vs_{reference}": {
        key: _paired({r["seed"]: r[key] for r in random_runs if r["num_heads"] == reference},
                     {r["seed"]: r[key] for r in random_runs if r["num_heads"] == h})
        for key in ("best_validation_loss", "test_loss")} for h in args.heads[1:]}

    holdout_summary, holdout_paired = {}, {}
    if holdout_runs:
        for h in args.heads:
            per_star = {f"{m:g}": _mean_sd([r["held_out_loss"] for r in holdout_runs
                                            if r["num_heads"] == h and r["held_out_initial_mass_msun"] == m])
                        for m in masses}
            per_seed_mean = {s: float(np.mean([r["held_out_loss"] for r in holdout_runs
                                               if r["num_heads"] == h and r["seed"] == s])) for s in args.seeds}
            per_seed_median = {s: float(np.median([r["held_out_loss"] for r in holdout_runs
                                                   if r["num_heads"] == h and r["seed"] == s])) for s in args.seeds}
            holdout_summary[str(h)] = {"per_star": per_star,
                                       "mean_over_stars": _mean_sd(list(per_seed_mean.values())),
                                       "median_over_stars": _mean_sd(list(per_seed_median.values())),
                                       "_per_seed_mean": per_seed_mean, "_per_seed_median": per_seed_median}
        for h in args.heads[1:]:
            ref, alt = holdout_summary[str(reference)], holdout_summary[str(h)]
            holdout_paired[f"{h}_vs_{reference}"] = {
                "mean_over_stars": _paired(ref["_per_seed_mean"], alt["_per_seed_mean"]),
                "median_over_stars": _paired(ref["_per_seed_median"], alt["_per_seed_median"]),
                "per_star": {f"{m:g}": _paired(
                    {r["seed"]: r["held_out_loss"] for r in holdout_runs
                     if r["num_heads"] == reference and r["held_out_initial_mass_msun"] == m},
                    {r["seed"]: r["held_out_loss"] for r in holdout_runs
                     if r["num_heads"] == h and r["held_out_initial_mass_msun"] == m}) for m in masses},
            }
        for values in holdout_summary.values():
            values["per_seed_mean_over_stars"] = {str(k): v for k, v in values.pop("_per_seed_mean").items()}
            values["per_seed_median_over_stars"] = {str(k): v for k, v in values.pop("_per_seed_median").items()}

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    data_label = (args.data.resolve().relative_to(ROOT).as_posix() if args.data.resolve().is_relative_to(ROOT)
                  else str(args.data))
    results = {
        "dataset": data_label,
        "dataset_sha256": dataset_sha,
        "dataset_check": dataset_check,
        "stars": {f"{m:g}": len(idx) for m, idx in groups.items()},
        "git_commit": commit,
        "training_config": {k: v for k, v in base.items() if k != "output_path"},
        "heads": args.heads, "seeds": args.seeds,
        "training_seconds_total": round(sum(r["seconds"] for r in random_runs + holdout_runs), 1),
        "wall_clock_seconds_this_invocation": round(time.time() - started, 1),
        "random_split": {
            "note": "random per-snapshot 70/15/15, seeded; same seed = same split across head counts. "
                    "Every star is in train and test, so this test loss is optimistic.",
            "runs": random_runs, "summary": random_summary, "paired_comparison": random_paired},
        "leave_one_track_out": None if not holdout_runs else {
            "note": "one star (initial mass) held out per fold; early stopping on 15% of the training stars' "
                    "snapshots, drawn with the run's seed; same seed = same split across head counts",
            "held_out_masses": masses, "runs": holdout_runs, "summary": holdout_summary,
            "paired_comparison": holdout_paired},
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    def fmt(v):
        return f"{v['mean']:.5f} ± {v['std']:.5f}"

    lines = [f"Dataset `{data_label}` ({dataset_check['samples']} snapshots, no duplicates); config "
             f"`{args.config.name}` (epochs {base.get('epochs')}); seeds {args.seeds}; commit `{commit}`.", "",
             "## (a) Random per-snapshot split (optimistic: shares stars with training)", "",
             "| heads | seeds | val loss (mean ± sd) | test loss (mean ± sd) |", "|---|---|---|---|"]
    for h, v in random_summary.items():
        lines.append(f"| {h} | {v['test_loss']['n']} | {fmt(v['best_validation_loss'])} | {fmt(v['test_loss'])} |")
    for name, result in random_paired.items():
        t = result["test_loss"]
        p = t["paired_t_p_value"]
        lines += ["", f"Paired by seed ({name.replace('_', ' ')} heads), test loss: mean difference "
                      f"{t['mean_difference']:+.5f} (sd {t['sd_of_difference']:.5f}); more heads better on "
                      f"{t['seeds_where_more_heads_is_better']}/{len(t['seeds'])} seeds; paired t-test p = "
                      f"{'n/a' if p is None else f'{p:.3f}'}."]
    if holdout_runs:
        lines += ["", "## (b) Leave-one-track-out (held-out loss, mean ± sd over seeds)", "",
                  "| held-out star | snapshots | " + " | ".join(f"{h} head(s)" for h in args.heads) + " |",
                  "|---|---|" + "---|" * len(args.heads)]
        for m in masses:
            n = next(r["held_out_snapshots"] for r in holdout_runs if r["held_out_initial_mass_msun"] == m)
            lines.append(f"| {m:g} Msun | {n} | " + " | ".join(
                fmt(holdout_summary[str(h)]["per_star"][f"{m:g}"]) for h in args.heads) + " |")
        lines.append("| mean over stars | | " + " | ".join(
            fmt(holdout_summary[str(h)]["mean_over_stars"]) for h in args.heads) + " |")
        lines.append("| median over stars | | " + " | ".join(
            fmt(holdout_summary[str(h)]["median_over_stars"]) for h in args.heads) + " |")
        for name, result in holdout_paired.items():
            for key in ("mean_over_stars", "median_over_stars"):
                t = result[key]
                p = t["paired_t_p_value"]
                lines += ["", f"Paired by seed ({name.replace('_', ' ')} heads), held-out loss {key.replace('_', ' ')}:"
                              f" mean difference {t['mean_difference']:+.5f} (sd {t['sd_of_difference']:.5f}); more "
                              f"heads better on {t['seeds_where_more_heads_is_better']}/{len(t['seeds'])} seeds; "
                              f"paired t-test p = {'n/a' if p is None else f'{p:.3f}'}."]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

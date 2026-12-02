"""Multi-seed leave-one-track-out (LOTO) validation of the final PINN configuration.

Usage:
    .venv\\Scripts\\python.exe -u scripts\\loto_validation.py --seeds 0 1 2

The model is trained with configs/pinn_training.json unchanged (its own
``num_heads``); only the split changes. For every seed it trains:

* one model on the standard random per-snapshot 70/15/15 split (snapshots of
  every star are in train and test, so this test loss is optimistic), and
* one model per held-out star (grouped by initial mass). The held-out star has
  no snapshot in train or validation (``holdout_split`` raises otherwise), and
  early stopping / best-epoch selection uses 15% of the training stars only.

Every evaluation reports the data part (MSE(delta_n) + MSE(profiles), the
``test_loss`` of ``train_pinn``) and the physics part (Lane-Emden residual)
separately, plus the training objective data + lambda_physics * physics.

Each finished training is appended to ``runs.jsonl`` in ``--out``; rerunning the
same command resumes. Writes ``stars.json`` (held-out stars and their roles,
before any training), ``results.json``, ``per_star.csv`` and ``summary.md``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import fields
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stellar_analyzer.ml.pinn_model import (  # noqa: E402
    TrainingConfig, _split_dataset, evaluate_loss_components, load_pinn_weights, load_training_dataset, train_pinn,
)
from stellar_analyzer.ml.track_holdout import (  # noqa: E402
    DEFAULT_MANIFEST, check_no_duplicate_snapshots, holdout_split, read_job_masses, star_groups,
)

# The 1.0 Msun job tracked in git: the original proof-of-concept track.
PROOF_OF_CONCEPT_JOB = "MESA-Web_Job_03242664908"
# A star is flagged "small set" when it has fewer snapshots than this fraction
# of the median star; its held-out loss is a noisy single-star estimate.
SMALL_STAR_FRACTION = 0.1
VALIDATION_FRACTION = 0.15
COMPONENTS = ("data_loss", "physics_residual", "total_loss", "delta_n_mse", "profile_mse")


def star_roles(groups: dict[float, list[int]], dataset_path: Path, job_masses: dict[str, float]) -> dict:
    """Why each star is held out, derived from the data (no typed masses)."""

    masses = sorted(groups)
    gaps = {(lo, hi): hi - lo for lo, hi in zip(masses, masses[1:])}
    largest = max(gaps.values())
    gap_stars = {m for (lo, hi), gap in gaps.items() if np.isclose(gap, largest) for m in (lo, hi)}
    median = float(np.median([len(idx) for idx in groups.values()]))
    with np.load(dataset_path, allow_pickle=False) as data:
        source_jobs = [Path(p).name for p in json.loads(str(data["metadata"]))["source_jobs"]]
    proof = job_masses.get(PROOF_OF_CONCEPT_JOB) if PROOF_OF_CONCEPT_JOB in source_jobs else None
    roles = {}
    for mass in masses:
        reasons = []
        if mass == masses[0]:
            reasons.append("lowest mass: extrapolation below the trained mass range")
        elif mass == masses[-1]:
            reasons.append("highest mass: extrapolation above the trained mass range")
        else:
            reasons.append("interior star: interpolation inside the trained mass range")
        if mass in gap_stars:
            reasons.append(f"next to the largest neighbouring-mass gap ({largest:g} Msun)")
        if proof is not None and mass == proof:
            reasons.append(f"original proof-of-concept star ({PROOF_OF_CONCEPT_JOB})")
        if len(groups[mass]) < SMALL_STAR_FRACTION * median:
            reasons.append(f"small set ({len(groups[mass])} snapshots vs median {median:g}): noisy estimate")
        roles[f"{mass:g}"] = {
            "initial_mass_msun": mass, "snapshots": len(groups[mass]),
            "position": "extrapolation" if mass in (masses[0], masses[-1]) else "interpolation",
            "reasons": reasons,
        }
    largest_gaps = [f"{lo:g}-{hi:g}" for (lo, hi), gap in gaps.items() if np.isclose(gap, largest)]
    return {"stars": roles, "largest_gap_msun": largest, "largest_gap_pairs": largest_gaps,
            "median_snapshots_per_star": median, "small_star_fraction": SMALL_STAR_FRACTION}


def _stats(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "n": int(len(values))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "pinn_dataset.npz")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "pinn_training.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / DEFAULT_MANIFEST)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--held-out", type=float, nargs="+", default=None, help="stars to hold out (default all)")
    parser.add_argument("--epochs", type=int, default=None, help="override the epoch limit (smoke tests only)")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "loto_validation")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    import torch

    dataset_check = check_no_duplicate_snapshots(args.data)
    allowed = {field.name for field in fields(TrainingConfig)}
    base = {k: v for k, v in json.loads(args.config.read_text(encoding="utf-8")).items() if k in allowed}
    base.pop("output_path", None)
    if args.epochs is not None:
        base["epochs"] = args.epochs
    if args.device is not None:
        base["device"] = args.device

    job_masses = read_job_masses(args.manifest)
    groups = star_groups(args.data, job_masses)
    masses = list(groups) if args.held_out is None else [float(m) for m in args.held_out]
    roles = star_roles(groups, args.data, job_masses)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stars.json").write_text(json.dumps(roles, indent=2), encoding="utf-8")
    print("Held-out stars:", flush=True)
    for mass in masses:
        role = roles["stars"][f"{mass:g}"]
        print(f"  {mass:g} Msun ({role['snapshots']} snapshots): {'; '.join(role['reasons'])}", flush=True)

    dataset_sha = hashlib.sha256(args.data.read_bytes()).hexdigest()
    fingerprint = {"dataset_sha256": dataset_sha, "training_config": base,
                   "validation_fraction": VALIDATION_FRACTION}
    log_path = args.out / "runs.jsonl"
    done: dict[tuple, dict] = {}
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if record.pop("fingerprint") != fingerprint:
                    raise SystemExit(f"{log_path} was written for another dataset or config; use a new --out")
                done[(record["kind"], record["seed"], record.get("held_out_initial_mass_msun"))] = record
        print(f"resuming: {len(done)} finished runs in {log_path}", flush=True)

    def record_run(record: dict) -> dict:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({**record, "fingerprint": fingerprint}) + "\n")
        return record

    dataset = load_training_dataset(args.data)
    started = time.time()
    runs = []
    with tempfile.TemporaryDirectory() as scratch:
        for seed in args.seeds:
            config = TrainingConfig(**{**base, "seed": seed})
            jobs = [("random", None)] + [("holdout", mass) for mass in masses]
            for kind, mass in jobs:
                run = done.get((kind, seed, mass))
                if run is None:
                    if kind == "random":
                        split = None
                        test_idx = list(_split_dataset(dataset, seed)[2].indices)
                    else:
                        split = holdout_split(groups, mass, VALIDATION_FRACTION, seed)
                        test_idx = split[2]
                    config.output_path = str(Path(scratch) / f"{kind}_s{seed}_{mass}.pt")
                    t0 = time.time()
                    metrics = train_pinn(dataset, config, split_indices=split)
                    seconds = round(time.time() - t0, 1)
                    parts = evaluate_loss_components(load_pinn_weights(config.output_path), dataset, test_idx,
                                                     torch.device(metrics["device"]), config.lambda_physics)
                    run = record_run({
                        "kind": kind, "seed": seed, "held_out_initial_mass_msun": mass,
                        "split_sizes": metrics["split_sizes"], "best_validation_loss": metrics["best_validation_loss"],
                        "test_loss_from_training": metrics["test_loss"], **parts,
                        "epochs_ran": metrics["epochs_ran"], "device": metrics["device"], "seconds": seconds,
                    })
                    label = "random split" if kind == "random" else f"held out {mass:g} Msun"
                    print(f"[seed {seed}] {label}: data {run['data_loss']:.5f} physics {run['physics_residual']:.5f} "
                          f"val {run['best_validation_loss']:.5f} epochs {run['epochs_ran']} ({seconds:.0f}s)",
                          flush=True)
                runs.append(run)

    for run in runs:
        if not all(np.isfinite(run[key]) for key in COMPONENTS + ("best_validation_loss",)):
            print(f"WARNING: non-finite loss in run {run['kind']} seed {run['seed']} "
                  f"{run['held_out_initial_mass_msun']}", flush=True)

    random_runs = {r["seed"]: r for r in runs if r["kind"] == "random"}
    random_summary = {key: _stats([r[key] for r in random_runs.values()])
                      for key in COMPONENTS + ("best_validation_loss",)}
    per_star = {}
    for mass in masses:
        subset = [r for r in runs if r["kind"] == "holdout" and r["held_out_initial_mass_msun"] == mass]
        ratios = [r["data_loss"] / random_runs[r["seed"]]["data_loss"] for r in subset]
        per_star[f"{mass:g}"] = {
            **roles["stars"][f"{mass:g}"],
            **{key: _stats([r[key] for r in subset]) for key in COMPONENTS + ("best_validation_loss",)},
            "data_loss_ratio_to_random_split": _stats(ratios),
            "seeds_worse_than_random_split": int(sum(ratio > 1 for ratio in ratios)),
            "epochs_ran": [r["epochs_ran"] for r in subset],
        }

    def group_mean(position: str | None, seed: int, key: str) -> float:
        values = [r[key] for r in runs if r["kind"] == "holdout" and r["seed"] == seed and
                  (position is None or roles["stars"][f"{r['held_out_initial_mass_msun']:g}"]["position"] == position)]
        return float(np.mean(values)) if values else float("nan")

    groups_summary = {}
    for name, position in (("all_stars", None), ("interpolation_stars", "interpolation"),
                           ("extrapolation_stars", "extrapolation")):
        groups_summary[name] = {key: _stats([group_mean(position, s, key) for s in args.seeds])
                                for key in ("data_loss", "physics_residual")}
        groups_summary[name]["stars"] = [f"{m:g}" for m in masses
                                         if position is None or roles["stars"][f"{m:g}"]["position"] == position]
    groups_summary["all_stars"]["median_data_loss"] = _stats(
        [float(np.median([r["data_loss"] for r in runs if r["kind"] == "holdout" and r["seed"] == s]))
         for s in args.seeds])
    stars_worse = [k for k, v in per_star.items() if v["data_loss"]["mean"] > random_summary["data_loss"]["mean"]]

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    data_label = (args.data.resolve().relative_to(ROOT).as_posix() if args.data.resolve().is_relative_to(ROOT)
                  else str(args.data))
    results = {
        "dataset": data_label, "dataset_sha256": dataset_sha, "dataset_check": dataset_check,
        "git_commit_at_finish": commit, "training_config": base, "seeds": args.seeds,
        "validation_for_early_stopping": f"{VALIDATION_FRACTION:.0%} random snapshots of the training stars",
        "loss_definitions": {
            "data_loss": "MSE(delta_n, sign-log) + MSE(profiles); equals train_pinn test_loss",
            "physics_residual": "Lane-Emden residual (interior) + centre/surface boundary terms",
            "total_loss": "data_loss + lambda_physics * physics_residual (training objective)",
            "evaluation": "float32, no autocast",
        },
        "star_roles": roles,
        "random_split": {"note": "random per-snapshot 70/15/15; every star in train and test (optimistic)",
                         "summary": random_summary},
        "per_star": per_star, "groups": groups_summary,
        "stars_with_mean_held_out_data_loss_above_random_split": stars_worse,
        "runs": runs,
        "training_seconds_total": round(sum(r["seconds"] for r in runs), 1),
        "wall_clock_seconds_this_invocation": round(time.time() - started, 1),
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    with (args.out / "per_star.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["held_out_star_msun", "snapshots", "position", "reasons", "seeds",
                         "data_loss_mean", "data_loss_sd", "physics_residual_mean", "physics_residual_sd",
                         "total_loss_mean", "total_loss_sd", "delta_n_mse_mean", "profile_mse_mean",
                         "ratio_to_random_split_mean", "ratio_to_random_split_sd", "seeds_worse_than_random_split",
                         "epochs_ran"])
        for key, v in per_star.items():
            writer.writerow([key, v["snapshots"], v["position"], "; ".join(v["reasons"]), v["data_loss"]["n"],
                             v["data_loss"]["mean"], v["data_loss"]["std"], v["physics_residual"]["mean"],
                             v["physics_residual"]["std"], v["total_loss"]["mean"], v["total_loss"]["std"],
                             v["delta_n_mse"]["mean"], v["profile_mse"]["mean"],
                             v["data_loss_ratio_to_random_split"]["mean"], v["data_loss_ratio_to_random_split"]["std"],
                             v["seeds_worse_than_random_split"], " ".join(map(str, v["epochs_ran"]))])

    def fmt(v, digits=5):
        return f"{v['mean']:.{digits}f} ± {v['std']:.{digits}f}"

    rs = random_summary
    lines = [
        "# PINN leave-one-track-out validation (multi-seed)", "",
        f"Dataset `{data_label}` ({dataset_check['samples']} snapshots, no duplicates, {len(groups)} stars). "
        f"Config `{args.config.name}` (num_heads {base.get('num_heads')}, epochs {base.get('epochs')}). "
        f"Seeds {args.seeds}. Commit `{commit}`. Values are mean ± sd over seeds.", "",
        "## Standard random per-snapshot split (optimistic: every star is in train and test)", "",
        "| seeds | val loss | test data loss | test physics residual | test total |", "|---|---|---|---|---|",
        f"| {rs['data_loss']['n']} | {fmt(rs['best_validation_loss'])} | {fmt(rs['data_loss'])} | "
        f"{fmt(rs['physics_residual'])} | {fmt(rs['total_loss'])} |", "",
        "## Held-out stars", "",
        "| star | snapshots | position | data loss | physics residual | total | ratio to random split | "
        "seeds worse |", "|---|---|---|---|---|---|---|---|",
    ]
    for key, v in per_star.items():
        lines.append(f"| {key} Msun | {v['snapshots']} | {v['position']} | {fmt(v['data_loss'])} | "
                     f"{fmt(v['physics_residual'])} | {fmt(v['total_loss'])} | "
                     f"{fmt(v['data_loss_ratio_to_random_split'], 2)}x | "
                     f"{v['seeds_worse_than_random_split']}/{v['data_loss']['n']} |")
    g = groups_summary
    lines += [
        "", "## Groups (mean over the group's stars, then mean ± sd over seeds)", "",
        "| group | stars | data loss | physics residual |", "|---|---|---|---|",
    ]
    for name, v in g.items():
        lines.append(f"| {name.replace('_', ' ')} | {', '.join(v['stars'])} | {fmt(v['data_loss'])} | "
                     f"{fmt(v['physics_residual'])} |")
    lines += [
        "", f"Median held-out data loss over stars: {fmt(g['all_stars']['median_data_loss'])}.",
        f"Stars whose mean held-out data loss is above the random-split test data loss "
        f"({rs['data_loss']['mean']:.5f}): {len(stars_worse)} of {len(per_star)} ({', '.join(stars_worse) or 'none'}).",
        "", "## Why each star is held out", "",
    ]
    for key, v in per_star.items():
        lines.append(f"- **{key} Msun** ({v['snapshots']} snapshots): {'; '.join(v['reasons'])}.")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

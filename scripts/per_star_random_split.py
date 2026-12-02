"""Per-star PINN loss on the standard random split, next to the leave-one-track-out loss.

Usage:
    .venv\\Scripts\\python.exe -u scripts\\per_star_random_split.py --seeds 0 1 2

The random per-snapshot 70/15/15 split puts snapshots of every star in training
and test, so its single test loss mixes all stars. This script breaks that loss
down by star (initial mass), for the training, validation and test parts:

* one random-split model per seed, trained exactly as in
  ``scripts/loto_validation.py`` (configs/pinn_training.json, only the seed
  changes); its overall test data loss is checked against the random-split run
  of the same seed in ``outputs/loto_validation/runs.jsonl`` when that exists;
* the saved checkpoint ``models/pinn_checkpoint.pt`` (its own seed), without
  retraining.

For every star and seed it also gives held-out / seen = the leave-one-track-out
data loss of that star (same seed) divided by the star's random-split test loss.
A star that is fitted well when its snapshots are in training but badly when
held out lacks coverage from its neighbours; a star with a high training loss
is under-fitted even when seen.

Data loss = MSE(delta_n) + MSE(profiles), the ``test_loss`` of ``train_pinn``.
Each finished training is appended to ``runs.jsonl`` in ``--out``; rerunning
resumes. Writes ``results.json``, ``per_star.csv`` and ``summary.md``.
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
from stellar_analyzer.ml.track_holdout import DEFAULT_MANIFEST, read_job_masses, star_groups  # noqa: E402

PARTS = ("train", "validation", "test")
COMPONENTS = ("data_loss", "delta_n_mse", "profile_mse")
# Agreement required between this script's random-split test loss and the
# leave-one-track-out run of the same seed (training is deterministic per seed).
REPRODUCTION_RTOL = 1e-4


def _stats(values) -> dict | None:
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return None
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "n": int(len(values))}


def per_star_losses(model, dataset, split, star_of: dict[int, float], device, lambda_physics: float) -> dict:
    """{part: {"overall": losses, "stars": {mass: {"n": ..., **losses}}}} for one trained model."""

    out = {}
    for name, subset in zip(PARTS, split):
        indices = list(map(int, subset.indices))
        overall = evaluate_loss_components(model, dataset, indices, device, lambda_physics)
        by_star: dict[float, list[int]] = {}
        for i in indices:
            by_star.setdefault(star_of[i], []).append(i)
        stars = {}
        for mass in sorted(set(star_of.values())):
            idx = by_star.get(mass, [])
            if idx:
                parts = evaluate_loss_components(model, dataset, idx, device, lambda_physics)
                stars[f"{mass:g}"] = {"n": len(idx), **{k: parts[k] for k in COMPONENTS}}
            else:
                stars[f"{mass:g}"] = {"n": 0, **{k: None for k in COMPONENTS}}
        out[name] = {"n": len(indices), "overall": {k: overall[k] for k in COMPONENTS}, "stars": stars}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "pinn_dataset.npz")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "pinn_training.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / DEFAULT_MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "pinn_checkpoint.pt")
    parser.add_argument("--loto", type=Path, default=ROOT / "outputs" / "loto_validation" / "results.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "per_star_random_split")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    import torch

    allowed = {field.name for field in fields(TrainingConfig)}
    base = {k: v for k, v in json.loads(args.config.read_text(encoding="utf-8")).items() if k in allowed}
    base.pop("output_path", None)
    if args.device is not None:
        base["device"] = args.device
    groups = star_groups(args.data, read_job_masses(args.manifest))
    star_of = {i: mass for mass, idx in groups.items() for i in idx}
    masses = [f"{m:g}" for m in groups]
    dataset = load_training_dataset(args.data)
    dataset_sha = hashlib.sha256(args.data.read_bytes()).hexdigest()
    fingerprint = {"dataset_sha256": dataset_sha, "training_config": base}

    loto = json.loads(args.loto.read_text(encoding="utf-8")) if args.loto.exists() else None
    if loto is not None and loto.get("dataset_sha256") != dataset_sha:
        raise SystemExit(f"{args.loto} was computed on another dataset; rerun it or pass --loto ''")
    loto_runs = {(r["kind"], r["seed"], r["held_out_initial_mass_msun"]): r for r in (loto or {}).get("runs", [])}

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "runs.jsonl"
    done: dict[int, dict] = {}
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if record.pop("fingerprint") != fingerprint:
                    raise SystemExit(f"{log_path} was written for another dataset or config; use a new --out")
                done[record["seed"]] = record
        print(f"resuming: {len(done)} finished seeds in {log_path}", flush=True)

    runs = []
    with tempfile.TemporaryDirectory() as scratch:
        for seed in args.seeds:
            run = done.get(seed)
            if run is None:
                config = TrainingConfig(**{**base, "seed": seed, "output_path": str(Path(scratch) / f"s{seed}.pt")})
                t0 = time.time()
                metrics = train_pinn(dataset, config)
                device = torch.device(metrics["device"])
                losses = per_star_losses(load_pinn_weights(config.output_path), dataset,
                                         _split_dataset(dataset, seed), star_of, device, config.lambda_physics)
                run = {"seed": seed, "test_loss_from_training": metrics["test_loss"],
                       "best_validation_loss": metrics["best_validation_loss"], "epochs_ran": metrics["epochs_ran"],
                       "device": metrics["device"], "seconds": round(time.time() - t0, 1), "parts": losses}
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({**run, "fingerprint": fingerprint}) + "\n")
            reference = loto_runs.get(("random", seed, None))
            run["loto_random_split_data_loss"] = reference["data_loss"] if reference else None
            run["reproduces_loto_random_split"] = (
                bool(np.isclose(run["parts"]["test"]["overall"]["data_loss"], reference["data_loss"],
                                rtol=REPRODUCTION_RTOL)) if reference else None)
            print(f"[seed {seed}] test data {run['parts']['test']['overall']['data_loss']:.5f} "
                  f"(LOTO random split {run['loto_random_split_data_loss']}) epochs {run['epochs_ran']}", flush=True)
            runs.append(run)

    checkpoint = None
    if args.checkpoint.exists():
        stored = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        ck_seed = stored["training_config"]["seed"]
        losses = per_star_losses(load_pinn_weights(args.checkpoint), dataset, _split_dataset(dataset, ck_seed),
                                 star_of, torch.device("cpu"), stored["training_config"]["lambda_physics"])
        checkpoint = {"path": args.checkpoint.resolve().relative_to(ROOT).as_posix()
                      if args.checkpoint.resolve().is_relative_to(ROOT) else str(args.checkpoint),
                      "seed": ck_seed, "stored_metrics": stored["metrics"], "parts": losses,
                      "reproduces_stored_test_loss": bool(np.isclose(
                          losses["test"]["overall"]["data_loss"], stored["metrics"]["test_loss"], rtol=REPRODUCTION_RTOL))}
        print(f"[checkpoint seed {ck_seed}] test data {losses['test']['overall']['data_loss']:.5f} "
              f"(stored {stored['metrics']['test_loss']:.5f})", flush=True)

    per_star = {}
    for mass in masses:
        entry = {"snapshots": len(groups[float(mass)])}
        for part in PARTS:
            entry[part] = {"snapshots_per_seed": [r["parts"][part]["stars"][mass]["n"] for r in runs],
                           **{k: _stats([r["parts"][part]["stars"][mass][k] for r in runs]) for k in COMPONENTS}}
        held = [loto_runs.get(("holdout", r["seed"], float(mass))) for r in runs]
        entry["held_out_data_loss"] = _stats([h["data_loss"] if h else None for h in held])
        ratios = [h["data_loss"] / r["parts"]["test"]["stars"][mass]["data_loss"]
                  if h and r["parts"]["test"]["stars"][mass]["data_loss"] else None for h, r in zip(held, runs)]
        entry["held_out_to_seen_test_ratio"] = _stats(ratios)
        entry["held_out_to_seen_test_ratio_seeds"] = sum(v is not None for v in ratios)
        entry["held_out_to_seen_test_ratio_per_seed"] = ratios
        if checkpoint is not None:
            entry["checkpoint"] = {part: checkpoint["parts"][part]["stars"][mass] for part in PARTS}
        per_star[mass] = entry

    overall = {part: {k: _stats([r["parts"][part]["overall"][k] for r in runs]) for k in COMPONENTS} for part in PARTS}
    train_means = {m: v["train"]["data_loss"]["mean"] for m, v in per_star.items() if v["train"]["data_loss"]}
    median_train = float(np.median(list(train_means.values())))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    results = {
        "dataset": args.data.resolve().relative_to(ROOT).as_posix() if args.data.resolve().is_relative_to(ROOT)
        else str(args.data),
        "dataset_sha256": dataset_sha, "git_commit_at_finish": commit, "training_config": base, "seeds": args.seeds,
        "split": "random per-snapshot 70/15/15 (seeded), as train_pinn",
        "loss_definitions": {"data_loss": "MSE(delta_n, sign-log) + MSE(profiles); equals train_pinn test_loss",
                             "held_out_to_seen_test_ratio": "LOTO held-out data loss / this star's random-split "
                                                            "test data loss, same seed; seeds where the star has "
                                                            "no random-split test snapshot are skipped",
                             "evaluation": "float32, no autocast"},
        "loto_source": args.loto.resolve().relative_to(ROOT).as_posix() if loto is not None else None,
        "overall": overall,
        "median_star_train_data_loss": median_train,
        "stars_with_train_loss_above_median": [m for m, v in train_means.items() if v > median_train],
        "per_star": per_star,
        "checkpoint": checkpoint and {k: v for k, v in checkpoint.items() if k != "parts"} | {
            "overall": {part: checkpoint["parts"][part]["overall"] for part in PARTS}},
        "runs": runs,
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    def fmt(stat, digits=5):
        return "-" if not stat else (f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}" if stat["n"] > 1
                                     else f"{stat['mean']:.{digits}f}")

    with (args.out / "per_star.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["star_msun", "snapshots", "train_snapshots_per_seed", "test_snapshots_per_seed",
                         "train_data_loss_mean", "train_data_loss_sd", "test_data_loss_mean", "test_data_loss_sd",
                         "test_data_loss_seeds", "held_out_data_loss_mean", "held_out_to_seen_ratio_mean",
                         "held_out_to_seen_ratio_sd", "held_out_to_seen_ratio_seeds"])
        for mass, v in per_star.items():
            tr, te, ratio = v["train"]["data_loss"], v["test"]["data_loss"], v["held_out_to_seen_test_ratio"]
            writer.writerow([mass, v["snapshots"], " ".join(map(str, v["train"]["snapshots_per_seed"])),
                             " ".join(map(str, v["test"]["snapshots_per_seed"])),
                             tr and tr["mean"], tr and tr["std"], te and te["mean"], te and te["std"], te and te["n"],
                             v["held_out_data_loss"] and v["held_out_data_loss"]["mean"],
                             ratio and ratio["mean"], ratio and ratio["std"], v["held_out_to_seen_test_ratio_seeds"]])

    lines = ["# Per-star loss on the random split", "",
             f"Seeds {', '.join(map(str, args.seeds))}; dataset `{results['dataset']}` (SHA-256 `{dataset_sha}`); "
             f"commit `{commit}`. Data loss = MSE(delta_n) + MSE(profiles). Mean ± sd over seeds.", "",
             f"Overall random-split test data loss: {fmt(overall['test']['data_loss'])}.", "",
             "| Star (Msun) | Snapshots | Train snapshots / seed | Test snapshots / seed | Train loss | Test loss | "
             "Held-out loss (LOTO) | Held-out / seen |",
             "| ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: |"]
    for mass, v in per_star.items():
        lines.append(f"| {mass} | {v['snapshots']} | {' '.join(map(str, v['train']['snapshots_per_seed']))} | "
                     f"{' '.join(map(str, v['test']['snapshots_per_seed']))} | {fmt(v['train']['data_loss'])} | "
                     f"{fmt(v['test']['data_loss'])} | {fmt(v['held_out_data_loss'])} | "
                     f"{fmt(v['held_out_to_seen_test_ratio'], 1)} |")
    lines += ["", f"Median training loss over stars: {median_train:.5f}; stars above it: "
              f"{', '.join(results['stars_with_train_loss_above_median'])} Msun.", ""]
    for r in runs:
        lines.append(f"- Seed {r['seed']}: {r['epochs_ran']} epochs; reproduces the LOTO random-split run: "
                     f"{r['reproduces_loto_random_split']}.")
    if checkpoint is not None:
        lines += ["", f"Checkpoint `{checkpoint['path']}` (seed {checkpoint['seed']}): test data loss "
                  f"{checkpoint['parts']['test']['overall']['data_loss']:.5f}, reproduces stored test loss: "
                  f"{checkpoint['reproduces_stored_test_loss']}.", "",
                  "| Star (Msun) | Train n | Train loss | Test n | Test loss |", "| ---: | ---: | ---: | ---: | ---: |"]
        for mass, v in per_star.items():
            tr, te = v["checkpoint"]["train"], v["checkpoint"]["test"]
            lines.append(f"| {mass} | {tr['n']} | {tr['data_loss']:.5f} | {te['n']} | "
                         + ("-" if te["data_loss"] is None else f"{te['data_loss']:.5f}") + " |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

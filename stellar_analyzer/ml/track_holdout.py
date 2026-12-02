"""Leave-one-track-out validation for the PINN.

The default training split is a random permutation of snapshots, so neighbouring
snapshots of one evolutionary track land in both train and test and the test
loss only measures interpolation inside known stars. Here every snapshot of one
star is held out, the model is trained on the remaining stars, and the loss is
reported on the held-out star only. Validation snapshots for early stopping are
drawn from the training stars, never from the held-out one.

Tracks are grouped by initial mass, not by MESA-Web job: two jobs with the same
initial mass and physics (e.g. the same run saved at a different profile
cadence) are the same star and must leave the training set together.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from stellar_analyzer.ml.pinn_model import (
    TrainingConfig,
    _require_torch,
    load_pinn_weights,
    load_training_dataset,
    train_pinn,
)

DEFAULT_MANIFEST = Path("data/raw/mesa_web_jobs_manifest.csv")


def read_job_masses(manifest_path: str | Path = DEFAULT_MANIFEST) -> dict[str, float]:
    """Initial mass (Msun) of each MESA-Web job folder, keyed by folder name."""

    with open(manifest_path, newline="", encoding="utf-8") as handle:
        return {row["job_dir"]: float(row["initial_mass_msun"]) for row in csv.DictReader(handle)}


def star_groups(dataset_path: str | Path, job_masses: dict[str, float]) -> dict[float, list[int]]:
    """Sample indices per star (initial mass) for a prepared ``.npz`` dataset."""

    with np.load(dataset_path, allow_pickle=False) as data:
        job_index = np.asarray(data["job_index"], dtype=int)
        metadata = json.loads(str(data["metadata"]))
    groups: dict[float, list[int]] = defaultdict(list)
    for sample, job in enumerate(job_index):
        name = Path(metadata["source_jobs"][job]).name
        if name not in job_masses:
            raise KeyError(f"{name} is missing from the job manifest; cannot assign it to a star")
        groups[job_masses[name]].append(sample)
    return dict(sorted(groups.items()))


def check_no_duplicate_snapshots(dataset_path: str | Path) -> dict:
    """Refuse a dataset in which a snapshot row or a (job, profile) pair appears twice."""

    import hashlib

    with np.load(dataset_path, allow_pickle=False) as data:
        rows = np.concatenate([data["features"].reshape(len(data["features"]), -1),
                               data["profiles"].reshape(len(data["profiles"]), -1)], axis=1)
        pairs = list(zip(data["job_index"].tolist(), data["profile_number"].tolist()))
    duplicate_rows = len(rows) - len({hashlib.sha256(row.tobytes()).digest() for row in rows})
    duplicate_pairs = len(pairs) - len(set(pairs))
    if duplicate_rows or duplicate_pairs:
        raise ValueError(f"{dataset_path}: {duplicate_rows} duplicate snapshot rows and {duplicate_pairs} "
                         "duplicate (job, profile) pairs; rebuild the dataset first")
    return {"samples": len(rows), "duplicate_snapshot_rows": 0, "duplicate_job_profile_pairs": 0}


class StarLeakageError(RuntimeError):
    """A held-out star's snapshot reached the training or validation set."""


def assert_no_star_leakage(
    groups: dict[float, list[int]], held_out_mass: float,
    train: list[int], validation: list[int], test: list[int],
) -> None:
    """Fail loudly unless the split is by star.

    Raises (not ``assert``, so ``python -O`` cannot strip it) when any snapshot
    of the held-out star is in train or validation, when test holds anything but
    that star's snapshots, or when train and validation overlap.
    """

    star_of = {i: mass for mass, idx in groups.items() for i in idx}
    held = set(groups[held_out_mass])
    for name, part in (("train", train), ("validation", validation)):
        leaked = sorted(i for i in part if star_of.get(i) == held_out_mass or i in held)
        if leaked:
            raise StarLeakageError(f"held-out star {held_out_mass:g} Msun has {len(leaked)} snapshots in "
                                   f"the {name} set (first: {leaked[:5]})")
    if set(test) != held:
        raise StarLeakageError(f"test set is not exactly the {held_out_mass:g} Msun star's snapshots")
    if set(train) & set(validation):
        raise StarLeakageError("train and validation sets overlap")


def holdout_split(
    groups: dict[float, list[int]], held_out_mass: float, validation_fraction: float, seed: int,
) -> tuple[list[int], list[int], list[int]]:
    """(train, validation, test) indices with every snapshot of one star in test.

    Validation (early stopping and best-epoch selection in ``train_pinn``) is a
    random slice of the *training* stars only, so the held-out star never takes
    part in model selection.

    Normalisation: the PINN has no fitted scaling statistics. Input features use
    fixed constants (Teff/1e4, age/10, analytic radial terms; see
    ``build_input_features``), delta_n uses the fixed sign-log transform, and
    each profile target is scaled by that snapshot's own central density and
    pressure (``training_data.build_model_tensors``). No mean, standard
    deviation or range is computed over the dataset, so nothing about the
    held-out star can enter training through normalisation.
    ``tests/test_loto_validation.py`` checks this by poisoning the held-out
    star with NaN and checking that training and validation stay finite.
    """

    test = sorted(groups[held_out_mass])
    pool = np.array(sorted(i for mass, idx in groups.items() if mass != held_out_mass for i in idx))
    order = np.random.default_rng(seed).permutation(len(pool))
    val_count = max(1, round(len(pool) * validation_fraction))
    validation = sorted(pool[order[:val_count]].tolist())
    train = sorted(pool[order[val_count:]].tolist())
    assert_no_star_leakage(groups, held_out_mass, train, validation, test)
    return train, validation, test


def _component_losses(model, dataset, indices: list[int], device) -> dict[str, float]:
    import torch
    from torch.utils.data import DataLoader, Subset

    model.to(device).eval()
    loader = DataLoader(Subset(dataset, indices), batch_size=64)
    delta_sq = profile_sq = 0.0
    delta_count = profile_count = 0
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            prediction = model(batch["features"])
            delta_sq += float(torch.sum((prediction["delta_n"] - batch["delta_n"]) ** 2).cpu())
            profile_sq += float(torch.sum((prediction["profiles"] - batch["profiles"]) ** 2).cpu())
            delta_count += batch["delta_n"].numel()
            profile_count += batch["profiles"].numel()
    delta_mse, profile_mse = delta_sq / delta_count, profile_sq / profile_count
    # Same definition as the training test loss: MSE(delta_n) + MSE(profiles).
    return {"loss": delta_mse + profile_mse, "delta_n_mse": delta_mse, "profile_mse": profile_mse}


def run_leave_one_track_out(
    dataset_path: str | Path,
    output_dir: str | Path,
    config: TrainingConfig,
    held_out_masses: list[float] | None = None,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    validation_fraction: float = 0.15,
) -> dict:
    """Train one model per held-out star plus the random-split baseline; return all losses."""

    _require_torch()
    import torch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_training_dataset(dataset_path)
    groups = star_groups(dataset_path, read_job_masses(manifest_path))
    masses = list(groups) if held_out_masses is None else [float(m) for m in held_out_masses]
    missing = [m for m in masses if m not in groups]
    if missing:
        raise ValueError(f"No snapshots for held-out masses {missing}; available: {list(groups)}")

    baseline = train_pinn(dataset, replace(config, output_path=str(output_dir / "baseline_random_split.pt")))
    folds = []
    for mass in masses:
        train_idx, val_idx, test_idx = holdout_split(groups, mass, validation_fraction, config.seed)
        weights = output_dir / f"holdout_{mass:g}msun.pt"
        metrics = train_pinn(dataset, replace(config, output_path=str(weights)),
                             split_indices=(train_idx, val_idx, test_idx))
        device = torch.device(metrics["device"])
        components = _component_losses(load_pinn_weights(weights), dataset, test_idx, device)
        folds.append({
            "held_out_initial_mass_msun": mass,
            "held_out_snapshots": len(test_idx),
            "train_snapshots": len(train_idx),
            "validation_snapshots": len(val_idx),
            "best_validation_loss": metrics["best_validation_loss"],
            "held_out_loss": metrics["test_loss"],
            "held_out_delta_n_mse": components["delta_n_mse"],
            "held_out_profile_mse": components["profile_mse"],
            "held_out_to_random_split_ratio": metrics["test_loss"] / baseline["test_loss"],
            "epochs_ran": metrics["epochs_ran"],
            "mass_position": "edge of trained mass range (extrapolation)"
                             if mass in (min(groups), max(groups)) else "inside trained mass range",
        })
        print(f"  held out {mass:g} Msun ({len(test_idx)} snapshots): loss {metrics['test_loss']:.5f} "
              f"vs random-split test {baseline['test_loss']:.5f}", flush=True)

    losses = np.array([fold["held_out_loss"] for fold in folds])
    return {
        "dataset": str(dataset_path).replace("\\", "/"),
        "grouping": "initial mass (jobs with the same initial mass and physics are one star)",
        "stars": {f"{mass:g}": len(idx) for mass, idx in groups.items()},
        "validation_for_early_stopping": f"{validation_fraction:.0%} random snapshots of the training stars",
        "training_config": {key: value for key, value in vars(config).items() if key != "output_path"},
        "baseline_random_split": {
            "test_loss": baseline["test_loss"],
            "best_validation_loss": baseline["best_validation_loss"],
            "split_sizes": baseline["split_sizes"],
            "epochs_ran": baseline["epochs_ran"],
            "note": "snapshots of every star appear in train and test; measures interpolation within known stars",
        },
        "folds": folds,
        "held_out_loss_mean": float(losses.mean()),
        "held_out_loss_median": float(np.median(losses)),
        "held_out_loss_max": float(losses.max()),
        "folds_worse_than_random_split": int(np.sum(losses > baseline["test_loss"])),
    }


def write_summary(results: dict, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    (output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    base = results["baseline_random_split"]["test_loss"]
    lines = [
        "# PINN leave-one-track-out validation",
        "",
        f"Dataset: `{results['dataset']}`. Grouping: {results['grouping']}.",
        f"Early stopping: {results['validation_for_early_stopping']}.",
        "",
        f"Random per-snapshot split test loss (baseline, same code and config): **{base:.5f}**",
        "",
        "| Held-out star | Snapshots held out | Held-out loss | delta_n MSE | Profile MSE | Ratio to baseline | Position |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for fold in results["folds"]:
        lines.append(
            f"| {fold['held_out_initial_mass_msun']:g} Msun | {fold['held_out_snapshots']} | "
            f"{fold['held_out_loss']:.5f} | {fold['held_out_delta_n_mse']:.5f} | {fold['held_out_profile_mse']:.5f} | "
            f"{fold['held_out_to_random_split_ratio']:.2f}x | {fold['mass_position']} |"
        )
    lines += [
        "",
        f"Held-out loss: mean {results['held_out_loss_mean']:.5f}, median {results['held_out_loss_median']:.5f}, "
        f"max {results['held_out_loss_max']:.5f}. {results['folds_worse_than_random_split']} of "
        f"{len(results['folds'])} held-out stars have a higher loss than the random-split test loss.",
        "",
        "Losses are MSE(delta_n, sign-log transformed) + MSE(profiles), the same definition as the training "
        "test loss. Stars with very few snapshots (0.8 and 1.0 Msun) give noisy single-fold estimates.",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

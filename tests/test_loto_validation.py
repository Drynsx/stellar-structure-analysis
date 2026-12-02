"""Leave-one-track-out safeguards: no star leakage, no shared normalisation, no held-out model selection."""

import json
from pathlib import Path

import numpy as np
import pytest

from stellar_analyzer.ml.track_holdout import (
    StarLeakageError, assert_no_star_leakage, holdout_split, read_job_masses, star_groups,
)
from tests.test_track_holdout import _tiny_dataset

ROOT = Path(__file__).parents[1]
REAL_DATASET = ROOT / "data" / "processed" / "pinn_dataset.npz"


def test_star_leakage_is_refused(tmp_path):
    dataset, manifest = _tiny_dataset(tmp_path)
    groups = star_groups(dataset, read_job_masses(manifest))
    for mass in groups:
        train, validation, test = holdout_split(groups, mass, 0.15, seed=0)
        assert_no_star_leakage(groups, mass, train, validation, test)
        leaked = groups[mass][0]
        with pytest.raises(StarLeakageError, match="train"):
            assert_no_star_leakage(groups, mass, train + [leaked], validation, test)
        with pytest.raises(StarLeakageError, match="validation"):
            assert_no_star_leakage(groups, mass, train, validation + [leaked], test)
        with pytest.raises(StarLeakageError, match="test set"):
            assert_no_star_leakage(groups, mass, train, validation, test[1:])


def test_real_dataset_folds_split_by_star():
    manifest = ROOT / "data" / "raw" / "mesa_web_jobs_manifest.csv"
    groups = star_groups(REAL_DATASET, read_job_masses(manifest))
    star_of = {i: mass for mass, idx in groups.items() for i in idx}
    for mass in groups:
        train, validation, test = holdout_split(groups, mass, 0.15, seed=1)
        assert {star_of[i] for i in test} == {mass}
        assert mass not in {star_of[i] for i in train + validation}


def test_normalisation_uses_only_each_snapshots_own_values(tmp_path):
    """Rows built for one job alone equal that job's rows in the multi-star dataset.

    If any scaling statistic were computed across stars, the rows would depend on
    which other stars were in the dataset.
    """

    from stellar_analyzer.ml.training_data import prepare_mesa_datasets

    job = ROOT / "data" / "raw" / "MESA-Web_Job_03242664908"
    with np.load(REAL_DATASET, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        job_index = [Path(p).name for p in metadata["source_jobs"]].index(job.name)
        rows = data["job_index"] == job_index
        expected = {key: data[key][rows] for key in ("features", "profiles", "delta_n", "n_index")}
        n_points = data["features"].shape[1]
    alone = tmp_path / "alone.npz"
    prepare_mesa_datasets([job], alone, n_points=n_points, min_samples=1)
    with np.load(alone, allow_pickle=False) as data:
        for key, values in expected.items():
            np.testing.assert_array_equal(data[key], values, err_msg=key)


def test_held_out_star_never_reaches_training_or_model_selection(tmp_path):
    """Poison the held-out star with NaN: training, validation and weights must stay finite."""

    pytest.importorskip("torch")
    import torch
    from stellar_analyzer.ml.pinn_model import TrainingConfig, load_pinn_weights, load_training_dataset, train_pinn

    dataset_path, manifest = _tiny_dataset(tmp_path)
    groups = star_groups(dataset_path, read_job_masses(manifest))
    held_out = 1.0
    train, validation, test = holdout_split(groups, held_out, 0.15, seed=0)

    with np.load(dataset_path, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    for key in ("features", "profiles", "delta_n", "n_index"):
        arrays[key] = arrays[key].astype(np.float32)
        arrays[key][test] = np.nan
    poisoned = tmp_path / "poisoned.npz"
    np.savez_compressed(poisoned, **arrays)

    config = TrainingConfig(epochs=3, batch_size=4, device="cpu", seed=0,
                            output_path=str(tmp_path / "poisoned.pt"))
    metrics = train_pinn(load_training_dataset(poisoned), config, split_indices=(train, validation, test))
    assert np.isfinite(metrics["best_validation_loss"])
    model = load_pinn_weights(tmp_path / "poisoned.pt")
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert np.isnan(metrics["test_loss"])  # the poison was real and only the test set saw it


def test_loss_components_match_training_test_loss(tmp_path):
    pytest.importorskip("torch")
    import torch
    from stellar_analyzer.ml.pinn_model import (
        TrainingConfig, evaluate_loss_components, load_pinn_weights, load_training_dataset, train_pinn,
    )

    dataset_path, manifest = _tiny_dataset(tmp_path)
    groups = star_groups(dataset_path, read_job_masses(manifest))
    split = holdout_split(groups, 2.0, 0.15, seed=0)
    dataset = load_training_dataset(dataset_path)
    config = TrainingConfig(epochs=2, batch_size=4, device="cpu", seed=0, output_path=str(tmp_path / "m.pt"))
    metrics = train_pinn(dataset, config, split_indices=split)
    parts = evaluate_loss_components(load_pinn_weights(tmp_path / "m.pt"), dataset, split[2],
                                     torch.device("cpu"), config.lambda_physics, batch_size=2)
    assert parts["data_loss"] == pytest.approx(metrics["test_loss"], rel=1e-4)
    assert parts["data_loss"] == pytest.approx(parts["delta_n_mse"] + parts["profile_mse"])
    assert parts["physics_residual"] >= 0 and np.isfinite(parts["physics_residual"])
    assert parts["total_loss"] == pytest.approx(parts["data_loss"] + config.lambda_physics * parts["physics_residual"])

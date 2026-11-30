import json
from pathlib import Path

import numpy as np
import pytest

from stellar_analyzer.ml.track_holdout import holdout_split, read_job_masses, star_groups

ROOT = Path(__file__).parents[1]
REAL_DATASET = ROOT / "data" / "processed" / "pinn_dataset.npz"


def _tiny_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """12 real snapshots (40 radial points) relabelled as 4 jobs; jobs a and b are the same 1.0 Msun star."""

    with np.load(REAL_DATASET, allow_pickle=False) as data:
        keep = np.linspace(0, len(data["features"]) - 1, 12).astype(int)
        points = np.linspace(0, data["features"].shape[1] - 1, 40).astype(int)
        arrays = {
            "features": data["features"][keep][:, points],
            "profiles": data["profiles"][keep][:, points],
            "delta_n": data["delta_n"][keep],
            "n_index": data["n_index"][keep],
        }
    jobs = ["data/raw/job_a", "data/raw/job_b", "data/raw/job_c", "data/raw/job_d"]
    arrays["job_index"] = np.repeat(np.arange(4), 3)
    arrays["metadata"] = np.array(json.dumps({"source_jobs": jobs}))
    dataset = tmp_path / "tiny.npz"
    np.savez_compressed(dataset, **arrays)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "job_dir,initial_mass_msun\njob_a,1.0\njob_b,1.0\njob_c,2.0\njob_d,3.0\n", encoding="utf-8")
    return dataset, manifest


def test_jobs_with_the_same_initial_mass_form_one_star(tmp_path):
    dataset, manifest = _tiny_dataset(tmp_path)
    groups = star_groups(dataset, read_job_masses(manifest))
    assert groups == {1.0: [0, 1, 2, 3, 4, 5], 2.0: [6, 7, 8], 3.0: [9, 10, 11]}


def test_holdout_split_never_leaks_the_held_out_star(tmp_path):
    dataset, manifest = _tiny_dataset(tmp_path)
    groups = star_groups(dataset, read_job_masses(manifest))
    for mass in groups:
        train, validation, test = holdout_split(groups, mass, 0.15, seed=0)
        assert sorted(test) == groups[mass]
        assert not set(test) & (set(train) | set(validation))
        assert not set(train) & set(validation)
        assert sorted(train + validation + test) == list(range(12))


def test_unknown_job_in_dataset_is_an_error(tmp_path):
    dataset, manifest = _tiny_dataset(tmp_path)
    manifest.write_text("job_dir,initial_mass_msun\njob_a,1.0\n", encoding="utf-8")
    with pytest.raises(KeyError):
        star_groups(dataset, read_job_masses(manifest))


def test_leave_one_track_out_end_to_end_reports_held_out_loss(tmp_path):
    pytest.importorskip("torch")
    from stellar_analyzer.ml.pinn_model import TrainingConfig
    from stellar_analyzer.ml.track_holdout import run_leave_one_track_out, write_summary

    dataset, manifest = _tiny_dataset(tmp_path)
    config = TrainingConfig(epochs=2, batch_size=4, device="cpu", seed=0)
    results = run_leave_one_track_out(dataset, tmp_path / "loto", config, [1.0], manifest)
    write_summary(results, tmp_path / "loto")

    (fold,) = results["folds"]
    assert fold["held_out_initial_mass_msun"] == 1.0
    assert fold["held_out_snapshots"] == 6
    assert fold["train_snapshots"] + fold["validation_snapshots"] == 6
    assert np.isfinite(fold["held_out_loss"]) and np.isfinite(results["baseline_random_split"]["test_loss"])
    assert fold["held_out_loss"] == pytest.approx(fold["held_out_delta_n_mse"] + fold["held_out_profile_mse"], rel=1e-4)
    assert "Held-out star" in (tmp_path / "loto" / "summary.md").read_text(encoding="utf-8")

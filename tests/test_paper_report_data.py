import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stellar_analyzer.core.validation import assess_multitrack_manifest, leave_one_track_out


ROOT = Path(__file__).parents[1]
REPORT = ROOT / "paper_report_data"


def test_paper_report_data_is_complete_and_consistent():
    part1 = REPORT / "01_part1_polytropic_indices"
    part2 = REPORT / "02_part2_physical_deviations"
    part3 = REPORT / "03_part3_global_comparison"
    sources = pd.read_csv(part1 / "source_manifest.csv")
    parameters = pd.read_csv(part1 / "global_parameters.csv")
    local = pd.read_csv(part1 / "local_indices.csv")
    contributions = pd.read_csv(part3 / "contribution_percentages.csv")
    residuals = pd.read_csv(part3 / "global_residuals.csv")
    anomaly_screening = pd.read_csv(part3 / "anomaly_screening.csv")
    radial_drivers = pd.read_csv(part2 / "radial_deviation_profiles.csv")

    n_profiles = len(sources)
    assert n_profiles >= 8
    assert len(parameters) == len(residuals) == n_profiles
    assert len(anomaly_screening) == len(residuals)
    assert residuals["anomaly_threshold"].eq(5.0).all()
    expected = np.where(residuals["delta_global"].abs() > 5.0, "Anomaly", "Normal")
    assert (anomaly_screening["classification"].to_numpy() == expected).all()
    assert (part3 / "section_4_3_anomaly_screening.md").read_text(encoding="utf-8").startswith(
        "### 4.3 Anomaly Screening and Candidate Identification"
    )
    assert parameters["n_points_processed"].eq(500).all()
    assert len(local) == n_profiles * 500
    assert len(radial_drivers) == n_profiles * 500
    assert contributions.groupby("star_id")["absolute_contribution_percent"].sum().pipe(
        lambda values: np.allclose(values, 100.0)
    )

    readiness = json.loads((REPORT / "04_part4_computational_implementation" / "machine_learning" / "training_readiness.json").read_text(encoding="utf-8"))
    assert readiness["evidence_package_models"] == n_profiles
    if readiness["pinn_trained"]:
        split = readiness["metrics"]["split_sizes"]
        assert min(split.values()) >= 1
        assert np.isfinite(readiness["metrics"]["test_loss"])


def _load_build_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_paper_report_data", ROOT / "scripts" / "build_paper_report_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_anomaly_rate_excludes_both_groups_and_reports_them_separately():
    build = _load_build_script()
    rows = [
        {"star_profile_id": "a", "classification": "Anomaly", "piecewise_success": True},
        {"star_profile_id": "b", "classification": "Normal", "piecewise_success": True},
        {"star_profile_id": "c", "classification": "Normal", "piecewise_success": True},
        {"star_profile_id": "d", "classification": "Normal", "piecewise_success": True},
        # Anomalous but excluded: must not count towards the rate.
        {"star_profile_id": "e", "classification": "Anomaly", "piecewise_success": False},
    ]
    age_exclusions = [{"track_id": "t1", "count": 7}, {"track_id": "t2", "count": 0}]
    summary = build.summarize_anomaly_screening(rows, age_exclusions)

    assert summary["eligible_snapshots"] == 4
    assert summary["eligible_anomalies"] == 1
    assert summary["anomaly_rate"] == 0.25
    # Counting the excluded snapshot would have given 2/5 -- the rule must change the number.
    assert summary["anomaly_rate"] != 2 / 5
    excluded = summary["excluded"]
    assert excluded["piecewise_success_false"]["count"] == 1
    assert excluded["piecewise_success_false"]["star_profile_ids"] == ["e"]
    assert excluded["age_over_14_gyr"]["count"] == 7
    assert excluded["age_over_14_gyr"]["per_track"] == {"t1": 7, "t2": 0}
    assert excluded["age_over_14_gyr"]["reason"] and excluded["piecewise_success_false"]["reason"]


def test_generated_report_has_excluded_snapshot_section_consistent_with_csv():
    part3 = REPORT / "03_part3_global_comparison"
    screening = pd.read_csv(part3 / "anomaly_screening.csv")
    excluded = pd.read_csv(part3 / "excluded_snapshots.csv")
    summary = json.loads((part3 / "anomaly_rate_summary.json").read_text(encoding="utf-8"))
    markdown = (part3 / "section_4_3_anomaly_screening.md").read_text(encoding="utf-8")

    eligible = screening[screening["included_in_anomaly_rate"]]
    assert summary["eligible_snapshots"] == len(eligible)
    assert summary["eligible_anomalies"] == int((eligible["classification"] == "Anomaly").sum())
    assert (screening.loc[~screening["included_in_anomaly_rate"], "piecewise_success"] == False).all()  # noqa: E712
    assert summary["excluded"]["piecewise_success_false"]["count"] == int((~screening["piecewise_success"]).sum())
    age_rows = excluded[excluded["exclusion_group"] == "age_over_14_gyr"]
    assert summary["excluded"]["age_over_14_gyr"]["count"] == int(age_rows["count"].sum())

    assert "#### Excluded snapshots" in markdown
    table = markdown.split("#### Excluded snapshots")[0]
    for star_id in screening.loc[~screening["included_in_anomaly_rate"], "star_profile_id"]:
        assert star_id not in table  # excluded snapshots stay out of the main table
    assert f"| {summary['excluded']['age_over_14_gyr']['count']} |" in markdown


def test_external_validation_is_packaged_and_psi_is_labelled_operational():
    validation = REPORT / "04_part4_computational_implementation" / "validation"
    summary = json.loads((validation / "external_validation_summary.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(validation / "external_validation.csv")
    # PSI has no cited formula yet: it must never be presented as a sourced metric.
    assert summary["psi_status"].startswith("operational definition, not from a cited formula")
    assert (rows["benchmark_id"] == "Model S").sum() == 1
    assert summary["kepler_legacy"]["stars"] == int(rows["benchmark_id"].str.startswith("KIC").sum())
    assert np.isfinite(rows[["delta_n", "rms", "psi"]].to_numpy(dtype=float)).all()


def test_paper_report_manifest_hashes_match():
    manifest = pd.read_csv(REPORT / "MANIFEST.csv")
    for row in manifest.itertuples(index=False):
        path = REPORT / row.relative_path
        assert path.is_file()
        assert path.stat().st_size == row.size_bytes
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256


def test_leave_one_track_out_never_leaks_profiles():
    track_ids = ["a", "a", "a", "b", "b", "b", "c", "c", "c", "d", "d", "d"]
    folds = leave_one_track_out(track_ids)
    assert len(folds) == 4
    for fold in folds:
        assert all(track_ids[index] != fold["held_out_track"] for index in fold["train_indices"])
        assert all(track_ids[index] == fold["held_out_track"] for index in fold["validation_indices"])


def test_multitrack_gate_requires_real_coverage_and_provenance():
    rows = []
    for track, mass in zip("abcd", (0.8, 1.0, 2.0, 5.0)):
        for age in (1.0, 2.0, 3.0):
            rows.append({
                "track_id": track, "source": "MESA", "model_version": "test",
                "mass_msun": mass, "metallicity": 0.02, "age_years": age,
                "evolution_stage": "test", "sha256": "abc", "usage_rights": "test data",
            })
    assert assess_multitrack_manifest(rows)["ready"] is True
    assert assess_multitrack_manifest(rows[:3])["ready"] is False


def test_chapter4_report_matches_evidence_package():
    chapter4 = ROOT / "chapter4_results"
    report = (chapter4 / "chapter4_results_report.md").read_text(encoding="utf-8")
    summary = json.loads((REPORT / "03_part3_global_comparison" / "anomaly_rate_summary.json").read_text(encoding="utf-8"))
    readiness = json.loads((REPORT / "04_part4_computational_implementation" / "machine_learning" /
                            "training_readiness.json").read_text(encoding="utf-8"))
    assert f"**anomaly rate {100 * summary['anomaly_rate']:.1f}%**" in report
    assert f"{readiness['metrics']['test_loss']:.5f}" in report
    assert "operational definition, not from a cited formula" in report
    for image in __import__("re").findall(r"\]\((figures/[^)]+)\)", report):
        assert (chapter4 / image).is_file(), image

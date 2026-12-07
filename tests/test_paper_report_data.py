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
    # Every analysed Part 1-3 snapshot is screened; the CSV additionally keeps the
    # >14 Gyr snapshots (not in the Part 1-3 tables) as excluded rows.
    in_tables = anomaly_screening["star_profile_id"].isin(residuals["star_id"])
    assert in_tables.sum() == len(residuals)
    assert anomaly_screening.loc[~in_tables, "exclusion_reason"].eq("age_gt_14Gyr").all()
    assert residuals["anomaly_threshold"].eq(5.0).all()
    merged = residuals.merge(anomaly_screening, left_on="star_id", right_on="star_profile_id")
    expected = np.where(merged["delta_global_x"].abs() > 5.0, "Anomaly", "Normal")
    assert (merged["classification"].to_numpy() == expected).all()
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


def _synthetic_screening_rows():
    # normal, anomalous, late-stage only, stuck-at-limit only, and one in both groups
    return [
        {"star_profile_id": "normal", "track_id": "t1", "mass_msun": 1.0, "age_gyr": 4.6, "n_global": 3.0,
         "delta_global": 0.4, "classification": "Normal", "piecewise_success": True, "diagnostic_reason": "ok",
         "_order": (0, 1)},
        {"star_profile_id": "anomalous", "track_id": "t1", "mass_msun": 1.0, "age_gyr": 9.0, "n_global": 6.0,
         "delta_global": -7.0, "classification": "Anomaly", "piecewise_success": True, "diagnostic_reason": "big",
         "_order": (0, 2)},
        {"star_profile_id": "late_only", "track_id": "t2", "mass_msun": 0.8, "age_gyr": 20.0, "n_global": 7.0,
         "delta_global": -9.0, "classification": "Anomaly", "piecewise_success": True, "diagnostic_reason": "",
         "_order": (1, 3)},
        {"star_profile_id": "stuck_only", "track_id": "t2", "mass_msun": 0.8, "age_gyr": 12.0, "n_global": 6.5,
         "delta_global": 8.0, "classification": "Anomaly", "piecewise_success": False, "diagnostic_reason": "",
         "_order": (1, 1)},
        {"star_profile_id": "late_and_stuck", "track_id": "t2", "mass_msun": 0.8, "age_gyr": 30.0, "n_global": 2.0,
         "delta_global": 0.1, "classification": "Normal", "piecewise_success": False, "diagnostic_reason": "",
         "_order": (1, 4)},
    ]


def test_anomaly_rate_uses_reduced_denominator_and_counts_overlap_once_under_age():
    build = _load_build_script()
    rows = _synthetic_screening_rows()
    reasons = {row["star_profile_id"]: build.exclusion_reason(row["age_gyr"], row["piecewise_success"]) for row in rows}
    assert reasons == {"normal": "none", "anomalous": "none", "late_only": "age_gt_14Gyr",
                       "stuck_only": "piecewise_not_converged", "late_and_stuck": "age_gt_14Gyr"}

    summary = build.summarize_anomaly_screening(rows)
    rec = summary["reconciliation"]
    assert (rec["n_total"], rec["n_main"], rec["n_late"], rec["n_stuck"]) == (5, 2, 2, 1)
    assert rec["n_total"] == rec["n_main"] + rec["n_late"] + rec["n_stuck"] and rec["balanced"]
    # The overlap snapshot is counted once, under age.
    assert rec["overlap_star_profile_ids"] == ["late_and_stuck"]
    assert summary["excluded"]["age_over_14_gyr"]["star_profile_ids"] == ["late_only", "late_and_stuck"]
    assert summary["excluded"]["piecewise_success_false"]["star_profile_ids"] == ["stuck_only"]
    # Main-table rate: anomalies / (N_total - N_late - N_stuck) = 1 / (5 - 2 - 1).
    assert summary["eligible_anomalies"] == 1
    assert summary["anomaly_rate"] == 1 / (5 - 2 - 1)
    # Sensitivity: no exclusion gives 3/5, so the rule changes the number.
    assert summary["without_exclusions"]["anomaly_rate"] == 3 / 5
    assert summary["anomaly_rate"] != summary["without_exclusions"]["anomaly_rate"]


def test_unanalysed_late_snapshot_stays_in_n_late_but_out_of_sensitivity_rate():
    build = _load_build_script()
    rows = _synthetic_screening_rows()
    rows[2].update(classification=build.NOT_ANALYSED, piecewise_success=None, delta_global="", n_global="")
    summary = build.summarize_anomaly_screening(rows)
    assert summary["reconciliation"]["n_late"] == 2
    assert summary["excluded"]["age_over_14_gyr"]["not_analysed"] == ["late_only"]
    assert summary["without_exclusions"]["snapshots"] == 4
    assert summary["without_exclusions"]["analysis_failures"] == 1


def test_piecewise_track_pool_count_is_reported_outside_the_reconciliation(tmp_path):
    build = _load_build_script()
    rows = _synthetic_screening_rows()
    pool = [
        {"track_id": "t1", "profile_number": 1, "piecewise_success": True, "message": "ok"},
        {"track_id": "t1", "profile_number": 2, "piecewise_success": False, "message": "Iteration limit reached"},
        {"track_id": "t2", "profile_number": 1, "piecewise_success": True, "message": "ok"},
        {"track_id": "t2", "profile_number": 2, "piecewise_success": None, "message": "ValueError: bad"},
    ]
    summary = build.summarize_anomaly_screening(rows, piecewise_pool=pool)
    stuck_pool = summary["excluded"]["piecewise_success_false"]["track_pool"]
    assert (stuck_pool["count"], stuck_pool["analysed_snapshots"], stuck_pool["not_analysed"]) == (1, 3, 1)
    assert stuck_pool["per_track"]["t1"] == {"not_converged": 1, "analysed_snapshots": 2}
    assert stuck_pool["snapshots"] == [{"track_id": "t1", "profile_number": 2, "message": "Iteration limit reached"}]
    # The pool count is context: the screened reconciliation is unchanged.
    assert summary["reconciliation"]["n_stuck"] == 1
    build._write_anomaly_screening(tmp_path, rows, summary, "Coverage sentence.")
    markdown = (tmp_path / "section_4_3_anomaly_screening.md").read_text(encoding="utf-8")
    assert "1 of 3 piecewise fits are flagged success=False: t1 profile 2 (Iteration limit reached)" in markdown
    assert "1 snapshot(s) could not be analysed" in markdown


def test_section_4_3_and_csv_itemise_excluded_snapshots(tmp_path):
    build = _load_build_script()
    rows = _synthetic_screening_rows()
    summary = build.summarize_anomaly_screening(rows)
    build._write_anomaly_screening(tmp_path, rows, summary, "Coverage sentence.")
    markdown = (tmp_path / "section_4_3_anomaly_screening.md").read_text(encoding="utf-8")
    screening = pd.read_csv(tmp_path / "anomaly_screening.csv")
    excluded = pd.read_csv(tmp_path / "excluded_snapshots.csv")

    assert "#### Excluded snapshots" in markdown
    main_table, excluded_section = markdown.split("#### Excluded snapshots")
    for star_id in ("late_only", "stuck_only", "late_and_stuck"):
        assert star_id not in main_table
        assert star_id in excluded_section
    assert "| normal |" in main_table and "| anomalous |" in main_table
    assert "i.e. 5 = 2 + 2 + 1." in excluded_section
    assert "= 5 - 2 - 1 = 2\\): 1/2 = 50.0%" in main_table
    assert ("Sensitivity check: with both excluded groups included, 3 of 5 screened snapshots are anomalous "
            "(60.0%)") in excluded_section
    assert build.AGE_EXCLUSION_REASON in excluded_section and build.PIECEWISE_EXCLUSION_REASON in excluded_section

    # Excluded rows are kept in the CSV, labelled by exclusion_reason.
    assert len(screening) == 5
    assert dict(zip(screening["star_profile_id"], screening["exclusion_reason"])) == {
        "normal": "none", "anomalous": "none", "late_only": "age_gt_14Gyr",
        "stuck_only": "piecewise_not_converged", "late_and_stuck": "age_gt_14Gyr"}
    assert (screening["included_in_anomaly_rate"] == screening["exclusion_reason"].eq("none")).all()
    assert sorted(excluded["star_profile_id"]) == ["late_and_stuck", "late_only", "stuck_only"]
    assert excluded.loc[excluded["star_profile_id"] == "late_and_stuck", "also_piecewise_not_converged"].item()


def test_generated_report_has_excluded_snapshot_section_consistent_with_csv():
    part3 = REPORT / "03_part3_global_comparison"
    screening = pd.read_csv(part3 / "anomaly_screening.csv")
    excluded = pd.read_csv(part3 / "excluded_snapshots.csv")
    summary = json.loads((part3 / "anomaly_rate_summary.json").read_text(encoding="utf-8"))
    markdown = (part3 / "section_4_3_anomaly_screening.md").read_text(encoding="utf-8")
    rec = summary["reconciliation"]
    counts = screening["exclusion_reason"].value_counts()

    assert rec["n_total"] == len(screening)
    assert rec["n_main"] == counts.get("none", 0) == summary["eligible_snapshots"]
    assert rec["n_late"] == counts.get("age_gt_14Gyr", 0) == summary["excluded"]["age_over_14_gyr"]["count"]
    assert rec["n_stuck"] == counts.get("piecewise_not_converged", 0)
    assert rec["n_total"] == rec["n_main"] + rec["n_late"] + rec["n_stuck"]
    eligible = screening[screening["exclusion_reason"] == "none"]
    assert summary["eligible_anomalies"] == int((eligible["classification"] == "Anomaly").sum())
    assert set(excluded["star_profile_id"].dropna()) == set(
        screening.loc[screening["exclusion_reason"] != "none", "star_profile_id"])

    assert "#### Excluded snapshots" in markdown
    table, section = markdown.split("#### Excluded snapshots")
    for star_id in screening.loc[screening["exclusion_reason"] != "none", "star_profile_id"]:
        assert star_id not in table  # excluded snapshots stay out of the main table
        assert star_id in section
    assert f"i.e. {rec['n_total']} = {rec['n_main']} + {rec['n_late']} + {rec['n_stuck']}." in section
    assert f"= {rec['n_main']}\\): {summary['eligible_anomalies']}/{rec['n_main']}" in table
    assert "Sensitivity check:" in section


def test_external_validation_is_packaged_and_psi_is_labelled_operational():
    validation = REPORT / "04_part4_computational_implementation" / "validation"
    summary = json.loads((validation / "external_validation_summary.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(validation / "external_validation.csv")
    # PSI has no cited formula yet: it must never be presented as a sourced metric.
    assert summary["psi_status"].startswith("operational definition, not from a cited formula")
    assert (rows["benchmark_id"] == "Model S").sum() == 1
    assert summary["kepler_legacy"]["stars"] == int(rows["benchmark_id"].str.startswith("KIC").sum())
    assert np.isfinite(rows[["delta_n", "rms"]].to_numpy(dtype=float)).all()
    # PSI compares radial profiles, so only Model S has one.
    assert rows["psi"].notna().equals(rows["benchmark_id"] == "Model S")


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
    rec = summary["reconciliation"]
    assert rec["n_total"] == rec["n_main"] + rec["n_late"] + rec["n_stuck"]
    assert (f"i.e. {rec['n_total']} = {rec['n_main']} + {rec['n_late']} + {rec['n_stuck']}") in report
    assert f"so the rate is {summary['eligible_anomalies']}/{rec['n_main']}." in report
    without = summary["without_exclusions"]
    assert f"{without['anomalies']} of {without['snapshots']} screened snapshots are anomalous" in report
    for star_id in summary["excluded"]["age_over_14_gyr"]["star_profile_ids"]:
        assert f"`{star_id}`" in report
    stuck_pool = summary["excluded"]["piecewise_success_false"].get("track_pool")
    if stuck_pool:
        assert (f"{stuck_pool['count']} of {stuck_pool['analysed_snapshots']} piecewise fits are flagged "
                "success=False") in report
    assert f"{readiness['metrics']['test_loss']:.5f}" in report
    assert "operational definition, not from a cited formula" in report
    for image in __import__("re").findall(r"\]\((figures/[^)]+)\)", report):
        assert (chapter4 / image).is_file(), image


def _write_profile(path: Path, date: str, center_value: str) -> Path:
    path.write_text(
        "  1  2  3\n  model_number  date  star_age\n  238  \"" + date + "\"  6.7E+07\n"
        "  zone  logRho\n  1  " + center_value + "\n  2  -1.0\n",
        encoding="utf-8",
    )
    return path


def test_profile_fingerprint_ignores_run_date_only(tmp_path):
    from stellar_analyzer.core.data_loader import mesa_profile_fingerprint

    first = _write_profile(tmp_path / "a.data", "20260707", "2.0")
    same_model_other_run = _write_profile(tmp_path / "b.data", "20260804", "2.0")
    different = _write_profile(tmp_path / "c.data", "20260707", "2.1")
    assert mesa_profile_fingerprint(first) == mesa_profile_fingerprint(same_model_other_run)
    assert mesa_profile_fingerprint(first) != mesa_profile_fingerprint(different)


def test_duplicate_snapshots_are_reported_outside_the_reconciliation():
    build = _load_build_script()
    rows = _synthetic_screening_rows()
    duplicates = [
        {"track_id": "t3", "profile_number": 6, "model_number": 238, "age_gyr": 0.068,
         "duplicate_of_track_id": "t2", "duplicate_of_profile_number": 11},
        {"track_id": "t3", "profile_number": 82, "model_number": 13644, "age_gyr": 43.99,
         "duplicate_of_track_id": "t2", "duplicate_of_profile_number": 305},
    ]
    summary = build.summarize_anomaly_screening(rows, duplicate_snapshots=duplicates)
    dups = summary["duplicates_dropped_before_sampling"]
    assert (dups["count"], dups["aged_14_gyr_or_less"], dups["older_than_14_gyr"]) == (2, 1, 1)
    assert dups["per_track"] == {"t3": {"count": 2, "duplicate_of": ["t2"]}}
    # Copies are dropped before sampling, so the screened reconciliation is unchanged.
    rec = summary["reconciliation"]
    assert (rec["n_total"], rec["n_main"], rec["n_late"], rec["n_stuck"]) == (5, 2, 2, 1)
    section = build.render_section_4_3(rows, summary, "")
    assert "2 snapshot(s) were dropped as copies" in section and "t3 2 (copies of t2)" in section


def test_screened_sample_has_no_snapshot_twice():
    # Two jobs of one star share models; each model may be screened only once.
    screening = pd.read_csv(REPORT / "03_part3_global_comparison" / "anomaly_screening.csv")
    keys = screening[["mass_msun", "age_gyr"]].round(12)
    assert not keys.duplicated().any(), screening.loc[keys.duplicated(keep=False), "star_profile_id"].tolist()


def test_alternative_grids_reproduce_an_exact_polytrope():
    # An n = 1 polytrope, rho = rho_c sin(xi) / xi: every grid must recover n = 1,
    # so grid dependence in real stars is structural, not a fitting artefact.
    module = _load_build_script()
    xi = np.linspace(1e-3, np.pi * 0.999, 3000)
    radius = xi / np.pi * 7e10
    rho = 150.0 * np.sin(xi) / xi
    mass = np.concatenate([[0.0], np.cumsum(4 * np.pi * radius[1:] ** 2 * rho[1:] * np.diff(radius))])
    fits = module._alternative_grid_fits({"radius": radius, "rho": rho, "mass_enclosed": mass}, 5800.0)
    assert set(fits) == {"log_r", "uniform_mass"}
    for fit in fits.values():
        assert abs(fit.n_global - 1.0) < 0.05


def test_grid_robustness_columns_are_consistent():
    grid = pd.read_csv(REPORT / "01_part1_polytropic_indices" / "grid_sensitivity.csv")
    grids = ["uniform_r", "uniform_mass", "log_r", "native"]
    for name in grids:
        n_col = {"uniform_r": "n_global_uniform_500", "native": "n_global_native_grid"}.get(name, f"n_global_{name}_500")
        shift = grid[f"delta_global_{name}"] - grid["delta_global_uniform_r"]
        assert np.allclose(shift, grid[n_col] - grid["n_global_uniform_500"])
        assert (grid[f"anomalous_{name}"] == (grid[f"delta_global_{name}"].abs() > 5.0)).all()
    counts = grid[[f"anomalous_{g}" for g in grids]].sum(axis=1)
    assert (counts == grid["anomaly_grid_count"]).all()
    assert (grid["anomaly_verdict_robust"] == counts.isin([0, len(grids)])).all()

"""Build the reproducible evidence package used by the research report."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
import csv
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellar_analyzer.core.data_loader import (
    deduplicate_mesa_jobs, list_mesa_profiles, load_mesa_web_job, mesa_profile_fingerprint,
    read_mesa_profile_header,
)
from stellar_analyzer.core.evolution_stage import classify_evolution_stage
from stellar_analyzer.core.constants import G_CGS, K_B_CGS, M_P_CGS
from stellar_analyzer.core.deviation_drivers import (
    ANOMALY_THRESHOLD,
    calculate_delta_n_conv,
    calculate_delta_n_deg,
    calculate_delta_n_mu,
    calculate_delta_n_nuc,
    calculate_delta_n_rad,
)
from stellar_analyzer.core.global_fit import fit_global_polytrope
from stellar_analyzer.core.pipeline import analyze_profile
from stellar_analyzer.core.preprocess import _as_profile_dict, _sort_and_deduplicate, convert_to_cgs
from stellar_analyzer.core.uncertainty import (
    bootstrap_global_n,
    propagate_delta_n_conv_error,
    propagate_delta_n_deg_error,
    propagate_delta_n_mu_error,
    propagate_delta_n_nuc_error,
    propagate_delta_n_nuc_error_relative,
    propagate_delta_n_rad_error,
    propagate_local_n_error,
    propagate_weighted_driver_error,
)
from stellar_analyzer.core.validation import assess_multitrack_manifest, leave_one_track_out

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_paper_report_data import generate_evidence_plots


DEFAULT_JOB = PROJECT_ROOT / "data" / "raw" / "MESA-Web_Job_03242664908"
DEFAULT_OUTPUT = PROJECT_ROOT / "paper_report_data"
DEFAULT_BUNDLE_DIR = PROJECT_ROOT / "outputs" / "paper_report_data_bundle"
BOOTSTRAP_CACHE = PROJECT_ROOT / "data" / "processed" / "bootstrap_summary.json"
# Per-profile results are appended here as they finish so a crashed or
# interrupted run resumes instead of recomputing every resample.
BOOTSTRAP_PARTIAL = PROJECT_ROOT / "data" / "processed" / "bootstrap_partial.jsonl"
PAPER_REFERENCE = Path(r"C:\Users\Lenovo\Documents\physics sheets\บท1-3 (fixed format ครั้ง 1).pdf")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _fmt_float(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _diagnostic_reason(row: dict, convective_delta: float | None) -> str:
    score = float(row["delta_global"])
    status = str(row["status"])
    if status == "Anomaly":
        return (
            f"The residual \\(\\delta_{{global}}={score:.3f}\\) exceeds the "
            f"\\(|\\delta_{{global}}|>{ANOMALY_THRESHOLD:.1f}\\) screening threshold, "
            "suggesting unresolved physics such as rotation, magnetism, tides, or "
            "another driver not included in the five-term model."
        )
    if convective_delta is not None and abs(convective_delta) > 0.25:
        return (
            "Deviation is accounted for by the convective driver "
            f"\\(\\Delta n_{{conv}}={convective_delta:.3f}\\). The superadiabatic "
            "surface layer is therefore treated as explained structure, not an "
            "unresolved anomaly."
        )
    return (
        f"The residual \\(\\delta_{{global}}={score:.3f}\\) remains below the "
        "screening threshold after subtracting the five physical deviation drivers."
    )


def _coverage_sentence(source_rows: list[dict]) -> str:
    assessment = assess_multitrack_manifest(source_rows)
    track_count = len({row["track_id"] for row in source_rows})
    masses = sorted({round(float(row["initial_mass_msun"]), 2) for row in source_rows})
    covered = set(assessment.get("covered_target_masses_msun", []))
    missing = [mass for mass in assessment.get("target_masses_msun", []) if mass not in covered]
    sentence = (
        f"The current repository evidence contains {len(source_rows)} imported MESA-Web snapshots from "
        f"{track_count} MESA-Web job{'s' if track_count != 1 else ''} covering {len(masses)} distinct "
        f"star{'s' if len(masses) != 1 else ''} (initial masses {', '.join(f'{m:g}' for m in masses)} "
        "\\(M_\\odot\\))"
    )
    if len(masses) < track_count:
        sentence += (
            "; jobs that share an initial mass use identical physics and differ only in how often MESA-Web "
            "saved a profile, so they sample the same star"
        )
    sentence += ". "
    if missing:
        sentence += (
            "Target masses of " + ", ".join(f"{mass:g}" for mass in missing)
            + " \\(M_\\odot\\) are not yet covered and remain the next multitrack expansion targets until "
            "their profile files are imported and recorded in the source manifest."
        )
    else:
        sentence += "All target masses of the multitrack design are covered."
    return sentence


def _training_status() -> dict:
    """Report the PINN training configuration and, if present, the trained checkpoint's real metrics."""

    config_path = PROJECT_ROOT / "configs" / "pinn_training.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    status: dict = {"pinn_trained": False, "training_config": config}
    dataset_path = PROJECT_ROOT / "data" / "processed" / "pinn_dataset.npz"
    if dataset_path.exists():
        with np.load(dataset_path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"])) if "metadata" in data.files else {}
            status["dataset"] = {
                "path": _display_path(dataset_path),
                "samples": int(data["features"].shape[0]),
                "track_count": meta.get("track_count"),
                "snapshots_per_job": meta.get("snapshots_per_job"),
                "excluded_age_over_14_gyr_per_job": meta.get("excluded_age_over_14_gyr_per_job"),
            }
    checkpoint_path = PROJECT_ROOT / str(config.get("output_path", "models/pinn_checkpoint.pt"))
    if checkpoint_path.exists():
        try:
            import torch
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except Exception as exc:  # torch missing or unreadable checkpoint: record, don't fabricate
            status["checkpoint_error"] = f"{type(exc).__name__}: {exc}"
        else:
            history = checkpoint.get("history", [])
            status.update({
                "pinn_trained": True,
                "checkpoint": _display_path(checkpoint_path),
                "checkpoint_sha256": _sha256(checkpoint_path),
                "checkpoint_training_config": checkpoint.get("training_config"),
                "architecture": checkpoint.get("architecture"),
                "metrics": checkpoint.get("metrics"),
                "final_epoch": history[-1] if history else None,
            })
    return status


AGE_LIMIT_GYR = 14.0
# exclusion_reason values written to anomaly_screening.csv
EXCLUSION_NONE = "none"
EXCLUSION_AGE = "age_gt_14Gyr"
EXCLUSION_PIECEWISE = "piecewise_not_converged"
NOT_ANALYSED = "Not analysed"
AGE_EXCLUSION_REASON = (
    f"star_age > {AGE_LIMIT_GYR:g} Gyr, i.e. older than the universe (about 13.8 Gyr), so the snapshot "
    "cannot correspond to an observable star. MESA-Web keeps evolving low-mass tracks past this age (the "
    "0.8 Msun tracks spend most of their snapshots there). The pipeline rejects these ages."
)
PIECEWISE_EXCLUSION_REASON = (
    "Piecewise fit flagged success=False: the SLSQP optimizer stopped at its iteration limit although "
    "the continuity constraint was met. The fit is retained in the Part 1 tables but the snapshot is not "
    "counted in the anomaly rate."
)
DUPLICATE_SNAPSHOT_REASON = (
    "Same MESA model as a snapshot of an earlier track: the profile matches it in every header scalar and "
    "radial value (only the run date differs). This happens when one star is run twice at different profile "
    "cadences (the two 0.8 Msun jobs). The copy is dropped before the per-track subsample so no snapshot is "
    "screened or counted twice; it is not part of N_total."
)
OVERLAP_PRIORITY = (
    "age first: a snapshot older than 14 Gyr whose piecewise fit is also non-converged is counted once, "
    "under age"
)


def _anomaly_rate(count: int, total: int) -> float | None:
    return count / total if total else None


def _is_false(value: object) -> bool:
    """True only for an actual failed flag; None/"" mean the snapshot was not analysed."""
    return value is not None and value != "" and not bool(value)


def exclusion_reason(age_gyr: float, piecewise_success: object) -> str:
    """Exclusion group of one screened snapshot.

    Age is checked first, so a snapshot that is both older than 14 Gyr and has a
    non-converged piecewise fit is counted once, under age.
    """

    if float(age_gyr) > AGE_LIMIT_GYR:
        return EXCLUSION_AGE
    if _is_false(piecewise_success):
        return EXCLUSION_PIECEWISE
    return EXCLUSION_NONE


def _piecewise_pool_row(task: tuple[str, int]) -> dict:
    """Piecewise convergence of one snapshot, for the track-pool count (worker process)."""

    job_path, profile_number = task
    row = {"track_id": Path(job_path).name, "profile_number": int(profile_number),
           "piecewise_success": None, "message": ""}
    try:
        fit = analyze_profile(load_mesa_web_job(job_path, int(profile_number)))["piecewise_fit"]
        row.update(piecewise_success=bool(fit["success"]), message=str(fit["message"]))
    except Exception as error:  # noqa: BLE001 - recorded as "not analysed", never dropped
        row["message"] = f"{type(error).__name__}: {error}"
    return row


def scan_piecewise_pool(snapshots: list[dict]) -> list[dict]:
    """Run the piecewise fit on every given snapshot (``_job`` and ``profile_number`` keys)."""

    tasks = [(snap["_job"], int(snap["profile_number"])) for snap in snapshots]
    print(f"  piecewise track-pool scan: {len(tasks)} snapshots", flush=True)
    with ProcessPoolExecutor(max_workers=8) as executor:
        rows = list(executor.map(_piecewise_pool_row, tasks, chunksize=8))
    return sorted(rows, key=lambda row: (row["track_id"], row["profile_number"]))


def summarize_piecewise_pool(pool_rows: list[dict]) -> dict:
    """Track-pool count of non-converged piecewise fits over every snapshot aged 14 Gyr or less."""

    tracks = list(dict.fromkeys(row["track_id"] for row in pool_rows))
    stuck = [row for row in pool_rows if _is_false(row["piecewise_success"])]
    analysed = [row for row in pool_rows if row["piecewise_success"] is not None]
    return {
        "count_scope": "every snapshot aged 14 Gyr or less of each track, before the per-track subsample",
        "count": len(stuck),
        "analysed_snapshots": len(analysed),
        "not_analysed": len(pool_rows) - len(analysed),
        "per_track": {
            track: {
                "not_converged": sum(row["track_id"] == track for row in stuck),
                "analysed_snapshots": sum(row["track_id"] == track for row in analysed),
            }
            for track in tracks
        },
        "snapshots": [{"track_id": row["track_id"], "profile_number": row["profile_number"],
                       "message": row["message"]} for row in stuck],
    }


def summarize_anomaly_screening(
    rows: list[dict],
    track_pool: list[dict] | None = None,
    max_snapshots_per_job: int | None = None,
    piecewise_pool: list[dict] | None = None,
    duplicate_snapshots: list[dict] | None = None,
) -> dict:
    """Anomaly rate over N_main = N_total - N_late - N_stuck, with both exclusion groups itemised.

    ``rows`` holds one entry per screened snapshot with ``star_profile_id``, ``track_id``,
    ``age_gyr``, ``piecewise_success`` (None when the snapshot could not be analysed) and
    ``classification`` (Anomaly / Normal / Not analysed). ``track_pool`` optionally holds one
    row per track with the >14 Gyr count over every snapshot of the track, before the subsample.
    ``piecewise_pool`` optionally holds one row per snapshot aged 14 Gyr or less (every snapshot
    of every track) with ``track_id``, ``profile_number``, ``piecewise_success`` and ``message``.
    Neither pool count enters the reconciliation; both are context for the screened counts.
    ``duplicate_snapshots`` optionally lists snapshots dropped before sampling because an earlier
    track holds the same model (``track_id``, ``profile_number``, ``model_number``, ``age_gyr``,
    ``duplicate_of_track_id``, ``duplicate_of_profile_number``); they are outside N_total.
    """

    groups: dict[str, list[dict]] = {EXCLUSION_NONE: [], EXCLUSION_AGE: [], EXCLUSION_PIECEWISE: []}
    for row in rows:
        groups[exclusion_reason(row["age_gyr"], row["piecewise_success"])].append(row)
    main, late, stuck = groups[EXCLUSION_NONE], groups[EXCLUSION_AGE], groups[EXCLUSION_PIECEWISE]
    if any(row["classification"] not in ("Anomaly", "Normal") for row in main + stuck):
        raise ValueError("every screened snapshot younger than 14 Gyr must have been analysed")

    anomalies = sum(row["classification"] == "Anomaly" for row in main)
    analysed = [row for row in rows if row["classification"] in ("Anomaly", "Normal")]
    anomalies_all = sum(row["classification"] == "Anomaly" for row in analysed)
    overlap = [row["star_profile_id"] for row in late if _is_false(row["piecewise_success"])]
    tracks = list(dict.fromkeys(row["track_id"] for row in rows))
    n_total = len(rows)

    summary = {
        "anomaly_threshold_abs_delta_global": ANOMALY_THRESHOLD,
        "max_snapshots_per_job": max_snapshots_per_job,
        "screened_snapshots": n_total,
        "eligible_snapshots": len(main),
        "eligible_anomalies": int(anomalies),
        "eligible_normal": len(main) - int(anomalies),
        "anomaly_rate": _anomaly_rate(int(anomalies), len(main)),
        "anomaly_rate_denominator": "N_main = N_total - N_late - N_stuck",
        "reconciliation": {
            "n_total": n_total,
            "n_main": len(main),
            "n_late": len(late),
            "n_stuck": len(stuck),
            "balanced": n_total == len(main) + len(late) + len(stuck),
            "overlap_priority": OVERLAP_PRIORITY,
            "overlap_count": len(overlap),
            "overlap_star_profile_ids": overlap,
        },
        "excluded": {
            "age_over_14_gyr": {
                "exclusion_reason": EXCLUSION_AGE,
                "count": len(late),
                "count_scope": "screened snapshots",
                "per_track": {track: sum(row["track_id"] == track for row in late) for track in tracks},
                "star_profile_ids": [row["star_profile_id"] for row in late],
                "not_analysed": [row["star_profile_id"] for row in late if row["classification"] == NOT_ANALYSED],
                "reason": AGE_EXCLUSION_REASON,
            },
            "piecewise_success_false": {
                "exclusion_reason": EXCLUSION_PIECEWISE,
                "count": len(stuck),
                "count_scope": "screened snapshots",
                "star_profile_ids": [row["star_profile_id"] for row in stuck],
                "reason": PIECEWISE_EXCLUSION_REASON,
            },
        },
        "without_exclusions": {
            "description": "sensitivity check: every analysed screened snapshot, both exclusion groups included",
            "snapshots": len(analysed),
            "anomalies": int(anomalies_all),
            "anomaly_rate": _anomaly_rate(int(anomalies_all), len(analysed)),
            "analysis_failures": n_total - len(analysed),
        },
    }
    if track_pool is not None:
        summary["excluded"]["age_over_14_gyr"]["track_pool"] = {
            "count_scope": "every snapshot of each track, before the per-track subsample",
            "count": int(sum(int(row["count"]) for row in track_pool)),
            "per_track": {
                row["track_id"]: {"older_than_14_gyr": int(row["count"]), "total_snapshots": int(row["total_snapshots"])}
                for row in track_pool
            },
        }
    if piecewise_pool is not None:
        summary["excluded"]["piecewise_success_false"]["track_pool"] = summarize_piecewise_pool(piecewise_pool)
    if duplicate_snapshots is not None:
        dup_tracks = list(dict.fromkeys(row["track_id"] for row in duplicate_snapshots))
        summary["duplicates_dropped_before_sampling"] = {
            "count_scope": "every snapshot of each track, before the age split and the per-track subsample",
            "count": len(duplicate_snapshots),
            "aged_14_gyr_or_less": sum(float(row["age_gyr"]) <= AGE_LIMIT_GYR for row in duplicate_snapshots),
            "older_than_14_gyr": sum(float(row["age_gyr"]) > AGE_LIMIT_GYR for row in duplicate_snapshots),
            "per_track": {
                track: {
                    "count": sum(row["track_id"] == track for row in duplicate_snapshots),
                    "duplicate_of": sorted({row["duplicate_of_track_id"] for row in duplicate_snapshots
                                            if row["track_id"] == track}),
                }
                for track in dup_tracks
            },
            "reason": DUPLICATE_SNAPSHOT_REASON,
        }
    return summary


def _star_id(track_idx: int, snapshot: dict) -> str:
    # model_number/profile_number are per-track sequence numbers and can
    # collide across different MESA-Web tracks, so the job index must be
    # part of the id to keep star_id unique in multi-track builds.
    return (f"mesa_model_j{track_idx:02d}_{int(snapshot['model_number']):04d}"
            f"_profile_{int(snapshot['profile_number']):02d}")


def _screen_late_snapshots(late_snapshots: list[dict], job_index: dict[str, int]) -> list[dict]:
    """Screening rows for the >14 Gyr snapshots of the screened sample.

    They count in N_late whatever the analysis gives; the analysis only feeds the
    sensitivity rate. Their age *label* is clamped to 14 Gyr so the request validator
    accepts them; for imported profiles the age is metadata only and enters no fit or
    deviation driver. A snapshot that cannot be analysed stays in the CSV as
    "Not analysed", never dropped.
    """

    rows = []
    for snapshot in late_snapshots:
        job = Path(snapshot["_job"])
        header = read_mesa_profile_header(snapshot["path"])
        row = {
            "star_profile_id": _star_id(job_index[snapshot["_job"]], snapshot),
            "track_id": job.name,
            "mass_msun": float(header["star_mass"]),
            "age_gyr": float(header["star_age"]) / 1.0e9,
            "n_global": "",
            "delta_global": "",
            "classification": NOT_ANALYSED,
            "piecewise_success": None,
            "diagnostic_reason": "",
            "_order": (job_index[snapshot["_job"]], int(snapshot["model_number"])),
        }
        try:
            result = analyze_profile(load_mesa_web_job(job, int(snapshot["profile_number"])),
                                     params={"age": AGE_LIMIT_GYR})
        except Exception as exc:  # recorded in the CSV and the report, not hidden
            print(f"  age-excluded snapshot {row['star_profile_id']} could not be analysed ({exc})")
            row["diagnostic_reason"] = f"Could not be analysed: {exc}"
        else:
            delta_global = float(result["residual"]["delta_global"])
            classification = "Anomaly" if abs(delta_global) > ANOMALY_THRESHOLD else "Normal"
            row.update(
                n_global=float(result["global_fit"]["n_global"]),
                delta_global=delta_global,
                classification=classification,
                piecewise_success=bool(result["piecewise_fit"]["success"]),
                diagnostic_reason=_diagnostic_reason(
                    {"delta_global": delta_global, "status": classification},
                    result["deviation_factors"].get("delta_n_conv"),
                ),
            )
        rows.append(row)
    return rows


def _write_duplicate_snapshots(part3: Path, duplicate_snapshots: list[dict]) -> None:
    columns = ["track_id", "profile_number", "model_number", "age_gyr", "duplicate_of_track_id",
               "duplicate_of_profile_number"]
    rows = [{key: row[key] for key in columns} for row in duplicate_snapshots]
    if not rows:
        rows = [{key: "" for key in columns}]
    _write_csv(part3 / "duplicate_snapshots.csv", rows)


def _write_anomaly_screening(part3: Path, screening_rows: list[dict], summary: dict, coverage: str) -> None:
    screening_rows = sorted(screening_rows, key=lambda row: row["_order"])
    for row in screening_rows:
        row["exclusion_reason"] = exclusion_reason(row["age_gyr"], row["piecewise_success"])
        row["included_in_anomaly_rate"] = row["exclusion_reason"] == EXCLUSION_NONE
    columns = ["star_profile_id", "track_id", "mass_msun", "age_gyr", "n_global", "delta_global", "classification",
               "piecewise_success", "exclusion_reason", "included_in_anomaly_rate", "diagnostic_reason"]
    _write_csv(part3 / "anomaly_screening.csv", [{key: row[key] for key in columns} for row in screening_rows])

    reasons = {EXCLUSION_AGE: AGE_EXCLUSION_REASON, EXCLUSION_PIECEWISE: PIECEWISE_EXCLUSION_REASON}
    excluded_rows = [
        {
            "exclusion_reason": row["exclusion_reason"],
            "star_profile_id": row["star_profile_id"],
            "track_id": row["track_id"],
            "age_gyr": row["age_gyr"],
            "piecewise_success": row["piecewise_success"],
            "delta_global": row["delta_global"],
            "classification": row["classification"],
            "also_piecewise_not_converged": row["exclusion_reason"] == EXCLUSION_AGE and _is_false(row["piecewise_success"]),
            "reason": reasons[row["exclusion_reason"]],
        }
        for row in screening_rows if row["exclusion_reason"] != EXCLUSION_NONE
    ]
    if not excluded_rows:
        excluded_rows = [{"exclusion_reason": EXCLUSION_NONE, "star_profile_id": "", "track_id": "", "age_gyr": "",
                          "piecewise_success": "", "delta_global": "", "classification": "",
                          "also_piecewise_not_converged": "", "reason": "no snapshot was excluded"}]
    _write_csv(part3 / "excluded_snapshots.csv", excluded_rows)
    _write_json(part3 / "anomaly_rate_summary.json", summary)
    (part3 / "section_4_3_anomaly_screening.md").write_text(
        render_section_4_3(screening_rows, summary, coverage), encoding="utf-8")


def render_section_4_3(screening_rows: list[dict], summary: dict, coverage: str) -> str:
    table_lines = [
        "| Star/Profile ID | Mass | Age | Global \\(n\\) | Anomaly Score \\(\\delta_{global}\\) | Classification | Diagnostic Reason |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for row in screening_rows:
        if exclusion_reason(row["age_gyr"], row["piecewise_success"]) != EXCLUSION_NONE:
            continue
        table_lines.append(
            "| {star_profile_id} | \\({mass}\\,M_\\odot\\) | {age} Gyr | {n_global} | {delta_global} | {classification} | {reason} |".format(
                star_profile_id=row["star_profile_id"],
                mass=_fmt_float(row["mass_msun"]),
                age=f"{float(row['age_gyr']):.3e}" if float(row["age_gyr"]) < 0.001 else _fmt_float(row["age_gyr"]),
                n_global=_fmt_float(row["n_global"]),
                delta_global=_fmt_float(row["delta_global"]),
                classification=row["classification"],
                reason=row["diagnostic_reason"],
            )
        )

    return (
        "### 4.3 Anomaly Screening and Candidate Identification\n\n"
        "The anomaly screening stage was based on the master residual between the observed global "
        "polytropic structure and the amount of deviation explained by the five physical drivers. "
        "The anomaly score was defined as\n\n"
        "\\[\n"
        "\\delta_{global} = (n_{observed} - n_{base}) - \\sum \\langle \\Delta n_i \\rangle ,\n"
        "\\]\n\n"
        "where \\(n_{observed}\\) is the fitted global polytropic index, \\(n_{base}\\) is the expected "
        "reference polytropic index, and \\(\\sum \\langle \\Delta n_i \\rangle\\) is the combined "
        "contribution from radiation pressure, composition gradients, convection, nuclear energy "
        "generation, and degeneracy. A large local feature is therefore not automatically an anomaly. "
        "For example, the superadiabatic surface layer can produce a strong convective spike, but this "
        "feature is classified as normal when \\(\\Delta n_{conv}\\) accounts for it and leaves "
        "\\(\\delta_{global}\\approx0\\). In this implementation, a profile is screened as anomalous only "
        f"when \\(|\\delta_{{global}}|>{ANOMALY_THRESHOLD:.1f}\\), indicating residual structure beyond the "
        "noise threshold of the current five-driver model.\n\n"
        + "\n".join(table_lines)
        + "\n\n"
        + _anomaly_rate_paragraph(summary)
        + "\n\n"
        + _excluded_snapshots_section(screening_rows, summary)
        + "\n\n"
        + coverage
        + "\n\n"
        "This screening demonstrates the purpose of the anomaly score: to find the needle in the "
        "haystack. Most stars can be structurally unusual during early evolution or near the surface, "
        "but they are still normal when the five physical drivers explain the deviation. A true "
        "candidate anomaly would appear only as a profile with a large \\(|\\delta_{global}|\\), meaning "
        "that known thermodynamic and structural corrections are insufficient. Future work will apply "
        "the same pipeline to the proposed full MIST grid of approximately 50,000 stellar models to "
        "isolate the small fraction of stars, potentially around 1%, whose residuals suggest missing "
        "physics such as magnetic fields, rapid rotation, binary tides, or other effects not yet "
        "included in the present driver model.\n"
    )


PSI_STATUS = (
    "operational definition, not from a cited formula: shape-only similarity of ln(rho) on a common r/R grid, "
    "weighted by the reference mass shell x^2 rho, PSI = max(0, R * 2 s_c s_r / (s_c^2 + s_r^2)). Derived in "
    "Chapter 3 section 2.2. Model S only; Kepler LEGACY has no radial profile, so it has no PSI."
)


def _snapshot_nearest_age(job: Path, target_age_gyr: float) -> dict:
    snapshots = list_mesa_profiles(job)
    ages = [float(read_mesa_profile_header(snap["path"])["star_age"]) / 1e9 for snap in snapshots]
    best = int(np.argmin([abs(age - target_age_gyr) for age in ages]))
    return {**snapshots[best], "age_gyr": ages[best]}


def _external_validation(jobs: list[Path], validation_dir: Path) -> dict:
    """Chapter 3 external validation using stellar_analyzer.core.external_validation unchanged."""

    from stellar_analyzer.core.external_validation import (
        load_kepler_legacy_sample, validate_against_kepler_legacy, validate_pipeline_result,
    )

    initial_mass = {job: float(read_mesa_profile_header(list_mesa_profiles(job)[0]["path"])["initial_mass"])
                    for job in jobs}
    rows = []

    def nearest_track(mass: float) -> Path:
        return min(jobs, key=lambda job: (abs(initial_mass[job] - mass), job.name))

    solar_job = nearest_track(1.0)
    solar = _snapshot_nearest_age(solar_job, 4.57)
    solar_result = analyze_profile(load_mesa_web_job(solar_job, int(solar["profile_number"])))
    model_s = validate_pipeline_result(solar_result)["model_s"]
    rows.append({
        "reference": "Model S (Christensen-Dalsgaard et al. 1996)",
        "comparison_type": "radial density profile + global n",
        "computed_track": solar_job.name, "computed_initial_mass_msun": initial_mass[solar_job],
        "computed_profile_number": int(solar["profile_number"]), "computed_age_gyr": solar["age_gyr"],
        "benchmark_id": "Model S", "delta_n": model_s["delta_n"], "rms": model_s["rms"], "psi": model_s["psi"],
        "central_value_error": model_s["central_value_error"], "consistent": model_s["consistent"],
        "metric_meaning": "delta_n = n_global(MESA) - n_global(Model S, same fitter); rms = fractional RMS of "
                          "rho(r/R); central_value_error = relative central-pressure error",
        "reference_n_global": model_s["details"]["ssm_n_global"],
        "reference_n_global_native_grid": model_s["details"]["ssm_n_global_native_grid"],
        "reference_fit_grid": model_s["details"]["ssm_fit_grid"],
        "reference_rows": model_s["details"]["ssm_rows"],
    })

    for star in load_kepler_legacy_sample().itertuples(index=False):
        job = nearest_track(float(star.mass_msun))
        snapshot = _snapshot_nearest_age(job, float(star.age_gyr))
        result = analyze_profile(load_mesa_web_job(job, int(snapshot["profile_number"])))
        kepler = validate_against_kepler_legacy(
            mass_msun=result["input"]["mass"], teff_k=result["input"]["teff"], age_gyr=result["input"]["age"],
            kic=int(star.kic),
        ).to_dict()
        rows.append({
            "reference": "Kepler LEGACY (Silva Aguirre et al. 2017)",
            "comparison_type": "fundamental parameters (mass, age); no internal profile available",
            "computed_track": job.name, "computed_initial_mass_msun": initial_mass[job],
            "computed_profile_number": int(snapshot["profile_number"]), "computed_age_gyr": snapshot["age_gyr"],
            "benchmark_id": f"KIC {int(star.kic)}", "delta_n": kepler["delta_n"], "rms": kepler["rms"],
            "psi": kepler["psi"], "central_value_error": kepler["central_value_error"],
            "consistent": kepler["consistent"],
            "metric_meaning": "delta_n = fractional mass offset; rms = RMS of fractional mass/age offsets; "
                              "central_value_error = fractional age offset",
            "reference_n_global": "",
        })

    _write_csv(validation_dir / "external_validation.csv", rows)
    kepler_rows = [row for row in rows if row["benchmark_id"] != "Model S"]
    summary = {
        "module": "stellar_analyzer.core.external_validation (used unchanged)",
        "psi_status": PSI_STATUS,
        "model_s": {key: rows[0][key] for key in ("computed_track", "computed_profile_number", "computed_age_gyr",
                                                    "delta_n", "rms", "psi", "central_value_error", "consistent",
                                                    "reference_n_global", "reference_n_global_native_grid",
                                                    "reference_fit_grid", "reference_rows")}
        | {"consistency_threshold": model_s["details"]["consistency_threshold"]},
        "kepler_legacy": {
            "stars": len(kepler_rows),
            "consistent": sum(bool(row["consistent"]) for row in kepler_rows),
            "mean_abs_mass_offset": float(np.mean([abs(row["delta_n"]) for row in kepler_rows])),
            "mean_rms": float(np.mean([row["rms"] for row in kepler_rows])),
            "note": "parameter-level check only: the catalogue has no internal radial profiles",
        },
    }
    _write_json(validation_dir / "external_validation_summary.json", summary)
    return summary


def _optional_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _percent(rate: float | None) -> str:
    return "n/a" if rate is None else f"{100.0 * rate:.1f}%"


def _anomaly_rate_paragraph(summary: dict) -> str:
    rec = summary["reconciliation"]
    return (
        f"Over the {summary['eligible_snapshots']} eligible snapshots in the table above, "
        f"{summary['eligible_anomalies']} are classified as anomalous and {summary['eligible_normal']} as "
        f"normal under \\(|\\delta_{{global}}|>{ANOMALY_THRESHOLD:.1f}\\). The anomaly rate is computed only over "
        "snapshots that belong to neither exclusion group listed below, so its denominator is "
        f"\\(N_{{main}} = N_{{total}} - N_{{late}} - N_{{stuck}} = {rec['n_total']} - {rec['n_late']} - "
        f"{rec['n_stuck']} = {rec['n_main']}\\): {summary['eligible_anomalies']}/{rec['n_main']} = "
        f"{_percent(summary['anomaly_rate'])}."
    )


def _id_list(rows: list[dict], detail) -> str:
    return ", ".join(f"{row['star_profile_id']} ({detail(row)})" for row in rows) if rows else "none"


def _excluded_snapshots_section(screening_rows: list[dict], summary: dict) -> str:
    rec = summary["reconciliation"]
    age = summary["excluded"]["age_over_14_gyr"]
    piecewise = summary["excluded"]["piecewise_success_false"]
    without = summary["without_exclusions"]
    by_reason = {
        reason: [row for row in screening_rows if exclusion_reason(row["age_gyr"], row["piecewise_success"]) == reason]
        for reason in (EXCLUSION_AGE, EXCLUSION_PIECEWISE)
    }
    cap = summary.get("max_snapshots_per_job")
    sample = (f"up to {cap} evenly spaced snapshots per track from the snapshots aged 14 Gyr or less, and up to "
              f"{cap} evenly spaced snapshots per track from those older than 14 Gyr"
              if cap else "every snapshot of every track")
    lines = [
        "#### Excluded snapshots",
        "",
        f"The screened sample contains \\(N_{{total}} = {rec['n_total']}\\) snapshots ({sample}). Snapshots in "
        "either exclusion group below are reported here as their own line item, with their IDs, and are not "
        "part of the table or the anomaly rate above. A snapshot that falls in both groups is counted once, "
        "under age (age is checked first).",
        "",
        "| Exclusion group | `exclusion_reason` | Count | Reason |",
        "| :--- | :--- | :---: | :--- |",
        f"| Age > {AGE_LIMIT_GYR:g} Gyr (\\(N_{{late}}\\)) | `{EXCLUSION_AGE}` | {age['count']} | {AGE_EXCLUSION_REASON} |",
        f"| Piecewise fit not converged, success=False (\\(N_{{stuck}}\\)) | `{EXCLUSION_PIECEWISE}` | "
        f"{piecewise['count']} | {PIECEWISE_EXCLUSION_REASON} |",
        "",
        f"Reconciliation: \\(N_{{total}} = N_{{main}} + N_{{late}} + N_{{stuck}}\\), i.e. {rec['n_total']} = "
        f"{rec['n_main']} + {rec['n_late']} + {rec['n_stuck']}.",
        "",
        f"Age > {AGE_LIMIT_GYR:g} Gyr ({age['count']}): "
        + _id_list(by_reason[EXCLUSION_AGE], lambda row: f"{float(row['age_gyr']):.2f} Gyr") + ".",
        "",
        f"Piecewise fit not converged ({piecewise['count']}): "
        + _id_list(by_reason[EXCLUSION_PIECEWISE],
                   lambda row: f"\\(\\delta_{{global}}={_fmt_float(row['delta_global'])}\\)") + ".",
        "",
    ]
    if rec["overlap_count"]:
        lines += [
            f"Age-excluded snapshots that also had a non-converged piecewise fit, counted only under age "
            f"({rec['overlap_count']}): " + ", ".join(rec["overlap_star_profile_ids"]) + ".",
            "",
        ]
    else:
        lines += ["No screened snapshot falls in both groups.", ""]
    if age["not_analysed"]:
        lines += [
            f"{len(age['not_analysed'])} age-excluded snapshot(s) could not be analysed at all and are listed in "
            "`anomaly_screening.csv` as \"Not analysed\": " + ", ".join(age["not_analysed"])
            + ". They count in \\(N_{late}\\) but not in the sensitivity rate below.",
            "",
        ]
    dups = summary.get("duplicates_dropped_before_sampling")
    if dups and dups["count"]:
        lines += [
            f"Before sampling, {dups['count']} snapshot(s) were dropped as copies of a snapshot of an earlier "
            f"track ({dups['aged_14_gyr_or_less']} aged {AGE_LIMIT_GYR:g} Gyr or less, {dups['older_than_14_gyr']} "
            "older): "
            + "; ".join(f"{track} {info['count']} (copies of {', '.join(info['duplicate_of'])})"
                        for track, info in dups["per_track"].items())
            + f". {DUPLICATE_SNAPSHOT_REASON} The list is `duplicate_snapshots.csv`.",
            "",
        ]
    pool = age.get("track_pool")
    if pool and pool["count"]:
        lines += [
            "Across every snapshot of the analysed tracks, before the per-track subsample, "
            f"{pool['count']} are older than {AGE_LIMIT_GYR:g} Gyr: "
            + "; ".join(f"{track} {counts['older_than_14_gyr']} of {counts['total_snapshots']}"
                        for track, counts in pool["per_track"].items() if counts["older_than_14_gyr"])
            + ".",
            "",
        ]
    stuck_pool = piecewise.get("track_pool")
    if stuck_pool:
        stuck_line = (
            f"Across every snapshot aged {AGE_LIMIT_GYR:g} Gyr or less of the analysed tracks, before the per-track "
            f"subsample, {stuck_pool['count']} of {stuck_pool['analysed_snapshots']} piecewise fits are flagged "
            "success=False"
        )
        if stuck_pool["snapshots"]:
            stuck_line += ": " + "; ".join(
                f"{snap['track_id']} profile {snap['profile_number']} ({snap['message']})"
                for snap in stuck_pool["snapshots"])
        if stuck_pool["not_analysed"]:
            stuck_line += f"; {stuck_pool['not_analysed']} snapshot(s) could not be analysed"
        stuck_line += ". This track-pool count is context only and not part of the reconciliation."
        lines += [stuck_line, ""]
    sensitivity = (
        f"Sensitivity check: with both excluded groups included, {without['anomalies']} of "
        f"{without['snapshots']} screened snapshots are anomalous ({_percent(without['anomaly_rate'])})"
    )
    if without["analysis_failures"]:
        sensitivity += f", leaving out the {without['analysis_failures']} that could not be analysed"
    sensitivity += (
        f", against {summary['eligible_anomalies']} of {summary['eligible_snapshots']} "
        f"({_percent(summary['anomaly_rate'])}) with the exclusions applied."
    )
    lines.append(sensitivity)
    return "\n".join(lines)


def _clean_output(output: Path) -> None:
    if output.exists():
        resolved = output.resolve()
        if resolved.parent != PROJECT_ROOT.resolve() or resolved.name != "paper_report_data":
            raise ValueError(f"Refusing to replace unexpected output directory: {resolved}")
        shutil.rmtree(resolved)
    output.mkdir(parents=True)


def _reference_record() -> dict:
    record = {
        "title_en": "Development of a Computational System for Stellar Structure Analysis and Anomaly Detection Using Polytropic Indices and Machine Learning",
        "reference_file": PAPER_REFERENCE.name,
        "reference_available": PAPER_REFERENCE.exists(),
        "reference_pages": 43,
        "method_pages": "18-42",
        "objectives_pages": "3-4",
    }
    if PAPER_REFERENCE.exists():
        record.update({"sha256": _sha256(PAPER_REFERENCE), "size_bytes": PAPER_REFERENCE.stat().st_size})
    return record


def _native_profile(model) -> dict[str, np.ndarray]:
    """The model's own radial grid in CGS, cleaned but not resampled."""

    arrays, metadata = _as_profile_dict(model)
    return _sort_and_deduplicate(convert_to_cgs(arrays, metadata))


def _alternative_grid_fits(native: dict[str, np.ndarray], teff: float, points: int = 500) -> dict:
    """Refit n_global on 500-point grids uniform in log r and in enclosed mass.

    Both grids are built on the model's native profile (density interpolated
    linearly in r), so they differ from the analysis grid only in where the
    points are placed: log r and mass both put more points in the core.
    """

    radius = np.asarray(native["radius"], dtype=float)
    rho = np.asarray(native["rho"], dtype=float)
    mass = np.asarray(native["mass_enclosed"], dtype=float)
    r_max = float(radius.max())
    grids = {
        "log_r": np.geomspace(max(float(radius.min()), 1e-4 * r_max), r_max, points),
        "uniform_mass": np.interp(np.linspace(float(mass.min()), float(mass.max()), points), mass, radius),
    }
    return {name: fit_global_polytrope(grid, np.interp(grid, radius, rho), teff) for name, grid in grids.items()}


def _bootstrap_profile(task: tuple[str, int, int, int]) -> dict:
    job_text, profile_number, resamples, seed = task
    result = analyze_profile(load_mesa_web_job(Path(job_text), profile_number))
    profile = result["profile"]
    summary = bootstrap_global_n(
        np.asarray(profile["radius"]), np.asarray(profile["rho"]),
        float(result["input"]["teff"]), resamples, seed + profile_number,
    )
    summary.pop("samples")
    return {"track_id": Path(job_text).name, "profile": profile_number, **summary}


def _bootstrap_evidence(snapshots: list[dict], resamples: int, seed: int) -> list[dict]:
    if resamples > 0:
        tasks = [(str(item["_job"]), int(item["profile_number"]), resamples, seed) for item in snapshots]
        done: dict[tuple, dict] = {}
        if BOOTSTRAP_PARTIAL.exists():
            for line in BOOTSTRAP_PARTIAL.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    done[(row["track_id"], row["profile"], row["requested_resamples"], row["_base_seed"])] = row

        def key(task):
            return (Path(task[0]).name, task[1], task[2], task[3])

        for attempt in range(3):
            pending = [task for task in tasks if key(task) not in done]
            if not pending:
                break
            print(f"  bootstrap: {len(pending)} of {len(tasks)} profiles to run (attempt {attempt + 1})", flush=True)
            try:
                with ProcessPoolExecutor(max_workers=min(len(pending), 8)) as executor:
                    futures = {executor.submit(_bootstrap_profile, task): task for task in pending}
                    for future in as_completed(futures):
                        row = {**future.result(), "_base_seed": futures[future][3]}
                        done[key(futures[future])] = row
                        BOOTSTRAP_PARTIAL.parent.mkdir(parents=True, exist_ok=True)
                        with BOOTSTRAP_PARTIAL.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(row) + "\n")
            except BrokenProcessPool as error:
                print(f"  bootstrap worker died ({error}); retrying remaining profiles", flush=True)
        missing = [task for task in tasks if key(task) not in done]
        if missing:
            raise RuntimeError(f"Bootstrap failed for {len(missing)} profiles after retries")
        rows = [{k: v for k, v in done[key(task)].items() if k != "_base_seed"} for task in tasks]
        _write_json(BOOTSTRAP_CACHE, {
            "jobs": sorted({_display_path(Path(item["_job"])) for item in snapshots}), "results": rows,
        })
        return rows
    if BOOTSTRAP_CACHE.exists():
        cached = json.loads(BOOTSTRAP_CACHE.read_text(encoding="utf-8"))
        expected = sorted({_display_path(Path(item["_job"])) for item in snapshots})
        cached_jobs = cached.get("jobs", [cached.get("job")])
        return cached["results"] if cached_jobs == expected else []
    return []


def build(
    job: Path,
    output: Path,
    bootstrap_resamples: int = 0,
    bootstrap_seed: int = 42,
    extra_jobs: list[Path] | None = None,
    max_snapshots_per_job: int | None = None,
) -> None:
    _clean_output(output)
    training_status = _training_status()
    if training_status["pinn_trained"]:
        split = (training_status.get("metrics") or {}).get("split_sizes", {})
        pinn_note = (
            "- The PINN checkpoint metrics in `machine_learning/training_readiness.json` are read from the\n"
            f"  saved checkpoint (train/validation/test = {split.get('train')}/{split.get('validation')}/"
            f"{split.get('test')} snapshots); nothing is re-derived or synthesized."
        )
    else:
        pinn_note = "- The PINN is not trained; no synthetic training result is presented as evidence."
    (output / "README.md").write_text(
        """# Paper Report Data

This directory is generated from the bundled MESA-Web tracks by:

```powershell
.venv\\Scripts\\python.exe scripts\\build_paper_report_data.py
```

The numbered folders follow all of Chapter 3 on PDF pages 18-42 of the provided
research-paper reference. `METHOD_TRACEABILITY.csv` maps each method to its
evidence, and `MANIFEST.csv` records file sizes and SHA-256 checksums.

Important interpretation notes:

- The validation summary reports the actual number of tracks and profiles. It
  never substitutes evolutionary tables or synthetic profiles for MESA radial data.
{pinn_note}
- Hydrostatic failures are retained as findings rather than silently removed.
- Snapshots older than 14 Gyr (older than the universe; mostly the 0.8 Msun
  tracks, which MESA-Web keeps evolving past that age) and snapshots whose piecewise fit is flagged success=False are excluded from
  the Section 4.3 anomaly rate (age first when a snapshot is in both groups).
  Both groups are reported as their own line item (count, reason, IDs) in
  Section 4.3, `03_part3_global_comparison/excluded_snapshots.csv` and
  `anomaly_rate_summary.json`; `anomaly_screening.csv` keeps every screened
  snapshot with an `exclusion_reason` column, never dropped silently.
- Radiation uncertainty uses a recorded 1% input-error assumption. Seeded
  bootstrap summaries record completion and successful-fit rates per profile.
""".replace("{pinn_note}", pinn_note),
        encoding="utf-8",
    )
    jobs, duplicate_jobs = deduplicate_mesa_jobs([job, *(extra_jobs or [])])
    for dropped, kept in duplicate_jobs.items():
        print(f"  skipped {dropped}: identical inlist to {kept} (duplicate run)")
    initial_center_h1 = {}
    for source_job in jobs:
        first = min(list_mesa_profiles(source_job), key=lambda snap: snap["model_number"])
        initial_center_h1[str(source_job)] = float(read_mesa_profile_header(first["path"])["center_h1"])

    def _star_age_gyr(profile_path: str) -> float:
        # header line 3 holds values for the column names on header line 2;
        # star_age (years) is column index 4 (0-based). Cheap text peek,
        # avoids loading the full radial-array profile just to check age.
        with open(profile_path, "r", encoding="utf-8", errors="replace") as handle:
            handle.readline()
            handle.readline()
            values = handle.readline().split()
        return float(values[4]) / 1e9

    def _subsample(job_snapshots: list[dict]) -> list[dict]:
        if max_snapshots_per_job is None or len(job_snapshots) <= max_snapshots_per_job:
            return job_snapshots
        # evenly-spaced subsample across the evolutionary sequence, always including endpoints
        idx = np.linspace(0, len(job_snapshots) - 1, max_snapshots_per_job).round().astype(int)
        return [job_snapshots[i] for i in sorted(set(idx.tolist()))]

    age_exclusions: list[dict] = []
    late_snapshots: list[dict] = []
    in_range_pool: list[dict] = []
    # Jobs with different inlists can still save the same model (one star run at two
    # profile cadences). Keep the first track's copy only, as training_data.py does, so
    # no snapshot is screened or counted twice; the copies are reported, not hidden.
    seen_profiles: dict[str, tuple[str, int]] = {}
    duplicate_snapshots: list[dict] = []

    def _drop_duplicates(source_job: Path, job_snapshots: list[dict]) -> list[dict]:
        kept = []
        for snap in job_snapshots:
            key = mesa_profile_fingerprint(snap["path"])
            if key in seen_profiles:
                first_track, first_profile = seen_profiles[key]
                duplicate_snapshots.append({
                    "track_id": source_job.name, "profile_number": int(snap["profile_number"]),
                    "model_number": int(snap["model_number"]), "age_gyr": _star_age_gyr(snap["path"]),
                    "duplicate_of_track_id": first_track, "duplicate_of_profile_number": first_profile,
                })
                continue
            seen_profiles[key] = (source_job.name, int(snap["profile_number"]))
            kept.append(snap)
        if len(kept) < len(job_snapshots):
            print(f"  {source_job.name}: dropped {len(job_snapshots) - len(kept)}/{len(job_snapshots)} snapshots "
                  "already present in an earlier track")
        return kept

    def _select(source_job: Path) -> list[dict]:
        job_snapshots = _drop_duplicates(
            source_job, sorted(list_mesa_profiles(source_job), key=lambda snap: snap["model_number"]))
        ages = {snap["profile_number"]: _star_age_gyr(snap["path"]) for snap in job_snapshots}
        if any(age < 0.0 for age in ages.values()):
            raise ValueError(f"{source_job.name}: negative star_age in a MESA profile header")
        # Some MESA-Web tracks run evolution far past a physically observable
        # star's current age (the 0.8 Msun tracks reach tens of Gyr). The pipeline models present-day observed stars and
        # rejects age > 14 Gyr (universe age). Those snapshots are excluded from
        # the Part 1-3 tables and reported as their own line item in Section 4.3,
        # never silently: the same evenly spaced per-track subsample is drawn from
        # them and screened, so N_total = N_main + N_late + N_stuck holds.
        in_range = [snap for snap in job_snapshots if ages[snap["profile_number"]] <= AGE_LIMIT_GYR]
        over_age_snaps = [snap for snap in job_snapshots if ages[snap["profile_number"]] > AGE_LIMIT_GYR]
        over_age = [ages[snap["profile_number"]] for snap in over_age_snaps]
        if over_age:
            print(f"  {source_job.name}: excluded {len(over_age)}/{len(job_snapshots)} snapshots older than "
                  f"{AGE_LIMIT_GYR:g} Gyr")
        age_exclusions.append({
            "track_id": source_job.name,
            "initial_mass_msun": float(read_mesa_profile_header(job_snapshots[0]["path"])["initial_mass"]),
            "total_snapshots": len(job_snapshots),
            "duplicates_dropped": sum(row["track_id"] == source_job.name for row in duplicate_snapshots),
            "count": len(over_age),
            "oldest_excluded_age_gyr": max(over_age) if over_age else "",
        })
        late_snapshots.extend(dict(snap, _job=str(source_job)) for snap in _subsample(over_age_snaps))
        in_range_pool.extend(dict(snap, _job=str(source_job)) for snap in in_range)
        return _subsample(in_range)

    snapshots = [
        dict(snapshot, _job=str(source_job))
        for source_job in jobs
        for snapshot in _select(source_job)
    ]
    if not snapshots:
        raise ValueError("No MESA profiles found in the requested jobs")
    bootstrap_rows = _bootstrap_evidence(snapshots, bootstrap_resamples, bootstrap_seed)

    _write_json(output / "00_reference" / "paper_reference.json", _reference_record())

    source_rows: list[dict] = []
    global_rows: list[dict] = []
    quality_rows: list[dict] = []
    global_fit_rows: list[dict] = []
    piecewise_rows: list[dict] = []
    local_rows: list[dict] = []
    deviation_rows: list[dict] = []
    contribution_rows: list[dict] = []
    residual_rows: list[dict] = []
    uncertainty_rows: list[dict] = []
    driver_uncertainty_rows: list[dict] = []
    local_n_uncertainty_rows: list[dict] = []
    internal_consistency_rows: list[dict] = []
    radial_driver_rows: list[dict] = []
    grid_sensitivity_rows: list[dict] = []
    screening_order: dict[str, tuple[int, int]] = {}
    job_index = {str(j): i for i, j in enumerate(jobs)}

    for snapshot in snapshots:
        source_job = Path(snapshot["_job"])
        profile_number = int(snapshot["profile_number"])
        model = load_mesa_web_job(source_job, profile_number)
        result = analyze_profile(model)
        metadata = model.metadata
        profile = {key: np.asarray(value, dtype=float) for key, value in result["profile"].items()}
        star_id = _star_id(job_index[snapshot["_job"]], snapshot)
        screening_order[star_id] = (job_index[snapshot["_job"]], int(snapshot["model_number"]))

        source_path = Path(snapshot["path"])
        stage = classify_evolution_stage(metadata, initial_center_h1[snapshot["_job"]])
        source_rows.append(
            {
                "star_id": star_id,
                "track_id": source_job.name,
                "source": "MESA-Web",
                "model_version": str(metadata.get("version_number", "unknown")),
                "profile_number": profile_number,
                "model_number": int(snapshot["model_number"]),
                "mass_msun": float(metadata["star_mass"]),
                "initial_mass_msun": float(metadata["initial_mass"]),
                "metallicity": float(metadata["initial_z"]),
                "age_years": float(metadata["star_age"]),
                "evolution_stage": stage,
                "priority": int(snapshot["priority"]),
                "source_file": _display_path(source_path),
                "size_bytes": source_path.stat().st_size,
                "sha256": _sha256(source_path),
                "usage_rights": "User-generated MESA-Web output for research use; cite MESA and MESA-Web",
            }
        )
        global_rows.append(
            {
                "star_id": star_id,
                "model_number": int(metadata["model_number"]),
                "mass_msun": float(metadata["star_mass"]),
                "radius_rsun": float(metadata["photosphere_r"]),
                "teff_k": float(metadata["teff"]),
                "luminosity_lsun": float(metadata["photosphere_l"]),
                "age_years": float(metadata["star_age"]),
                "initial_z": float(metadata["initial_z"]),
                "evolution_stage": stage,
                "n_points_raw": int(metadata["num_zones"]),
                "n_points_processed": len(profile["radius"]),
            }
        )

        profile_frame = pd.DataFrame(
            {
                "star_id": star_id,
                "radius_fraction": profile["radius_fraction"],
                "radius_cm": profile["radius"],
                "mass_enclosed_g": profile["mass_enclosed"],
                "density_g_cm3": profile["rho"],
                "pressure_dyn_cm2": profile["pressure"],
                "temperature_k": profile["temperature"],
                "mean_molecular_weight": profile["mu"],
                "epsilon_erg_g_s": profile["epsilon"],
                "grad_ad": profile["grad_ad"],
                "grad_rad": profile["grad_rad"],
            }
        )
        profile_path = output / "01_part1_polytropic_indices" / "profiles" / f"{star_id}.csv"
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        profile_frame.to_csv(profile_path, index=False)

        quality_rows.append(
            {
                "star_id": star_id,
                "radius_monotonic": bool(np.all(np.diff(profile["radius"]) > 0)),
                "min_dr_cm": float(np.min(np.diff(profile["radius"]))),
                "density_positive": bool(np.all(profile["rho"] > 0)),
                "pressure_positive": bool(np.all(profile["pressure"] > 0)),
                "temperature_positive": bool(np.all(profile["temperature"] > 0)),
                # Native-grid check of the input model (integrated-pressure form).
                "hydrostatic_ok_5_percent": bool(result["preprocessing"]["hydrostatic_ok"]),
                "hydrostatic_median_relative_error": float(result["preprocessing"]["hydrostatic_median_relative_error"]),
                "hydrostatic_max_relative_error": float(result["preprocessing"]["hydrostatic_max_relative_error"]),
                # Same test on the 500-point uniform grid the analysis uses.
                "regrid_hydrostatic_ok": bool(result["preprocessing"]["regrid_hydrostatic_ok"]),
                "regrid_hydrostatic_median_relative_error": float(result["preprocessing"]["regrid_hydrostatic_median_relative_error"]),
                "regrid_hydrostatic_max_relative_error": float(result["preprocessing"]["regrid_hydrostatic_max_relative_error"]),
                "issues": " | ".join(result["preprocessing"]["issues"]),
            }
        )

        global_fit_rows.append({"star_id": star_id, **result["global_fit"]})
        native = _native_profile(model)
        native_fit = fit_global_polytrope(native["radius"], native["rho"], float(result["input"]["teff"]))
        alternative_fits = _alternative_grid_fits(native, float(result["input"]["teff"]))
        n_uniform = float(result["global_fit"]["n_global"])
        delta_global_uniform = float(result["residual"]["delta_global"])
        grid_row = {
            "star_id": star_id,
            "evolution_stage": stage,
            "n_points_native": int(native["radius"].size),
            "n_global_uniform_500": n_uniform,
            "n_global_native_grid": float(native_fit.n_global),
            "delta_n_native_minus_uniform": float(native_fit.n_global - n_uniform),
            "uniform_at_bound": bool(result["global_fit"]["at_bound"]),
            "native_at_bound": bool(native_fit.at_bound),
        }
        # Anomaly verdict per grid: delta_global = (n_obs - n_base) - sum(<delta_n_i>),
        # so swapping the grid used for n_obs shifts delta_global by the change in
        # n_global. The driver terms are kept from the analysis grid.
        verdicts = {"uniform_r": abs(delta_global_uniform) > ANOMALY_THRESHOLD}
        for grid_name, fit in (*alternative_fits.items(), ("native", native_fit)):
            if grid_name != "native":
                grid_row[f"n_global_{grid_name}_500"] = float(fit.n_global)
                grid_row[f"{grid_name}_at_bound"] = bool(fit.at_bound)
            shifted = delta_global_uniform + float(fit.n_global) - n_uniform
            grid_row[f"delta_global_{grid_name}"] = shifted
            verdicts[grid_name] = abs(shifted) > ANOMALY_THRESHOLD
        grid_row["delta_global_uniform_r"] = delta_global_uniform
        for grid_name, anomalous in verdicts.items():
            grid_row[f"anomalous_{grid_name}"] = bool(anomalous)
        grid_row["anomaly_grid_count"] = int(sum(verdicts.values()))
        grid_row["anomaly_verdict_robust"] = len(set(verdicts.values())) == 1
        grid_sensitivity_rows.append(grid_row)
        piecewise_rows.append({"star_id": star_id, **result["piecewise_fit"]})
        local_rows.extend(
            {
                "star_id": star_id,
                "radius_fraction": radius_fraction,
                "n_local": n_local,
            }
            for radius_fraction, n_local in zip(profile["radius_fraction"], result["n_local"])
        )

        factors = result["deviation_factors"]
        deviation_rows.append({"star_id": star_id, **factors})
        contributions = result["contribution_percent"]
        contribution_rows.extend(
            {
                "star_id": star_id,
                "driver": name,
                "delta_n": float(value),
                "absolute_contribution_percent": contributions[name],
            }
            for name, value in factors.items()
        )
        residual_rows.append(
            {
                "star_id": star_id,
                "n_global_observed": result["global_fit"]["n_global"],
                "n_base": result["global_fit"]["n_global"] - result["residual"]["delta_n_obs"],
                "delta_n_observed": result["residual"]["delta_n_obs"],
                "delta_n_theory": result["residual"]["delta_n_theory"],
                "delta_global": result["residual"]["delta_global"],
                "anomaly_threshold": result["residual"]["anomaly_threshold"],
                "status": result["status"],
            }
        )

        n_local = np.asarray(result["n_local"], dtype=float)
        finite_local = np.isfinite(n_local)
        mean_local = float(np.trapezoid(n_local[finite_local], profile["radius_fraction"][finite_local]))
        internal_consistency_rows.append(
            {
                "star_id": star_id,
                "n_global": result["global_fit"]["n_global"],
                "radial_mean_n_local": mean_local,
                "absolute_global_local_difference": abs(result["global_fit"]["n_global"] - mean_local),
                "chi2_global": result["global_fit"]["reduced_chi2"],
                "chi2_piecewise": result["piecewise_fit"]["chi2_piecewise"],
                "piecewise_improves_fit": result["piecewise_fit"]["chi2_piecewise"] < result["global_fit"]["reduced_chi2"],
            }
        )

        radius = profile["radius"]
        radius_fraction = profile["radius_fraction"]
        rho_profile = profile["rho"]
        temperature_profile = profile["temperature"]
        gas_pressure_profile = rho_profile * K_B_CGS * temperature_profile / (np.clip(profile["mu"], 0.1, None) * M_P_CGS)
        beta_profile = np.clip(gas_pressure_profile / np.maximum(profile["pressure"], 1e-99), 1e-6, 1.0)
        dlnrho_dr = np.gradient(np.log(np.clip(rho_profile, 1e-300, None)), radius, edge_order=2)
        h_rho = np.clip(1.0 / np.maximum(np.abs(dlnrho_dr), 1e-30), 0.0, np.nanmax(radius)) / np.nanmax(radius)
        tau_dyn = np.sqrt(np.maximum(radius**3 / (G_CGS * np.maximum(profile["mass_enclosed"], 1e-99)), 1e-30))
        tau_conv = 2.0 * tau_dyn * np.clip(1.0 - radius_fraction, 0.05, 1.0)
        radial_drivers = {
            "delta_n_rad": calculate_delta_n_rad(beta_profile, temperature_profile, rho_profile),
            "delta_n_mu": calculate_delta_n_mu(profile["mu"], radius_fraction, h_rho),
            "delta_n_conv": calculate_delta_n_conv(profile["grad_rad"], profile["grad_ad"], tau_conv, tau_dyn),
            "delta_n_deg": calculate_delta_n_deg(temperature_profile, rho_profile, X_fraction=0.70),
        }
        delta_n_nuc = calculate_delta_n_nuc(profile["epsilon"], rho_profile, radius)
        radial_driver_rows.extend(
            {
                "star_id": star_id,
                "radius_fraction": float(radius_fraction[index]),
                "beta": float(beta_profile[index]),
                "density_g_cm3": float(rho_profile[index]),
                "temperature_k": float(temperature_profile[index]),
                "mean_molecular_weight": float(profile["mu"][index]),
                "grad_ad": float(profile["grad_ad"][index]),
                "grad_rad": float(profile["grad_rad"][index]),
                "epsilon_erg_g_s": float(profile["epsilon"][index]),
                "delta_n_rad": float(radial_drivers["delta_n_rad"][index]),
                "delta_n_mu": float(radial_drivers["delta_n_mu"][index]),
                "delta_n_conv": float(radial_drivers["delta_n_conv"][index]),
                "delta_n_nuc_global": float(delta_n_nuc),
                "delta_n_deg": float(radial_drivers["delta_n_deg"][index]),
            }
            for index in range(len(radius_fraction))
        )

        center = 0
        rho = float(profile["rho"][center])
        temperature = float(profile["temperature"][center])
        gas_pressure = rho * 1.380649e-16 * temperature / (float(profile["mu"][center]) * 1.67262192369e-24)
        beta = float(np.clip(gas_pressure / profile["pressure"][center], 1e-6, 1.0))
        propagated = propagate_delta_n_rad_error(
            beta,
            temperature,
            rho,
            sigma_beta=0.01 * beta,
            sigma_T=0.01 * temperature,
            sigma_rho=0.01 * rho,
        )
        uncertainty_rows.append(
            {
                "star_id": star_id,
                "sample_location": "innermost_processed_layer",
                "assumed_relative_input_uncertainty": 0.01,
                "beta": beta,
                "temperature_k": temperature,
                "density_g_cm3": rho,
                **propagated,
            }
        )

        mu_center = float(profile["mu"][center])
        radius_fraction_safe = np.maximum(radius_fraction, np.nanmax(radius_fraction) * 1e-9)
        dlnmu_dlnr_profile = np.gradient(
            np.log(np.clip(profile["mu"], 1e-12, None)), np.log(radius_fraction_safe), edge_order=2
        )
        dlnmu_dlnr_center = float(dlnmu_dlnr_profile[center])
        h_rho_center = float(h_rho[center])
        mu_propagated = propagate_delta_n_mu_error(
            dlnmu_dlnr_center, h_rho_center,
            sigma_dlnmu_dlnr=0.01 * abs(dlnmu_dlnr_center), sigma_H_rho=0.01 * h_rho_center,
        )

        grad_center = float(profile["grad_rad"][center])
        grad_ad_center = float(profile["grad_ad"][center])
        tau_conv_center = float(tau_conv[center])
        tau_dyn_center = float(tau_dyn[center])
        conv_propagated = propagate_delta_n_conv_error(
            grad_center, grad_ad_center, tau_conv_center, tau_dyn_center,
            sigma_grad=0.01 * abs(grad_center), sigma_grad_ad=0.01 * abs(grad_ad_center),
            sigma_tau_conv=0.01 * tau_conv_center, sigma_tau_dyn=0.01 * tau_dyn_center,
        )

        deg_propagated = propagate_delta_n_deg_error(
            temperature, rho, 0.70,
            sigma_T=0.01 * temperature, sigma_rho=0.01 * rho, sigma_X_fraction=0.01 * 0.70,
        )

        epsilon_profile = profile["epsilon"]
        nuc_propagated = propagate_delta_n_nuc_error(
            epsilon_profile, rho_profile, radius,
            sigma_epsilon=0.01 * float(np.nanmax(np.abs(epsilon_profile))),
            sigma_rho=0.01 * float(np.nanmedian(rho_profile)),
            sigma_r=0.01 * float(np.nanmax(radius)),
        )
        # The additive-offset estimate above shifts every zone by 1% of the
        # peak epsilon, which inflates the envelope and overstates sigma; the
        # relative (per-zone multiplicative) Monte Carlo is the reported value.
        nuc_relative = propagate_delta_n_nuc_error_relative(
            epsilon_profile, rho_profile, radius, relative_uncertainty=0.01, draws=500, seed=bootstrap_seed,
        )

        # Full radial propagation: the radial drivers enter the anomaly score as
        # mass-weighted averages over every zone, so each is propagated over the
        # whole profile (independent per-zone and zone-correlated 1% errors).
        mass_weights = np.abs(np.gradient(profile["mass_enclosed"], edge_order=2))
        radial_kwargs = {"relative_uncertainty": 0.01, "draws": 500, "seed": bootstrap_seed}
        rad_radial = propagate_weighted_driver_error(
            lambda beta, T, rho: calculate_delta_n_rad(np.clip(beta, 1e-6, 1.0), T, rho),
            {"beta": beta_profile, "T": temperature_profile, "rho": rho_profile}, mass_weights, **radial_kwargs,
        )
        mu_radial = propagate_weighted_driver_error(
            lambda mu, H_rho: calculate_delta_n_mu(mu, radius_fraction, H_rho),
            {"mu": profile["mu"], "H_rho": h_rho}, mass_weights, **radial_kwargs,
        )
        conv_radial = propagate_weighted_driver_error(
            calculate_delta_n_conv,
            {"grad": profile["grad_rad"], "grad_ad": profile["grad_ad"], "tau_conv": tau_conv, "tau_dyn": tau_dyn},
            mass_weights, **radial_kwargs,
        )
        deg_radial = propagate_weighted_driver_error(
            lambda T, rho, X_fraction: calculate_delta_n_deg(T, rho, X_fraction=float(X_fraction)),
            {"T": temperature_profile, "rho": rho_profile, "X_fraction": 0.70}, mass_weights, **radial_kwargs,
        )

        driver_uncertainty_rows.append(
            {
                "star_id": star_id,
                "assumed_relative_input_uncertainty": 0.01,
                "monte_carlo_draws": 500,
                "delta_n_rad": rad_radial["base"],
                "sigma_delta_n_rad": rad_radial["sigma"],
                "sigma_delta_n_rad_correlated": rad_radial["sigma_correlated"],
                "delta_n_mu": mu_radial["base"],
                "sigma_delta_n_mu": mu_radial["sigma"],
                "sigma_delta_n_mu_correlated": mu_radial["sigma_correlated"],
                "delta_n_conv": conv_radial["base"],
                "sigma_delta_n_conv": conv_radial["sigma"],
                "sigma_delta_n_conv_correlated": conv_radial["sigma_correlated"],
                "delta_n_deg": deg_radial["base"],
                "sigma_delta_n_deg": deg_radial["sigma"],
                "sigma_delta_n_deg_correlated": deg_radial["sigma_correlated"],
                "delta_n_rad_center": propagated["delta_n_rad"],
                "sigma_delta_n_rad_center": propagated["sigma_delta_n_rad"],
                "delta_n_mu_center": mu_propagated["base"],
                "sigma_delta_n_mu_center": mu_propagated["sigma"],
                "delta_n_conv_center": conv_propagated["base"],
                "sigma_delta_n_conv_center": conv_propagated["sigma"],
                "delta_n_deg_center": deg_propagated["base"],
                "sigma_delta_n_deg_center": deg_propagated["sigma"],
                "delta_n_nuc": nuc_propagated["base"],
                "sigma_delta_n_nuc": nuc_relative["sigma"],
                "sigma_delta_n_nuc_correlated": nuc_relative["sigma_correlated"],
                "sigma_delta_n_nuc_additive_offset": nuc_propagated["sigma"],
            }
        )

        sample_idx = np.linspace(0, len(radius) - 1, min(50, len(radius))).astype(int)
        sigma_local_n = propagate_local_n_error(
            profile["pressure"][sample_idx], rho_profile[sample_idx], radius[sample_idx],
            sigma_pressure=0.01 * profile["pressure"][sample_idx], sigma_rho=0.01 * rho_profile[sample_idx],
        )
        n_local_sampled = np.asarray(result["n_local"], dtype=float)[sample_idx]
        local_n_uncertainty_rows.extend(
            {
                "star_id": star_id,
                "radius_fraction": float(radius_fraction[i]),
                "n_local": float(n_local_sampled[k]),
                "sigma_n_local": float(sigma_local_n[k]),
            }
            for k, i in enumerate(sample_idx)
        )

    part1 = output / "01_part1_polytropic_indices"
    part2 = output / "02_part2_physical_deviations"
    part3 = output / "03_part3_global_comparison"
    part4 = output / "04_part4_computational_implementation"
    _write_csv(part1 / "source_manifest.csv", source_rows)
    _write_csv(part1 / "global_parameters.csv", global_rows)
    _write_csv(part1 / "quality_checks.csv", quality_rows)
    _write_csv(part1 / "global_fits.csv", global_fit_rows)
    _write_csv(part1 / "piecewise_fits.csv", piecewise_rows)
    _write_csv(part1 / "grid_sensitivity.csv", grid_sensitivity_rows)
    _write_csv(part1 / "local_indices.csv", local_rows)
    _write_csv(part1 / "internal_consistency.csv", internal_consistency_rows)
    _write_csv(part2 / "radial_deviation_profiles.csv", radial_driver_rows)
    _write_csv(part2 / "deviation_summary.csv", deviation_rows)
    _write_csv(part2 / "radiation_error_propagation.csv", uncertainty_rows)
    _write_csv(part2 / "driver_error_propagation.csv", driver_uncertainty_rows)
    _write_csv(part1 / "local_n_error_propagation.csv", local_n_uncertainty_rows)
    _write_csv(part3 / "contribution_percentages.csv", contribution_rows)
    _write_csv(part3 / "global_residuals.csv", residual_rows)
    sources = {row["star_id"]: row for row in source_rows}
    deviations = {row["star_id"]: row for row in deviation_rows}
    piecewise = {row["star_id"]: row for row in piecewise_rows}
    screening_rows = []
    for row in residual_rows:
        star_id = row["star_id"]
        classification = "Anomaly" if abs(float(row["delta_global"])) > ANOMALY_THRESHOLD else "Normal"
        screening_rows.append({
            "star_profile_id": star_id,
            "track_id": sources[star_id]["track_id"],
            "mass_msun": sources[star_id]["mass_msun"],
            "age_gyr": float(sources[star_id]["age_years"]) / 1.0e9,
            "n_global": row["n_global_observed"],
            "delta_global": row["delta_global"],
            "classification": classification,
            "piecewise_success": bool(piecewise[star_id]["success"]),
            "diagnostic_reason": _diagnostic_reason({**row, "status": classification},
                                                    deviations[star_id].get("delta_n_conv")),
            "_order": screening_order[star_id],
        })
    screening_rows += _screen_late_snapshots(late_snapshots, job_index)
    anomaly_summary = summarize_anomaly_screening(screening_rows, age_exclusions, max_snapshots_per_job,
                                                  piecewise_pool=scan_piecewise_pool(in_range_pool),
                                                  duplicate_snapshots=duplicate_snapshots)
    _write_duplicate_snapshots(part3, duplicate_snapshots)
    _write_anomaly_screening(part3, screening_rows, anomaly_summary, _coverage_sentence(source_rows))
    multitrack = assess_multitrack_manifest(source_rows)
    _write_json(
        part4 / "validation" / "multitrack_readiness.json",
        {**multitrack, "excluded_duplicate_tracks": duplicate_jobs,
         "folds": leave_one_track_out([row["track_id"] for row in source_rows])},
    )

    external_summary = _external_validation(jobs, part4 / "validation")
    distinct_masses = sorted({round(float(row["initial_mass_msun"]), 3) for row in source_rows})

    _write_json(
        part1 / "bootstrap_protocol.json",
        {
            "method": "resample radial-density pairs with replacement and refit n_global",
            "required_resamples": 1000,
            "implemented_function": "stellar_analyzer.core.uncertainty.bootstrap_global_n",
            "status": "completed" if bootstrap_rows and all(row["valid"] for row in bootstrap_rows) else "incomplete",
            "minimum_success_rate": 0.90,
            "results": bootstrap_rows,
            "reproduction_command": ".venv\\Scripts\\python.exe scripts\\build_paper_report_data.py --bootstrap 1000 --seed 42",
        },
    )
    _write_json(
        part4 / "machine_learning" / "training_readiness.json",
        {
            **training_status,
            "evidence_package_models": len(snapshots),
            "evidence_package_tracks": len(jobs),
            "evidence_package_distinct_stars": len(distinct_masses),
            "paper_target_models": 50000,
            "architecture_implemented": True,
            "split_required": {"training_percent": 70, "validation_percent": 15, "test_percent": 15},
            "split_method": "random per-snapshot permutation (seeded); snapshots of one track can appear in several splits",
            "training_command": ".venv\\Scripts\\python.exe -m stellar_analyzer train-pinn --config configs\\pinn_training.json",
            "leave_one_track_out": _optional_json(PROJECT_ROOT / "outputs" / "loto_validation" / "results.json"),
            "random_split_per_star": _optional_json(
                PROJECT_ROOT / "outputs" / "per_star_random_split" / "results.json"),
            "attention_heads_comparison": _optional_json(
                PROJECT_ROOT / "outputs" / "attention_heads_comparison_dedup_12track" / "results.json"),
        },
    )
    _write_json(
        part4 / "storage" / "storage_evidence.json",
        {
            "interface": "command-line",
            "implementation": "stellar_analyzer.cli",
            "local_array_formats": ["CSV evidence package", "compressed NPZ training tensors",
                                    "gzip level-6 chunked HDF5 profile grid", "PyTorch checkpoint"],
            "input_formats": ["MESA text profiles", "delimited text", "HDF5", "FITS", "VOTable"],
            "database_module": "stellar_analyzer.db (PostgreSQL schema: stellar_analyzer/db/schema.py)",
            "database_required": False,
            "database_note": "Optional; requires psycopg2 (pip install -e \".[db]\") and a reachable PostgreSQL server.",
        },
    )
    _write_json(
        part4 / "validation" / "validation_summary.json",
        {
            "profiles_processed": len(snapshots),
            "anomaly_screening": {
                key: anomaly_summary[key]
                for key in ("eligible_snapshots", "eligible_anomalies", "anomaly_rate", "without_exclusions")
            } | {"excluded_counts": {name: group["count"] for name, group in anomaly_summary["excluded"].items()}},
            "all_profiles_have_500_points": all(row["n_points_processed"] == 500 for row in global_rows),
            "all_radii_monotonic": all(row["radius_monotonic"] for row in quality_rows),
            "all_scalar_profiles_positive": all(
                row["density_positive"] and row["pressure_positive"] and row["temperature_positive"]
                for row in quality_rows
            ),
            "hydrostatic_pass_count": sum(row["hydrostatic_ok_5_percent"] for row in quality_rows),
            "hydrostatic_fail_count": sum(not row["hydrostatic_ok_5_percent"] for row in quality_rows),
            "hydrostatic_check": "native grid, |P_int - P|/P with median <= 5% and p95 <= 25% (r/R <= 0.98)",
            "regrid_hydrostatic_pass_count": sum(row["regrid_hydrostatic_ok"] for row in quality_rows),
            "global_fits_at_n_bound": sum(bool(row["at_bound"]) for row in global_fit_rows),
            "piecewise_f_test_significant_count": sum(
                float(row["f_test_p_value"]) < 0.05 for row in piecewise_rows if np.isfinite(float(row["f_test_p_value"]))
            ),
            "external_validation": external_summary,
            "external_multitrack_ready": multitrack["ready"],
            "external_multitrack_errors": multitrack["errors"],
            "test_command": ".venv\\Scripts\\python.exe -m pytest -q",
            "python_version": platform.python_version(),
        },
    )
    _write_json(
        part4 / "monitoring" / "reproducibility.json",
        {
            "builder": "scripts/build_paper_report_data.py",
            "source_jobs": [_display_path(source_job) for source_job in jobs],
            "deterministic_steps": "Steps 1-5 and 8-10",
            "stochastic_step": "Step 7 bootstrap; random seed must be recorded when run",
            "max_snapshots_per_job": max_snapshots_per_job,
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed": bootstrap_seed,
            "excluded_duplicate_tracks": duplicate_jobs,
            "generated_file_count": sum(1 for path in output.rglob("*") if path.is_file()),
        },
    )

    generate_evidence_plots(
        part1, part2, part3, local_n_uncertainty_rows, driver_uncertainty_rows, contribution_rows,
        internal_consistency_rows, deviation_rows, residual_rows,
    )

    traceability = [
        {"chapter_part": "Part 1", "paper_pages": "18-20", "method": "Lane-Emden RK4 and global n, K, alpha fitting", "evidence": "01_part1_polytropic_indices/global_fits.csv"},
        {"chapter_part": "Part 1", "paper_pages": "20-21", "method": "Local index with smoothing and center extrapolation", "evidence": "01_part1_polytropic_indices/local_indices.csv"},
        {"chapter_part": "Part 1", "paper_pages": "21-22", "method": "Core, radiative, and convective piecewise fitting", "evidence": "01_part1_polytropic_indices/piecewise_fits.csv"},
        {"chapter_part": "Part 1", "paper_pages": "22-23", "method": "Bootstrap and propagated uncertainty", "evidence": "01_part1_polytropic_indices/bootstrap_protocol.json; 02_part2_physical_deviations/radiation_error_propagation.csv; 02_part2_physical_deviations/driver_error_propagation.csv; 01_part1_polytropic_indices/local_n_error_propagation.csv"},
        {"chapter_part": "Part 1", "paper_pages": "23-24", "method": "Internal consistency and chi-square comparison", "evidence": "01_part1_polytropic_indices/internal_consistency.csv"},
        {"chapter_part": "Part 2", "paper_pages": "24-27", "method": "Radiation-pressure deviation", "evidence": "02_part2_physical_deviations/radial_deviation_profiles.csv"},
        {"chapter_part": "Part 2", "paper_pages": "27-29", "method": "Composition-gradient deviation", "evidence": "02_part2_physical_deviations/radial_deviation_profiles.csv"},
        {"chapter_part": "Part 2", "paper_pages": "29-30", "method": "Convective deviation", "evidence": "02_part2_physical_deviations/radial_deviation_profiles.csv"},
        {"chapter_part": "Part 2", "paper_pages": "30-31", "method": "Nuclear-concentration deviation", "evidence": "02_part2_physical_deviations/deviation_summary.csv"},
        {"chapter_part": "Part 2", "paper_pages": "31-35", "method": "Electron-degeneracy deviation", "evidence": "02_part2_physical_deviations/radial_deviation_profiles.csv"},
        {"chapter_part": "Part 3", "paper_pages": "36-37", "method": "Global residual and relative contributions", "evidence": "03_part3_global_comparison/"},
        {"chapter_part": "Section 4.3", "paper_pages": "results section", "method": "Anomaly screening using absolute global residual threshold", "evidence": "03_part3_global_comparison/section_4_3_anomaly_screening.md; 03_part3_global_comparison/anomaly_screening.csv; 03_part3_global_comparison/excluded_snapshots.csv; 03_part3_global_comparison/anomaly_rate_summary.json"},
        {"chapter_part": "Part 4", "paper_pages": "37-40", "method": "Input, preprocessing, fitting, and driver modules", "evidence": "01_part1_polytropic_indices/; 02_part2_physical_deviations/"},
        {"chapter_part": "Part 4", "paper_pages": "40-41", "method": "PINN architecture and training protocol", "evidence": "04_part4_computational_implementation/machine_learning/training_readiness.json"},
        {"chapter_part": "Part 4", "paper_pages": "41-42", "method": "Storage, validation, and monitoring", "evidence": "04_part4_computational_implementation/"},
    ]
    _write_csv(output / "METHOD_TRACEABILITY.csv", traceability)

    manifest_rows = []
    for path in sorted(item for item in output.rglob("*") if item.is_file()):
        manifest_rows.append(
            {
                "relative_path": path.relative_to(output).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    _write_csv(output / "MANIFEST.csv", manifest_rows)


def package_bundle(source: Path, bundle_dir: Path = DEFAULT_BUNDLE_DIR) -> Path:
    """Copy the evidence package into outputs/ and zip it for easy sharing.

    ``paper_report_data/`` itself stays the canonical, always-current
    output of ``build()``; this just mirrors a snapshot of it into
    ``outputs/`` (plus a matching ``.zip``) for handing to someone who
    wants one file rather than a directory tree, e.g. a project binder
    for ISEF. Re-run this (or pass --bundle to this script) any time
    paper_report_data/ changes, so the bundle doesn't go stale.
    """

    if not source.exists():
        raise FileNotFoundError(f"Evidence package not found: {source}; run build() first")

    bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    shutil.copytree(source, bundle_dir)

    zip_base = str(bundle_dir)  # shutil appends .zip
    archive_path = Path(shutil.make_archive(zip_base, "zip", root_dir=bundle_dir.parent, base_dir=bundle_dir.name))
    return archive_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, default=DEFAULT_JOB)
    parser.add_argument("--extra-job", type=Path, action="append", default=[], help="additional MESA-Web track directory")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=0, metavar="RESAMPLES")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--bundle", action="store_true",
        help="also copy the evidence package into outputs/paper_report_data_bundle/ and zip it",
    )
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--max-snapshots-per-job", type=int, default=None,
                         help="evenly-spaced subsample cap per MESA-Web track (default: use all)")
    args = parser.parse_args()
    build(args.job, args.output, args.bootstrap, args.seed, args.extra_job, args.max_snapshots_per_job)
    print(args.output.resolve())
    if args.bundle:
        archive_path = package_bundle(args.output, args.bundle_dir)
        print(archive_path.resolve())


if __name__ == "__main__":
    main()

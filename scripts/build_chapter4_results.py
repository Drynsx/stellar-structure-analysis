"""Build chapter4_results/: the Chapter 4 (results) report with every table and figure it cites.

Everything is computed from the versioned evidence (paper_report_data/, outputs/loto_validation/,
outputs/per_star_random_split/, outputs/attention_heads_comparison_dedup_12track/, models/pinn_checkpoint.pt) so no number in the report is typed by
hand. Re-run after scripts/build_paper_report_data.py:

    .venv\\Scripts\\python.exe scripts\\build_chapter4_results.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "paper_report_data"
P1, P2, P3 = PKG / "01_part1_polytropic_indices", PKG / "02_part2_physical_deviations", PKG / "03_part3_global_comparison"
P4 = PKG / "04_part4_computational_implementation"
OUT = ROOT / "chapter4_results"
TABLES, FIGURES, SOURCE = OUT / "tables", OUT / "figures", OUT / "source_data"

def _bound_everywhere(frame: pd.DataFrame) -> int:
    """Snapshots whose n_global is at the n = 8 bound on all four radial grids."""

    return int((frame["at_n_bound"] & frame["uniform_mass_at_bound"].astype(bool)
                & frame["log_r_at_bound"].astype(bool) & frame["native_at_bound"].astype(bool)).sum())


def _min_grid_n(frame: pd.DataFrame) -> float:
    return float(frame[["n_global", "n_global_uniform_mass_500", "n_global_log_r_500", "n_global_native_grid"]].min().min())


GRIDS = ["uniform_r", "uniform_mass", "log_r", "native"]
GRID_NAMES = {"uniform_r": "uniform in r (analysis grid)", "uniform_mass": "uniform in mass",
              "log_r": "uniform in log r", "native": "native MESA grid"}
DRIVERS = ["delta_n_rad", "delta_n_mu", "delta_n_conv", "delta_n_nuc", "delta_n_deg"]
DRIVER_NAMES = {"delta_n_rad": "Radiation pressure", "delta_n_mu": "Composition gradient",
                "delta_n_conv": "Convection", "delta_n_nuc": "Nuclear concentration", "delta_n_deg": "Degeneracy"}
STAGES = ["pre-main-sequence", "main-sequence", "post-main-sequence", "core-helium-burning", "post-core-helium-burning"]
N_UPPER_BOUND = 8.0  # global_fit.py rejects n > 8

# Validated reference palette (dataviz skill, light mode): categorical slots in fixed order.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE_RAMP = ["#a9cbf2", "#82b3eb", "#5c9be5", "#3d88e2", "#257de0", "#1f69bd", "#19559a", "#134177", "#0d2d54"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.grid.axis": "y", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.facecolor": "white", "lines.linewidth": 2,
})


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _f(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def _md_table(frame: pd.DataFrame, floatfmt: dict[str, str] | None = None) -> str:
    floatfmt = floatfmt or {}
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "| " + " | ".join(":---" if i == 0 else "---:" for i in range(len(frame.columns))) + " |"
    rows = []
    for _, row in frame.iterrows():
        cells = []
        for col in frame.columns:
            value = row[col]
            if pd.api.types.is_integer_dtype(frame[col]) or pd.api.types.is_bool_dtype(frame[col]):
                cells.append(str(frame[col].dtype.type(value)) if not pd.api.types.is_bool_dtype(frame[col])
                             else str(bool(value)))
            elif isinstance(value, (float, np.floating)):
                cells.append(format(value, floatfmt.get(col, ".3f")) if np.isfinite(value) else "n/a")
            else:
                cells.append(str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, rule, *rows])


def _grid_points(frame: pd.DataFrame) -> int:
    """Radial points per regridded profile, read from the evidence package (must be one value)."""
    values = frame["n_points_processed"].unique()
    if len(values) != 1:
        raise ValueError(f"profiles are regridded to different lengths: {sorted(values)}")
    return int(values[0])


def _save(fig, name: str) -> str:
    fig.savefig(FIGURES / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{name}"


# ---------------------------------------------------------------------------------------------- data

def load() -> dict:
    src = pd.read_csv(P1 / "source_manifest.csv")
    frame = (
        src[["star_id", "track_id", "profile_number", "initial_mass_msun", "mass_msun", "age_years", "evolution_stage"]]
        .merge(pd.read_csv(P1 / "global_parameters.csv")[["star_id", "radius_rsun", "teff_k", "luminosity_lsun", "n_points_processed"]], on="star_id")
        .merge(pd.read_csv(P1 / "global_fits.csv")[["star_id", "n_global", "reduced_chi2"]], on="star_id")
        .merge(pd.read_csv(P1 / "piecewise_fits.csv")[["star_id", "n_core", "n_rad", "n_conv", "chi2_piecewise", "success",
                                                       "chi2_single_polytrope", "n_single_polytrope", "f_statistic", "f_test_p_value"]]
               .rename(columns={"success": "piecewise_success"}), on="star_id")
        .merge(pd.read_csv(P1 / "internal_consistency.csv")[["star_id", "radial_mean_n_local", "absolute_global_local_difference"]], on="star_id")
        .merge(pd.read_csv(P1 / "quality_checks.csv")[["star_id", "hydrostatic_ok_5_percent", "hydrostatic_median_relative_error",
                                                       "hydrostatic_max_relative_error", "regrid_hydrostatic_ok",
                                                       "regrid_hydrostatic_median_relative_error", "regrid_hydrostatic_max_relative_error"]], on="star_id")
        .merge(pd.read_csv(P1 / "grid_sensitivity.csv")[["star_id", "n_points_native", "n_global_native_grid",
                                                         "delta_n_native_minus_uniform", "native_at_bound",
                                                         *[f"n_global_{g}_500" for g in ("log_r", "uniform_mass")],
                                                         *[f"{g}_at_bound" for g in ("log_r", "uniform_mass")],
                                                         *[f"delta_global_{g}" for g in GRIDS],
                                                         *[f"anomalous_{g}" for g in GRIDS],
                                                         "anomaly_grid_count", "anomaly_verdict_robust"]], on="star_id")
        .merge(pd.read_csv(P2 / "deviation_summary.csv"), on="star_id")
        .merge(pd.read_csv(P3 / "global_residuals.csv")[["star_id", "n_base", "delta_n_observed", "delta_n_theory", "delta_global"]], on="star_id")
        .merge(pd.read_csv(P3 / "anomaly_screening.csv")[["star_profile_id", "classification", "included_in_anomaly_rate"]]
               .rename(columns={"star_profile_id": "star_id"}), on="star_id")
    )
    boot = pd.DataFrame(json.loads((P1 / "bootstrap_protocol.json").read_text(encoding="utf-8"))["results"])
    boot = boot.rename(columns={"profile": "profile_number"})[["track_id", "profile_number", "sigma_n", "mean_n", "success_rate"]]
    frame = frame.merge(boot, on=["track_id", "profile_number"], how="left")
    frame["age_gyr"] = frame["age_years"] / 1e9
    frame["at_n_bound"] = frame["n_global"] >= N_UPPER_BOUND - 0.01
    frame["stage_order"] = frame["evolution_stage"].map({s: i for i, s in enumerate(STAGES)})
    readiness = json.loads((P4 / "machine_learning" / "training_readiness.json").read_text(encoding="utf-8"))
    return {
        "frame": frame,
        "contrib": pd.read_csv(P3 / "contribution_percentages.csv"),
        "driver_err": pd.read_csv(P2 / "driver_error_propagation.csv"),
        "anomaly": json.loads((P3 / "anomaly_rate_summary.json").read_text(encoding="utf-8")),
        "excluded": pd.read_csv(P3 / "excluded_snapshots.csv"),
        "readiness": readiness,
        "loto": readiness.get("leave_one_track_out"),
        "rs_star": readiness.get("random_split_per_star"),
        "heads": readiness.get("attention_heads_comparison"),
        "external": json.loads((P4 / "validation" / "external_validation_summary.json").read_text(encoding="utf-8")),
        "external_rows": pd.read_csv(P4 / "validation" / "external_validation.csv"),
        "manifest": pd.read_csv(ROOT / "data" / "raw" / "mesa_web_jobs_manifest.csv"),
    }


# -------------------------------------------------------------------------------------------- tables

def _loto_table(loto: dict, rs_star: dict | None = None) -> pd.DataFrame:
    """One row per held-out star from outputs/loto_validation/results.json (mean/sd over seeds).

    With ``rs_star`` (outputs/per_star_random_split/results.json) it adds the same star's loss when its
    snapshots are in the random split, and held-out / seen = LOTO loss / that test loss (same seed).
    """
    frame = pd.DataFrame([{
        "held_out_star_msun": float(key), "snapshots": v["snapshots"], "position": v["position"],
        "data_loss_mean": v["data_loss"]["mean"], "data_loss_sd": v["data_loss"]["std"],
        "physics_residual_mean": v["physics_residual"]["mean"],
        "ratio_to_random_split_mean": v["data_loss_ratio_to_random_split"]["mean"],
        "ratio_to_random_split_sd": v["data_loss_ratio_to_random_split"]["std"],
        "seeds_worse_than_random_split": f"{v['seeds_worse_than_random_split']}/{v['data_loss']['n']}",
    } for key, v in loto["per_star"].items()])
    if rs_star:
        def mean(stat):
            return stat["mean"] if stat else float("nan")
        rows = [rs_star["per_star"].get(f"{m:g}", {}) for m in frame["held_out_star_msun"]]
        frame["seen_test_snapshots_per_seed"] = [" ".join(map(str, r["test"]["snapshots_per_seed"])) for r in rows]
        frame["seen_train_data_loss_mean"] = [mean(r["train"]["data_loss"]) for r in rows]
        frame["seen_test_data_loss_mean"] = [mean(r["test"]["data_loss"]) for r in rows]
        frame["held_out_to_seen_ratio_mean"] = [mean(r["held_out_to_seen_test_ratio"]) for r in rows]
    return frame


def build_tables(d: dict) -> dict[str, pd.DataFrame]:
    f = d["frame"]
    man = d["manifest"]
    t = {}

    rows = []
    for mass, grp in f.groupby("initial_mass_msun"):
        jobs = sorted(grp["track_id"].unique())
        man_rows = man[man["initial_mass_msun"] == mass]
        rows.append({
            "Initial mass (Msun)": f"{mass:g}",
            "MESA-Web jobs used": ", ".join(j.replace("MESA-Web_Job_", "") for j in jobs),
            "Duplicate jobs dropped": ", ".join(r.job_dir.replace("MESA-Web_Job_", "")
                                                for r in man_rows.itertuples() if isinstance(r.duplicate_of, str)) or "-",
            "Final mass (Msun)": float(man_rows["final_mass_msun"].iloc[0]),
            "Snapshots in evidence package": len(grp),
            "Stages covered": ", ".join(s for s in STAGES if s in set(grp["evolution_stage"])),
            "Age range (Gyr)": ("<0.001" if grp['age_gyr'].min() < 1e-3 else f"{grp['age_gyr'].min():.3g}")
                               + f" to {grp['age_gyr'].max():.3g}",
        })
    t["t4_01_dataset_by_star"] = pd.DataFrame(rows)

    t["t4_02_global_index_by_star"] = f.groupby("initial_mass_msun").agg(
        snapshots=("star_id", "size"),
        n_global_mean=("n_global", "mean"), n_global_min=("n_global", "min"), n_global_max=("n_global", "max"),
        fits_at_n_upper_bound=("at_n_bound", "sum"),
        bootstrap_sigma_n_median=("sigma_n", "median"),
        reduced_chi2_median=("reduced_chi2", "median"),
    ).reset_index().rename(columns={"initial_mass_msun": "initial_mass_msun"})

    t["t4_03_global_index_by_stage"] = (
        f.groupby("evolution_stage").agg(
            snapshots=("star_id", "size"), n_global_mean=("n_global", "mean"), n_global_median=("n_global", "median"),
            n_global_min=("n_global", "min"), n_global_max=("n_global", "max"), fits_at_n_upper_bound=("at_n_bound", "sum"),
        ).reindex([s for s in STAGES if s in set(f["evolution_stage"])]).reset_index()
    )

    t["t4_04_piecewise_and_internal_consistency_by_star"] = f.groupby("initial_mass_msun").agg(
        n_core_mean=("n_core", "mean"), n_rad_mean=("n_rad", "mean"), n_conv_mean=("n_conv", "mean"),
        piecewise_success=("piecewise_success", "sum"),
        mean_abs_n_global_minus_mean_n_local=("absolute_global_local_difference", "mean"),
        hydrostatic_pass_native=("hydrostatic_ok_5_percent", "sum"),
        hydrostatic_pass_regrid=("regrid_hydrostatic_ok", "sum"),
        f_test_p_below_0_05=("f_test_p_value", lambda s: int((s < 0.05).sum())),
        snapshots=("star_id", "size"),
    ).reset_index()

    t["t4_04b_grid_sensitivity_by_stage"] = f.groupby("evolution_stage").agg(
        snapshots=("star_id", "size"),
        n_global_uniform_median=("n_global", "median"),
        n_global_native_median=("n_global_native_grid", "median"),
        delta_n_median=("delta_n_native_minus_uniform", "median"),
        delta_n_min=("delta_n_native_minus_uniform", "min"),
        delta_n_max=("delta_n_native_minus_uniform", "max"),
        native_at_bound=("native_at_bound", "sum"),
        regrid_hydrostatic_max_error_median=("regrid_hydrostatic_max_relative_error", "median"),
    ).reindex([s for s in STAGES if s in set(f["evolution_stage"])]).reset_index()

    eligible = f[f["included_in_anomaly_rate"].astype(bool)]
    t["t4_04c_n_global_by_grid_and_stage"] = eligible.assign(n_global_uniform_r_500=eligible["n_global"]).groupby(
        "evolution_stage")[["n_global_uniform_r_500", "n_global_uniform_mass_500", "n_global_log_r_500",
                            "n_global_native_grid"]].median().reindex(
        [s for s in STAGES if s in set(eligible["evolution_stage"])]).reset_index()
    t["t4_10b_anomaly_count_by_grid"] = pd.DataFrame([{
        "Grid for n_global": GRID_NAMES[g],
        "Anomalous snapshots": int(eligible[f"anomalous_{g}"].sum()),
        "Also anomalous on the analysis grid": int((eligible[f"anomalous_{g}"] & eligible["anomalous_uniform_r"]).sum()),
        "n_global at the n = 8 bound": int((eligible["n_global"] if g == "uniform_r" else eligible[
            "n_global_native_grid" if g == "native" else f"n_global_{g}_500"]).ge(N_UPPER_BOUND - 0.01).sum()),
    } for g in GRIDS])
    flagged = eligible[eligible["anomaly_grid_count"] > 0].sort_values(["initial_mass_msun", "age_gyr"])
    t["t4_10c_anomaly_verdict_by_grid"] = flagged[[
        "star_id", "initial_mass_msun", "age_gyr", "evolution_stage", "n_global", "n_global_uniform_mass_500",
        "n_global_log_r_500", "n_global_native_grid", *[f"delta_global_{g}" for g in GRIDS],
        "anomaly_grid_count", "anomaly_verdict_robust"]].rename(columns={"n_global": "n_global_uniform_r_500"})

    contrib = d["contrib"].merge(f[["star_id", "initial_mass_msun", "evolution_stage"]], on="star_id")
    by_star = contrib.pivot_table(index="initial_mass_msun", columns="driver", values="absolute_contribution_percent",
                                  aggfunc="mean")[DRIVERS]
    by_star.columns = [DRIVER_NAMES[c] + " (%)" for c in by_star.columns]
    t["t4_05_driver_contribution_by_star"] = by_star.reset_index()
    by_stage = contrib.pivot_table(index="evolution_stage", columns="driver", values="absolute_contribution_percent",
                                   aggfunc="mean")[DRIVERS].reindex([s for s in STAGES if s in set(contrib["evolution_stage"])])
    by_stage.columns = [DRIVER_NAMES[c] + " (%)" for c in by_stage.columns]
    t["t4_06_driver_contribution_by_stage"] = by_stage.reset_index()

    dominant = contrib.loc[contrib.groupby("star_id")["absolute_contribution_percent"].idxmax()]
    err = d["driver_err"]
    t["t4_07_driver_statistics"] = pd.DataFrame([{
        "Driver": DRIVER_NAMES[drv],
        "Mean delta_n (mass-weighted)": f[drv].mean(), "Median delta_n": f[drv].median(), "Max delta_n": f[drv].max(),
        "Mean contribution (%)": contrib.loc[contrib["driver"] == drv, "absolute_contribution_percent"].mean(),
        "Snapshots where dominant": int((dominant["driver"] == drv).sum()),
        "Median sigma, per-zone 1% error (all zones)": err[f"sigma_{drv}"].median(),
        "Median sigma, zone-correlated 1% error": err[f"sigma_{drv}_correlated"].median(),
    } for drv in DRIVERS])

    t["t4_08_global_residual_by_star"] = f.groupby("initial_mass_msun").agg(
        snapshots=("star_id", "size"), n_base_3_count=("n_base", lambda s: int((s == 3.0).sum())),
        delta_n_observed_mean=("delta_n_observed", "mean"), delta_n_theory_mean=("delta_n_theory", "mean"),
        delta_global_median=("delta_global", "median"), max_abs_delta_global=("delta_global", lambda s: s.abs().max()),
        anomalies=("classification", lambda s: int((s == "Anomaly").sum())),
    ).reset_index()
    t["t4_09_anomaly_by_stage"] = (
        f.groupby("evolution_stage").agg(
            snapshots=("star_id", "size"), anomalies=("classification", lambda s: int((s == "Anomaly").sum())),
            delta_global_median=("delta_global", "median"), max_abs_delta_global=("delta_global", lambda s: s.abs().max()),
        ).reindex([s for s in STAGES if s in set(f["evolution_stage"])]).reset_index()
    )
    anomalies = f[f["classification"] == "Anomaly"].sort_values(["initial_mass_msun", "age_gyr"])
    t["t4_10_anomalous_snapshots"] = anomalies[[
        "star_id", "initial_mass_msun", "age_gyr", "evolution_stage", "n_global", "at_n_bound",
        "delta_n_observed", "delta_n_theory", "delta_global", "delta_n_rad",
    ]].reset_index(drop=True)
    t["t4_11_excluded_snapshots"] = d["excluded"]

    m = d["readiness"]["metrics"]
    t["t4_12_pinn_training"] = pd.DataFrame([{
        "Snapshots (train/validation/test)": f"{m['split_sizes']['train']}/{m['split_sizes']['validation']}/{m['split_sizes']['test']}",
        "Split": m.get("split_method", "random per-snapshot 70/15/15"),
        "Epochs run (max 300)": m["epochs_ran"], "Best validation loss": m["best_validation_loss"],
        "Test loss": m["test_loss"],
    }])
    if d["loto"]:
        t["t4_13_leave_one_track_out"] = _loto_table(d["loto"], d["rs_star"])
    if d["heads"]:
        h = d["heads"]
        runs = pd.DataFrame(h["random_split"]["runs"])
        t["t4_14_attention_heads"] = runs.pivot_table(index="seed", columns="num_heads", values="test_loss").reset_index()
        t["t4_14_attention_heads"].columns = ["seed"] + [f"test_loss_{c}_head{'s' if c > 1 else ''}"
                                                         for c in t["t4_14_attention_heads"].columns[1:]]
        loto_h = h["leave_one_track_out"]
        counts = pd.DataFrame(loto_h["runs"]).groupby("held_out_initial_mass_msun")["held_out_snapshots"].first()
        rows = []
        for mass in loto_h["held_out_masses"]:
            row = {"held_out_initial_mass_msun": mass, "held_out_snapshots": int(counts[mass])}
            for heads in h["heads"]:
                stat = loto_h["summary"][str(heads)]["per_star"][f"{mass:g}"]
                label = f"{heads}_head{'s' if heads > 1 else ''}"
                row[f"held_out_loss_mean_{label}"] = stat["mean"]
                row[f"held_out_loss_sd_{label}"] = stat["std"]
            rows.append(row)
        t["t4_14b_attention_heads_held_out"] = pd.DataFrame(rows)
    t["t4_15_external_validation"] = d["external_rows"].drop(columns=["metric_meaning"])
    return t


# ------------------------------------------------------------------------------------------- figures

def build_figures(d: dict) -> dict[str, str]:
    f = d["frame"]
    figs = {}
    masses = sorted(f["initial_mass_msun"].unique())
    ramp = {m: BLUE_RAMP[round(i * (len(BLUE_RAMP) - 1) / max(len(masses) - 1, 1))] for i, m in enumerate(masses)}

    # 4.1 global n vs age, one line per star (sequential ramp encodes mass)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for mass in masses:
        g = f[f["initial_mass_msun"] == mass].sort_values(["age_years", "profile_number"])
        ax.plot(np.arange(1, len(g) + 1), g["n_global"], "-o", color=ramp[mass], ms=4, label=f"{mass:g}")
    ax.axhline(N_UPPER_BOUND, color=TEXT2, lw=1, ls="--")
    ax.text(1, N_UPPER_BOUND - 0.15, "fit upper bound n = 8", color=TEXT2, fontsize=8, va="top")
    ax.axhline(1.5, color=TEXT2, lw=0.8, ls=":")
    ax.axhline(3.0, color=TEXT2, lw=0.8, ls=":")
    ax.set_xlabel("Snapshot along the track (evenly spaced in model number; early to late)")
    ax.set_ylabel("Global polytropic index n_global")
    ax.set_title("Global polytropic index along each evolutionary track")
    ax.legend(title="Initial mass\n(Msun)", fontsize=8, title_fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    figs["n_global_vs_age"] = _save(fig, "fig4_01_n_global_vs_age.png")

    # 4.2 n_global by evolutionary stage (strip + median)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    stages = [s for s in STAGES if s in set(f["evolution_stage"])]
    rng = np.random.default_rng(0)
    for i, stage in enumerate(stages):
        vals = f.loc[f["evolution_stage"] == stage, "n_global"].to_numpy()
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(vals)), vals, s=22, color=SLOTS[0], edgecolor="white", lw=0.6, zorder=3)
        ax.hlines(np.median(vals), i - 0.3, i + 0.3, color=TEXT, lw=2, zorder=4)
    ax.set_xticks(range(len(stages)), [s.replace("-", "-\n", 1) for s in stages], fontsize=8)
    ax.set_ylabel("n_global")
    ax.set_title("Global index by evolutionary stage (bar = median)")
    figs["n_global_by_stage"] = _save(fig, "fig4_02_n_global_by_stage.png")

    # 4.3 piecewise indices per star
    pw = f.groupby("initial_mass_msun")[["n_core", "n_rad", "n_conv"]].mean()
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(pw))
    for k, (col, label) in enumerate([("n_core", "Core (r/R < 0.25)"), ("n_rad", "Radiative (0.25-0.70)"),
                                      ("n_conv", "Convective (> 0.70)")]):
        ax.bar(x + (k - 1) * 0.26, pw[col], width=0.24, color=SLOTS[k], label=label, edgecolor="white", linewidth=1)
    ax.axhline(1.5, color=TEXT2, lw=0.8, ls=":")
    ax.axhline(3.0, color=TEXT2, lw=0.8, ls=":")
    ax.set_xticks(x, [f"{m:g}" for m in pw.index])
    ax.set_xlabel("Initial mass (Msun)")
    ax.set_ylabel("Mean piecewise n")
    ax.set_title("Piecewise polytropic index per zone")
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    figs["piecewise"] = _save(fig, "fig4_03_piecewise_by_star.png")

    # 4.4 driver contribution per star (stacked, 5 categorical slots in fixed order)
    contrib = d["contrib"].merge(f[["star_id", "initial_mass_msun"]], on="star_id")
    table = contrib.pivot_table(index="initial_mass_msun", columns="driver", values="absolute_contribution_percent",
                                aggfunc="mean")[DRIVERS]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bottom = np.zeros(len(table))
    for k, drv in enumerate(DRIVERS):
        ax.bar(range(len(table)), table[drv], bottom=bottom, color=SLOTS[k], label=DRIVER_NAMES[drv],
               edgecolor="white", linewidth=1.5, width=0.7)
        bottom += table[drv].to_numpy()
    ax.set_xticks(range(len(table)), [f"{m:g}" for m in table.index])
    ax.set_xlabel("Initial mass (Msun)")
    ax.set_ylabel("Mean contribution f_i (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Relative contribution of the five deviation drivers")
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    figs["drivers"] = _save(fig, "fig4_04_driver_contribution_by_star.png")

    # 4.5 delta_global per snapshot vs mass, threshold +/-5
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    idx = {m: i for i, m in enumerate(masses)}
    for label, color, mask in (("Normal", SLOTS[0], f["classification"] == "Normal"),
                               ("Anomaly (|delta_global| > 5)", SLOTS[7], f["classification"] == "Anomaly")):
        sub = f[mask]
        ax.scatter(sub["initial_mass_msun"].map(idx) + rng.uniform(-0.18, 0.18, len(sub)), sub["delta_global"],
                   s=26, color=color, edgecolor="white", lw=0.6, label=label, zorder=3)
    for y in (5, -5):
        ax.axhline(y, color=TEXT2, lw=1, ls="--")
    ax.set_xticks(range(len(masses)), [f"{m:g}" for m in masses])
    ax.set_xlabel("Initial mass (Msun)")
    ax.set_ylabel("delta_global")
    ax.set_title("Anomaly score of every eligible snapshot")
    ax.legend(fontsize=8, loc="lower left")
    figs["delta_global"] = _save(fig, "fig4_05_delta_global_by_star.png")

    # 4.6 training curve from the final checkpoint
    try:
        import torch
        ckpt = torch.load(ROOT / "models" / "pinn_checkpoint.pt", map_location="cpu", weights_only=False)
        hist = pd.DataFrame(ckpt["history"])
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        ax.plot(hist["epoch"], hist["train_loss"], color=SLOTS[0], label="Training loss (incl. physics term)")
        ax.plot(hist["epoch"], hist["validation_loss"], color=SLOTS[1], label="Validation loss")
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("PINN training history (final checkpoint)")
        ax.legend(fontsize=8)
        figs["training"] = _save(fig, "fig4_06_pinn_training_curve.png")
    except Exception as exc:  # checkpoint is gitignored; report says so if it is missing
        print(f"  training curve skipped: {exc}")

    # 4.7 LOTO ratio
    if d["loto"]:
        loto = _loto_table(d["loto"])
        n_seeds = len(d["loto"]["seeds"])
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        colors = [SLOTS[0] if p == "interpolation" else SLOTS[1] for p in loto["position"]]
        ax.bar(range(len(loto)), loto["ratio_to_random_split_mean"], color=colors, width=0.6,
               yerr=loto["ratio_to_random_split_sd"], error_kw={"ecolor": TEXT2, "capsize": 3, "lw": 1})
        baseline = ax.axhline(1.0, color=TEXT, lw=1.2, ls="--", label="Random-split test loss (ratio = 1)")
        handles = [baseline] + [Patch(color=color, label=f"{position.capitalize()} star")
                                for position, color in (("interpolation", SLOTS[0]), ("extrapolation", SLOTS[1]))]
        ax.legend(handles=handles, fontsize=8, loc="upper right")
        ax.set_yscale("log")
        for i, r in loto.iterrows():
            ax.text(i, (r["ratio_to_random_split_mean"] + r["ratio_to_random_split_sd"]) * 1.12,
                    f"{r['ratio_to_random_split_mean']:.1f}x", ha="center", fontsize=8, color=TEXT)
        ax.set_xticks(range(len(loto)), [f"{m:g}\n(n={k})" for m, k in zip(loto["held_out_star_msun"],
                                                                           loto["snapshots"])], fontsize=8)
        ax.set_xlabel("Held-out star, initial mass in Msun (held-out snapshots)")
        ax.set_ylabel("Held-out / random-split data loss")
        ax.set_title(f"PINN loss on an unseen star (mean ± sd over {n_seeds} seeds)")
        figs["loto"] = _save(fig, "fig4_07_leave_one_track_out.png")

    # 4.8 attention heads, paired by seed
    if d["heads"]:
        h = d["heads"]
        random_runs = pd.DataFrame(h["random_split"]["runs"]).pivot_table(index="seed", columns="num_heads",
                                                                          values="test_loss")
        held_out = pd.DataFrame(h["leave_one_track_out"]["summary"]).loc["per_seed_mean_over_stars"]
        held_out = pd.DataFrame({int(k): pd.Series(v).rename(int) for k, v in held_out.items()})
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        for ax, runs, ylabel, title in [
            (axes[0], random_runs, "Test loss", "Random split, paired by seed"),
            (axes[1], held_out, "Held-out loss, mean over stars", "Held-out stars, paired by seed"),
        ]:
            cols = list(runs.columns)
            for _, row in runs.iterrows():
                ax.plot(range(len(cols)), row.to_numpy(), "-", color="#bbbbbb", lw=1, zorder=1)
            for k, c in enumerate(cols):
                ax.scatter(np.full(len(runs), k), runs[c], s=40, color=SLOTS[k], edgecolor="white", zorder=3)
            ax.set_xticks(range(len(cols)), [f"{c} head{'s' if c > 1 else ''}" for c in cols])
            ax.set_xlim(-0.5, len(cols) - 0.5)
            ax.set_ylabel(ylabel)
            ax.set_title(title)
        figs["heads"] = _save(fig, "fig4_08_attention_heads.png")

    # 4.9 Model S vs MESA 1 Msun density profile
    ext = d["external"]["model_s"]
    solar_id = f.loc[(f["track_id"] == ext["computed_track"]) & (f["profile_number"] == ext["computed_profile_number"]), "star_id"]
    model_s = pd.read_csv(ROOT / "data" / "reference" / "model_s_profile_full.csv", comment="#")
    if len(solar_id):
        mesa = pd.read_csv(P1 / "profiles" / f"{solar_id.iloc[0]}.csv")
        fig, ax = plt.subplots(figsize=(7.0, 3.8))
        ax.plot(mesa["radius_fraction"], np.log10(mesa["density_g_cm3"]), color=SLOTS[0],
                label=f"MESA-Web 1.0 Msun, {ext['computed_age_gyr']:.2f} Gyr")
        ax.plot(model_s["r_over_r"], np.log10(model_s["rho_g_cm3"]), color=SLOTS[1], lw=1.2, ls="--",
                label="Model S (Christensen-Dalsgaard et al. 1996)")
        ax.set_xlabel("r / R")
        ax.set_ylabel("log10 density (g cm^-3)")
        ax.set_title("External validation: density profile vs Model S")
        ax.legend(fontsize=8)
        figs["model_s"] = _save(fig, "fig4_09_model_s_density.png")

    # evidence-package figures reused as-is
    for src in sorted(PKG.glob("*/plots/*.png")):
        name = f"pkg_{src.parent.parent.name.split('_')[0]}_{src.name}"
        shutil.copy2(src, FIGURES / name)
        figs[f"pkg:{src.stem}"] = f"figures/{name}"
    return figs


# -------------------------------------------------------------------------------------------- report

def build_report(d: dict, t: dict[str, pd.DataFrame], figs: dict[str, str]) -> str:
    f = d["frame"]
    a = d["anomaly"]
    ext = d["external"]
    m = d["readiness"]["metrics"]
    loto = d["loto"]
    n_stars = f["initial_mass_msun"].nunique()
    n_jobs = f["track_id"].nunique()
    masses = ", ".join(f"{x:g}" for x in sorted(f["initial_mass_msun"].unique()))
    at_bound = f[f["at_n_bound"]]
    hydro_pass = int(f["hydrostatic_ok_5_percent"].sum())
    regrid_pass = int(f["regrid_hydrostatic_ok"].sum())
    f_sig = int((f["f_test_p_value"] < 0.05).sum())
    stage_order = lambda frame: sorted(frame.groupby("evolution_stage"), key=lambda kv: STAGES.index(kv[0]))
    gl = f["absolute_global_local_difference"]
    contrib = d["contrib"]
    mean_contrib = contrib.groupby("driver")["absolute_contribution_percent"].mean()
    dominant = contrib.loc[contrib.groupby("star_id")["absolute_contribution_percent"].idxmax(), "driver"].value_counts()
    anomalies = f[f["classification"] == "Anomaly"]
    anomaly_masses = ", ".join(f"{x:g}" for x in sorted(anomalies["initial_mass_msun"].unique()))
    early = f[f["evolution_stage"].isin(["pre-main-sequence", "main-sequence"])]
    without = a.get("without_exclusions") or {}
    age_ex = a["excluded"]["age_over_14_gyr"]
    pw_ex = a["excluded"]["piecewise_success_false"]
    rec = a["reconciliation"]
    pool = age_ex.get("track_pool") or {}

    lines: list[str] = []
    w = lines.append
    w("# Chapter 4 - Results")
    w("")
    w(f"*Generated {date.today().isoformat()} by `scripts/build_chapter4_results.py` from commit `{_git_head()}`. "
      "Every number below is read from the files in `source_data/` and `tables/`; re-run the script after "
      "regenerating the evidence package instead of editing numbers by hand.*")
    w("")
    w("## 4.0 Data actually analysed")
    w("")
    w(f"The results come from **{n_stars} distinct MESA-Web stellar evolution tracks** (initial masses {masses} "
      f"Msun, Z = 0.02, MESA r12778), stored as {n_jobs} MESA-Web jobs. Two further jobs were byte-identical "
      "re-runs (identical inlists) and were dropped automatically; the two 0.8 Msun jobs use identical physics "
      "and differ only in profile cadence, so they are treated as one star wherever stars are counted.")
    w("")
    w(f"* **Evidence package (Sections 4.1-4.3):** {len(f)} snapshots, at most 8 evenly spaced in model number per "
      f"track, each regridded to {_grid_points(f)} radial points.")
    w(f"* **PINN dataset (Section 4.4):** {sum(m['split_sizes'].values())} snapshots (every snapshot of every track "
      "younger than 14 Gyr).")
    w(f"* **Excluded:** of the {rec['n_total']} screened snapshots, {age_ex['count']} are older than 14 Gyr "
      f"(all in the 0.8 Msun jobs) and {pw_ex['count']} have a non-converged piecewise fit (Section 4.3.2).")
    dups = a.get("duplicates_dropped_before_sampling") or {}
    if dups.get("count"):
        w(f"* **Duplicate snapshots:** {dups['count']} snapshots are the same MESA model saved by two jobs of one "
          "star; only the first copy is sampled, so none is screened or counted twice (Section 4.3.2).")
    w("")
    w("**Scope statement for Chapter 1/4.** The analysed sample covers 0.8-5 Msun at solar metallicity from "
      "MESA-Web only. The originally planned 0.1-10 Msun range and the >50,000-model MIST/BaSTI grid were not "
      "analysed and belong in the limitations / future-work section (Section 4.7).")
    w("")
    w("Table 4.1 - Stars in the sample (`tables/t4_01_dataset_by_star.csv`)")
    w("")
    w(_md_table(t["t4_01_dataset_by_star"], {"Final mass (Msun)": ".3f"}))
    w("")

    # ---- 4.1
    w("## 4.1 Part 1 - Polytropic indices of real stellar models")
    w("")
    w("### 4.1.1 Global polytropic index")
    w("")
    w(f"Across all {len(f)} snapshots the fitted global index spans n_global = {_f(f['n_global'].min(), 2)}-"
      f"{_f(f['n_global'].max(), 2)} (median {_f(f['n_global'].median(), 2)}). No single n describes the sample: "
      "the index rises with evolutionary stage, from a near-convective "
      f"n = {_f(f.loc[f['evolution_stage']=='pre-main-sequence','n_global'].median(), 2)} (median, pre-main-sequence) "
      f"to {_f(f.loc[f['evolution_stage']=='main-sequence','n_global'].median(), 2)} on the main sequence and "
      f"{_f(f.loc[f['evolution_stage']=='post-core-helium-burning','n_global'].median(), 2)} after core helium burning, "
      "as the core becomes centrally condensed (Figures 4.1-4.2, Tables 4.2-4.3).")
    w("")
    w(f"Bootstrap resampling (1,000 resamples per snapshot, seed 42) completed with a "
      f"{_pct(f['success_rate'].min(), 0)} success rate for every snapshot. The median bootstrap uncertainty is "
      f"sigma_n = {_f(f['sigma_n'].median(), 3)} (75th percentile {_f(f['sigma_n'].quantile(0.75), 3)}, maximum "
      f"{_f(f['sigma_n'].max(), 3)}), so the stage-to-stage changes in n_global are far larger than the fit "
      "uncertainty.")
    w("")
    w(f"**Caveat - fits at the bound.** {len(at_bound)} snapshots "
      f"({', '.join(sorted({f'{x:g} Msun' for x in at_bound['initial_mass_msun']}))}, all post-core-helium-burning) "
      "returned n_global = 8.000, the upper limit the fitter allows. For these profiles the true best-fit index is "
      "not constrained (the giant envelopes are far less centrally condensed than any polytrope with n <= 8 can "
      "represent); treat their n_global as a lower bound, not a measurement.")
    w("")
    w(f"![Figure 4.1]({figs['n_global_vs_age']})")
    w("")
    w("Figure 4.1 - Global polytropic index along each track (snapshots in evolutionary order). Dotted lines: n = 1.5 and n = 3; dashed: fitter bound.")
    w("")
    w(f"![Figure 4.2]({figs['n_global_by_stage']})")
    w("")
    w("Figure 4.2 - Global index by evolutionary stage.")
    w("")
    w("Table 4.2 - Global index per star (`tables/t4_02_global_index_by_star.csv`)")
    w("")
    w(_md_table(t["t4_02_global_index_by_star"], {"initial_mass_msun": "g", "reduced_chi2_median": ".1f"}))
    w("")
    w("Table 4.3 - Global index per evolutionary stage (`tables/t4_03_global_index_by_stage.csv`)")
    w("")
    w(_md_table(t["t4_03_global_index_by_stage"]))
    w("")
    w("### 4.1.2 Local and piecewise indices")
    w("")
    w("The local index n(r) = (dlnP/dlnrho - 1)^-1 (Savitzky-Golay derivative, core extrapolated below r/R = 0.032 "
      "where dlnrho/dr -> 0) and its 1%-input-error propagation are shown in the evidence-package figure below. "
      "The piecewise fit (core r/R < 0.25, radiative 0.25-0.70, convective > 0.70, pressure-continuity enforced) "
      f"converged for {int(f['piecewise_success'].sum())} of {len(f)} snapshots. Averaged per star, the envelope index "
      f"n_conv = {_f(t['t4_04_piecewise_and_internal_consistency_by_star']['n_conv_mean'].min(), 2)}-"
      f"{_f(t['t4_04_piecewise_and_internal_consistency_by_star']['n_conv_mean'].max(), 2)} and the radiative-zone index "
      f"n_rad = {_f(t['t4_04_piecewise_and_internal_consistency_by_star']['n_rad_mean'].min(), 2)}-"
      f"{_f(t['t4_04_piecewise_and_internal_consistency_by_star']['n_rad_mean'].max(), 2)}; neither zone sits at the "
      "textbook values (1.5 and 3) because each zone average mixes stages with very different structure (Figure 4.3).")
    w("")
    w(f"![Figure 4.3]({figs['piecewise']})")
    w("")
    w("Figure 4.3 - Mean piecewise index per zone and star.")
    w("")
    if "pkg:local_n_error_propagation" in figs:
        w(f"![Local n with propagated error]({figs['pkg:local_n_error_propagation']})")
        w("")
        w("Figure 4.3b - Local index n(r) with propagated uncertainty (evidence package).")
        w("")
    w("### 4.1.3 Internal consistency")
    w("")
    w(f"* **Global vs radially averaged local index.** |n_global - <n_local>| has mean {_f(gl.mean(), 2)} and median "
      f"{_f(gl.median(), 2)}; it is below 0.5 for {int((gl < 0.5).sum())} of {len(f)} snapshots. By stage the median is "
      + ", ".join(f"{s} {v:.2f}" for s, v in f.groupby("evolution_stage")["absolute_global_local_difference"].median()
                  .reindex([s for s in STAGES if s in set(f["evolution_stage"])]).items())
      + ": agreement is best on the main sequence and worst after core helium burning, where n_local varies strongly "
      "across the star and a single n is not representative.")
    w(f"* **Piecewise vs single polytrope (like-for-like).** The reported global n comes from a Lane-Emden fit to "
      "rho(r), while the piecewise fit works on ln P versus ln rho, so their chi^2 values are not comparable. The "
      "test is therefore run on the piecewise fit's own residuals and error model: a single polytrope P = K rho^gamma "
      "(2 free parameters) against the continuous three-zone fit (6 parameters, 2 continuity constraints, so 4 free). "
      f"The models are nested, so an F-test applies. The three-zone fit is significantly better (p < 0.05) for "
      f"{f_sig} of {len(f)} snapshots; median F = {_f(f['f_statistic'].median(), 1)}, median reduced chi^2 "
      f"{_f(f['chi2_single_polytrope'].median(), 2)} (single) vs {_f(f['chi2_piecewise'].median(), 2)} (piecewise). "
      "By stage: "
      + ", ".join(f"{s} {int((g['f_test_p_value'] < 0.05).sum())}/{len(g)}" for s, g in stage_order(f))
      + ".")
    w(f"* **Hydrostatic equilibrium.** The check integrates dP/dr = -G m rho / r^2 inward from the surface on each "
      "model's own (native) MESA grid and compares the result with the tabulated pressure (pass: median |P_int - P|/P "
      f"<= 5% and 95th percentile <= 25%, r/R <= 0.98). All MESA inputs are in balance: {hydro_pass} of {len(f)} pass, "
      f"median residual {_f(100 * f['hydrostatic_median_relative_error'].median(), 2)}% (max over all points and "
      f"snapshots {_f(100 * f['hydrostatic_max_relative_error'].max(), 1)}%, from mixing MESA's cell-centre and "
      "cell-face quantities). An earlier version of this check used pointwise finite differences on the regridded "
      "profile and failed most evolved snapshots; those failures came from the regridding (below), not from the models.")
    w(f"* **Regridding fidelity.** The same test on the {_grid_points(f)}-point uniform radial grid used for every fit "
      f"passes the bulk criterion for {regrid_pass} of {len(f)} snapshots, but the worst-point error grows with evolution (median per stage: "
      + ", ".join(f"{s} {_f(100 * g['regrid_hydrostatic_max_relative_error'].median(), 0)}%" for s, g in stage_order(f))
      + "). A uniform grid in r has its first step at R/(N-1); in evolved stars the dense core is smaller than that, "
      "so the core is represented by one or two points.")
    w(f"* **Grid sensitivity of n_global.** Refitting the same Lane-Emden model to the native MESA grid instead of the "
      "uniform grid changes n_global (Table 4.4b): median change "
      + ", ".join(f"{s} {g['delta_n_native_minus_uniform'].median():+.2f}" for s, g in stage_order(f))
      + f"; {int(f['native_at_bound'].sum())} native-grid fits sit at the n = 8 bound. The fit weights every grid point "
      "equally, so n_global depends on how the radius is sampled; the uniform-grid values are the ones reported "
      "throughout this chapter, and only their stage-to-stage trends (not their absolute values for evolved stars) "
      "should be treated as robust. Grids uniform in enclosed mass and in log r (Table 4.4c) do not converge on one "
      "value either; their effect on the anomaly screen is in Section 4.3.")
    w("")
    w("Table 4.4 - Piecewise indices and internal consistency per star "
      "(`tables/t4_04_piecewise_and_internal_consistency_by_star.csv`)")
    w("")
    w(_md_table(t["t4_04_piecewise_and_internal_consistency_by_star"], {"initial_mass_msun": "g"}))
    w("")
    w("Table 4.4b - n_global on the uniform analysis grid vs the native MESA grid, by stage "
      "(`tables/t4_04b_grid_sensitivity_by_stage.csv`)")
    w("")
    w(_md_table(t["t4_04b_grid_sensitivity_by_stage"], {
        "n_global_uniform_median": ".2f", "n_global_native_median": ".2f", "delta_n_median": "+.2f",
        "delta_n_min": "+.2f", "delta_n_max": "+.2f", "regrid_hydrostatic_max_error_median": ".2f"}))
    w("")
    w("Table 4.4c - Median n_global per stage on each radial grid, eligible snapshots "
      "(`tables/t4_04c_n_global_by_grid_and_stage.csv`)")
    w("")
    w(_md_table(t["t4_04c_n_global_by_grid_and_stage"], {c: ".2f" for c in t["t4_04c_n_global_by_grid_and_stage"].columns
                                                         if c.startswith("n_global")}))
    w("")
    if "pkg:internal_external_validation" in figs:
        w(f"![Internal consistency]({figs['pkg:internal_external_validation']})")
        w("")
        w("Figure 4.3c - Internal-consistency checks (evidence package).")
        w("")

    # ---- 4.2
    w("## 4.2 Part 2 - Physical drivers of the deviation")
    w("")
    w("Each driver's mass-weighted <delta_n_i> was converted into a relative contribution f_i = |<delta_n_i>| / "
      "sum |<delta_n_j>| x 100% (sums to 100% for every snapshot).")
    w("")
    order = mean_contrib.sort_values(ascending=False)
    w("* **Overall ranking (mean f_i):** " + "; ".join(f"{DRIVER_NAMES[k]} {v:.1f}%" for k, v in order.items()) + ".")
    w("* **Dominant driver per snapshot:** " + "; ".join(f"{DRIVER_NAMES[k]} in {v}" for k, v in dominant.items())
      + f" of {len(f)} snapshots.")
    conv_early = contrib.merge(f[["star_id", "evolution_stage"]], on="star_id")
    stage_tab = t["t4_06_driver_contribution_by_stage"].set_index("evolution_stage")
    def _top(stage: str) -> str:
        row = stage_tab.loc[stage].sort_values(ascending=False)
        return f"{row.index[0].replace(' (%)', '').lower()} {row.iloc[0]:.0f}%, then {row.index[1].replace(' (%)', '').lower()} {row.iloc[1]:.0f}%"
    w("* **By evolutionary stage** (Table 4.6): " + "; ".join(f"{s}: {_top(s)}" for s in stage_tab.index) + ". "
      "Convection controls the fully convective pre-main-sequence models, central energy concentration (with "
      "degeneracy) the main sequence, and radiation pressure every post-main-sequence stage.")
    star_tab = t["t4_05_driver_contribution_by_star"].set_index("initial_mass_msun")["Radiation pressure (%)"]
    w(f"* **By mass** (Table 4.5): the radiation-pressure share grows with mass among the evolved-track stars, from "
      f"{star_tab.loc[1.2]:.0f}% at 1.2 Msun to {star_tab.loc[5.0]:.0f}% at 5 Msun, while the 0.8 and 1.0 Msun samples "
      "(pre-main-sequence and main-sequence only) are convection-dominated.")
    w(f"* The composition-gradient term is negligible everywhere (mean f_mu = {mean_contrib['delta_n_mu']:.2f}%); "
      "with the Chapter 3 coefficient (0.8) and H_rho in units of R it cannot compete with the other drivers.")
    err = d["driver_err"]
    max_theory_sigma = float(np.sqrt(sum(err[f"sigma_{drv}"] ** 2 for drv in DRIVERS)).max())
    rel = lambda drv: (err[f"sigma_{drv}"] / err[drv].abs().where(err[drv].abs() > 0)).median()
    w(f"* **Error propagation** (1% input uncertainty, 500 seeded Monte Carlo draws per snapshot, propagated over "
      "every zone of the profile; Table 4.7). Each radial driver is propagated through the same mass-weighted average "
      "that enters delta_global, under two error models: independent per-zone errors (every zone of every input gets "
      "its own factor) and zone-correlated errors (one factor per input, shared by all zones). Radiation pressure: "
      f"median sigma {err['sigma_delta_n_rad'].median():.1e} per-zone and {err['sigma_delta_n_rad_correlated'].median():.1e} "
      f"correlated on a median <delta_n_rad> of {err['delta_n_rad'].median():.3f}. Convection: "
      f"{err['sigma_delta_n_conv'].median():.1e} per-zone, {err['sigma_delta_n_conv_correlated'].median():.1e} correlated, "
      f"on a median term of {err['delta_n_conv'].median():.3f}. Degeneracy: {err['sigma_delta_n_deg'].median():.1e} "
      f"per-zone, {err['sigma_delta_n_deg_correlated'].median():.1e} correlated, on {err['delta_n_deg'].median():.3f}. "
      "Composition gradient: the term is built on d ln mu / d ln r, so independent per-zone noise is amplified by the "
      f"inverse grid spacing (median sigma {err['sigma_delta_n_mu'].median():.1e}, median ratio sigma/term "
      f"{rel('delta_n_mu'):.1f}), while a zone-correlated error in mu cancels in the derivative and leaves only the "
      f"H_rho scaling (median {err['sigma_delta_n_mu_correlated'].median():.1e}). The composition term is too small to "
      f"matter either way (max {err['delta_n_mu'].max():.3f} + per-zone sigma {err['sigma_delta_n_mu'].max():.3f}). The "
      "nuclear-concentration term is a ratio of two radial integrals (core vs total nuclear luminosity): a 1% relative "
      f"error that is the same in every zone cancels exactly (sigma {err['sigma_delta_n_nuc_correlated'].max():.1e}), and "
      f"independent 1% per-zone errors give a median sigma of {err['sigma_delta_n_nuc'].median():.1e} "
      f"(max {err['sigma_delta_n_nuc'].max():.1e}) on a median term of {err['delta_n_nuc'].median():.3f}. The term is "
      f"capped at 0.5 when all nuclear burning lies inside 0.1 R, which holds for "
      f"{int((err['delta_n_nuc'] >= 0.4999).sum())} of {len(err)} snapshots; there the ratio is insensitive to input "
      "errors. An earlier nuclear estimate that shifted every zone by 1% of the peak value (kept as "
      f"`sigma_delta_n_nuc_additive_offset`, median {err['sigma_delta_n_nuc_additive_offset'].median():.2f}) overstated "
      "the error by adding luminosity to the envelope. The earlier single-layer (innermost zone) values are kept as "
      "`*_center` columns in `driver_error_propagation.csv`; they are not the quantity used in delta_global. "
      f"Summed in quadrature, the largest per-zone driver sigma on any snapshot is "
      f"{max_theory_sigma:.3f}, against the anomaly threshold of 5.")
    w("")
    w(f"![Figure 4.4]({figs['drivers']})")
    w("")
    w("Figure 4.4 - Mean relative contribution of each driver per star.")
    w("")
    w("Table 4.5 - Mean contribution per star, % (`tables/t4_05_driver_contribution_by_star.csv`)")
    w("")
    w(_md_table(t["t4_05_driver_contribution_by_star"], {c: ".1f" for c in t["t4_05_driver_contribution_by_star"].columns[1:]}
                | {"initial_mass_msun": "g"}))
    w("")
    w("Table 4.6 - Mean contribution per evolutionary stage, % (`tables/t4_06_driver_contribution_by_stage.csv`)")
    w("")
    w(_md_table(t["t4_06_driver_contribution_by_stage"], {c: ".1f" for c in t["t4_06_driver_contribution_by_stage"].columns[1:]}))
    w("")
    w("Table 4.7 - Driver statistics (`tables/t4_07_driver_statistics.csv`)")
    w("")
    w(_md_table(t["t4_07_driver_statistics"], {"Mean contribution (%)": ".1f",
                                               "Median sigma (1% input error; innermost layer, nuclear term over all zones)": ".2e"}))
    w("")
    for key, caption in (("pkg:driver_error_propagation", "Driver values with propagated uncertainty (evidence package)."),
                         ("pkg:driver_delta_global_correlation", "Correlation of each driver with delta_global (evidence package)."),
                         ("pkg:contribution_percentages", "Contribution percentages per snapshot (evidence package).")):
        if key in figs:
            w(f"![{caption}]({figs[key]})")
            w("")
            w(f"Figure - {caption}")
            w("")

    # ---- 4.3
    w("## 4.3 Part 3 - Global comparison and anomaly screening")
    w("")
    w("The master residual delta_global = (n_observed - n_base) - sum <delta_n_i> was evaluated for every snapshot "
      f"(n_base = 1.5 for {int((f['n_base']==1.5).sum())} snapshots and 3.0 for {int((f['n_base']==3.0).sum())}); a "
      "snapshot is anomalous when |delta_global| > 5.")
    w("")
    w(f"### 4.3.1 Anomaly rate")
    w("")
    w(f"* **Eligible snapshots:** {a['eligible_snapshots']}; **anomalous:** {a['eligible_anomalies']}; "
      f"**anomaly rate {_pct(a['anomaly_rate'])}**.")
    w(f"* **Denominator:** N_main = N_total - N_late - N_stuck = {rec['n_total']} - {rec['n_late']} - "
      f"{rec['n_stuck']} = {rec['n_main']}, so the rate is {a['eligible_anomalies']}/{rec['n_main']}.")
    if without.get("snapshots"):
        failures = without.get("analysis_failures", 0)
        w(f"* **Sensitivity check:** with both excluded groups included, {without['anomalies']} of {without['snapshots']} "
          f"screened snapshots are anomalous ({_pct(without['anomaly_rate'])})"
          + (f"; {failures} further snapshot(s) could not be analysed at all." if failures else "."))
    w(f"* All {len(anomalies)} anomalies are **post-core-helium-burning** snapshots of the {anomaly_masses} Msun tracks; "
      f"no pre-main-sequence, main-sequence or core-helium-burning snapshot is anomalous "
      f"(max |delta_global| among the {len(early)} pre-MS/MS snapshots: {_f(early['delta_global'].abs().max(), 2)}).")
    w(f"* Every anomaly has **delta_global < 0**: the five-driver model *over*-predicts the deviation "
      f"(mean delta_n_theory {_f(anomalies['delta_n_theory'].mean(), 2)} vs observed {_f(anomalies['delta_n_observed'].mean(), 2)}), "
      f"driven by the radiation-pressure term (mean delta_n_rad {_f(anomalies['delta_n_rad'].mean(), 2)} in anomalies). "
      f"{int(anomalies['at_n_bound'].sum())} of the {len(anomalies)} anomalies also have n_global at the fitter bound.")
    robust = anomalies[anomalies["anomaly_verdict_robust"].astype(bool)]
    fragile = anomalies[~anomalies["anomaly_verdict_robust"].astype(bool)]
    elig = f[f["included_in_anomaly_rate"].astype(bool)]
    new_elsewhere = elig[(elig["classification"] != "Anomaly") & (elig["anomaly_grid_count"] > 0)]
    w(f"* **Robustness to the radial grid** (Tables 4.10b and 4.10c). n_global was refitted on 500-point grids uniform "
      "in enclosed mass and in log r and on the native MESA grid, and delta_global recomputed with the driver terms "
      "unchanged (delta_global shifts by exactly the change in n_global). "
      + "; ".join(f"{GRID_NAMES[g]}: {int(elig[f'anomalous_{g}'].sum())} anomalous" for g in GRIDS) + ". "
      f"**{len(robust)} of the {len(anomalies)} anomalies are anomalous on every grid**; "
      f"{_bound_everywhere(robust)} of them have n_global at the n = 8 bound on every grid (lowest n_global of the "
      f"{len(robust)} on any grid: {_f(_min_grid_n(robust), 2)}), so their |delta_global| is set partly by the cap and "
      f"is a lower limit on how far the driver model misses, not a measured value. The other {len(fragile)} depend on "
      "the grid: the log-r and native grids, which sample the core densely, raise n_global (towards or onto the "
      "bound) and bring delta_global back inside the threshold; the uniform-mass grid barely changes n_global. "
      + (f"{len(new_elsewhere)} snapshot(s) normal on the analysis grid become anomalous on another grid."
         if len(new_elsewhere) else "No snapshot that is normal on the analysis grid becomes anomalous on another grid.")
      + " The anomaly rate is therefore reported with this range, not as a single number.")
    w("")
    w("**Interpretation.** In this sample the screen flags giants whose structure lies outside the validity of the "
      "five-driver corrections (and partly outside the fitter's n range), not stars with unexplained missing physics. "
      "These are the expected failure modes of the method and should be reported as such; the screen correctly "
      "returns *normal* for every main-sequence and pre-main-sequence model.")
    w("")
    w(f"![Figure 4.5]({figs['delta_global']})")
    w("")
    w("Figure 4.5 - delta_global for every eligible snapshot; dashed lines at +/-5.")
    w("")
    w("Table 4.8 - Global residual per star (`tables/t4_08_global_residual_by_star.csv`)")
    w("")
    w(_md_table(t["t4_08_global_residual_by_star"], {"initial_mass_msun": "g"}))
    w("")
    w("Table 4.9 - Anomalies per evolutionary stage (`tables/t4_09_anomaly_by_stage.csv`)")
    w("")
    w(_md_table(t["t4_09_anomaly_by_stage"]))
    w("")
    w("Table 4.10 - Anomalous snapshots (`tables/t4_10_anomalous_snapshots.csv`)")
    w("")
    w(_md_table(t["t4_10_anomalous_snapshots"], {"initial_mass_msun": "g", "age_gyr": ".3f"}))
    w("")
    w("Table 4.10b - Anomaly count when n_global is fitted on each radial grid "
      "(`tables/t4_10b_anomaly_count_by_grid.csv`)")
    w("")
    w(_md_table(t["t4_10b_anomaly_count_by_grid"]))
    w("")
    w("Table 4.10c - delta_global per grid for every snapshot flagged on at least one grid "
      "(`tables/t4_10c_anomaly_verdict_by_grid.csv`)")
    w("")
    w(_md_table(t["t4_10c_anomaly_verdict_by_grid"], {"initial_mass_msun": "g", "age_gyr": ".3f",
              **{c: ".2f" for c in t["t4_10c_anomaly_verdict_by_grid"].columns if c.startswith(("n_global", "delta_global"))}}))
    w("")
    w("### 4.3.2 Excluded snapshots")
    w("")
    w("Reported as their own line item, not part of the table or the rate above "
      "(`tables/t4_11_excluded_snapshots.csv`):")
    w("")
    w("| Exclusion group | `exclusion_reason` | Count | Reason |")
    w("| :--- | :--- | ---: | :--- |")
    w(f"| Age > 14 Gyr (N_late) | `{age_ex['exclusion_reason']}` | {age_ex['count']} | {age_ex['reason']} |")
    w(f"| Piecewise fit success=False (N_stuck) | `{pw_ex['exclusion_reason']}` | {pw_ex['count']} | {pw_ex['reason']} |")
    w("")
    w(f"**Reconciliation:** N_total = N_main + N_late + N_stuck, i.e. {rec['n_total']} = {rec['n_main']} + "
      f"{rec['n_late']} + {rec['n_stuck']}. A snapshot in both groups is counted once, under age "
      f"({rec['overlap_count']} such snapshot(s) in this sample).")
    w("")
    for label, group in (("Age > 14 Gyr", age_ex), ("Piecewise fit not converged", pw_ex)):
        ids = group["star_profile_ids"]
        w(f"{label} ({group['count']}): " + (", ".join(f"`{i}`" for i in ids) if ids else "none") + ".")
        w("")
    w("Per-track age exclusions among the screened snapshots: "
      + "; ".join(f"{k} {v}" for k, v in age_ex["per_track"].items() if v) + ".")
    w("")
    if dups.get("count"):
        w(f"Before sampling, {dups['count']} snapshot(s) were dropped as copies of a snapshot of an earlier track "
          f"({dups['aged_14_gyr_or_less']} aged 14 Gyr or less, {dups['older_than_14_gyr']} older): "
          + "; ".join(f"{k} {v['count']} (copies of {', '.join(v['duplicate_of'])})"
                      for k, v in dups["per_track"].items())
          + f". {dups['reason']} The list is `source_data/duplicate_snapshots.csv`.")
        w("")
    if pool.get("count") is not None:
        w(f"Across every snapshot of the analysed tracks, before the per-track subsample, {pool['count']} are older "
          "than 14 Gyr: " + "; ".join(f"{k} {v['older_than_14_gyr']} of {v['total_snapshots']}"
                                      for k, v in pool["per_track"].items() if v["older_than_14_gyr"])
          + ". This track-pool count is not part of the reconciliation above.")
        w("")
    stuck_pool = pw_ex.get("track_pool")
    if stuck_pool:
        listed = "; ".join(f"{s['track_id']} profile {s['profile_number']} ({s['message']})"
                           for s in stuck_pool["snapshots"])
        w(f"Across every snapshot aged 14 Gyr or less, before the per-track subsample, {stuck_pool['count']} of "
          f"{stuck_pool['analysed_snapshots']} piecewise fits are flagged success=False"
          + (f": {listed}" if listed else "")
          + ". This track-pool count is not part of the reconciliation above either.")
        w("")
    w("The full Section 4.3 table with a diagnostic reason for every snapshot is "
      "`source_data/section_4_3_anomaly_screening.md`.")
    w("")

    # ---- 4.4
    w("## 4.4 Part 4 - Physics-informed neural network")
    w("")
    cfg = (loto or {}).get("training_config", {})
    w("### 4.4.1 Training")
    w("")
    w(f"The PINN (15-feature physics encoder, additive radial attention with {cfg.get('num_heads', 1)} head, decoupled "
      "delta_n and profile heads) was trained with the Chapter 3 protocol: 70/15/15 split, batch 32, Adam lr 1e-3 with "
      "weight decay 1e-4, learning rate halved every 50 epochs, early stopping after 20 stale epochs (max 300), "
      "gradient clipping at 1.0, mixed precision on CUDA, physics-loss weight 0.01, seed 42.")
    w("")
    w(_md_table(t["t4_12_pinn_training"], {"Best validation loss": ".5f", "Test loss": ".5f"}))
    w("")
    if "training" in figs:
        w(f"![Figure 4.6]({figs['training']})")
        w("")
        w("Figure 4.6 - Training history of the final checkpoint.")
        w("")
    w("Losses are MSE of the sign-log-transformed delta_n plus MSE of the normalised profiles.")
    w("")
    if loto:
        lt = t["t4_13_leave_one_track_out"]
        rs_l, grp = loto["random_split"]["summary"], loto["groups"]
        n_seeds_l = len(loto["seeds"])
        worse = loto["stars_with_mean_held_out_data_loss_above_random_split"]
        small = [(k, v["snapshots"]) for k, v in loto["per_star"].items()
                 if any(r.startswith("small set") for r in v["reasons"])]
        inner = lt[lt["position"] == "interpolation"]
        w("### 4.4.2 Generalisation to unseen stars (leave-one-track-out)")
        w("")
        w("The random split above places neighbouring snapshots of every star in both training and test, so its test "
          "loss measures interpolation within known stars. To test generalisation, every snapshot of one star was held "
          f"out, the model was trained on the other {len(loto['star_roles']['stars']) - 1} stars (early stopping on "
          f"{loto['validation_for_early_stopping']}) and evaluated on the held-out star; this was repeated for all "
          f"{len(lt)} stars and {n_seeds_l} seeds (seeds {', '.join(map(str, loto['seeds']))}) with the final "
          f"configuration ({cfg.get('num_heads')} attention head, {cfg.get('epochs')} epochs max). Baseline: random-split "
          f"test data loss {_f(rs_l['data_loss']['mean'], 5)} ± {_f(rs_l['data_loss']['std'], 5)} (mean ± sd over the "
          "same seeds). Data loss = MSE(delta_n) + MSE(profiles); the physics residual is reported separately.")
        w("")
        w(f"* Interpolation stars ({', '.join(grp['interpolation_stars']['stars'])} Msun): held-out data loss is "
          f"{_f(inner['ratio_to_random_split_mean'].min(), 2)}-{_f(inner['ratio_to_random_split_mean'].max(), 2)}x the "
          f"baseline (group mean {_f(grp['interpolation_stars']['data_loss']['mean'], 4)} ± "
          f"{_f(grp['interpolation_stars']['data_loss']['std'], 4)}).")
        w(f"* Extrapolation stars ({', '.join(grp['extrapolation_stars']['stars'])} Msun): "
          + "; ".join(f"{r.held_out_star_msun:g} Msun {r.ratio_to_random_split_mean:.1f}x"
                      for r in lt[lt["position"] == "extrapolation"].itertuples())
          + f" (group mean {_f(grp['extrapolation_stars']['data_loss']['mean'], 4)} ± "
          f"{_f(grp['extrapolation_stars']['data_loss']['std'], 4)}).")
        if small:
            w("* Small held-out sets (noisy single-star estimates): "
              + ", ".join(f"{k} Msun ({n} snapshots)" for k, n in small) + ".")
        w(f"* {len(worse)} of {len(lt)} held-out stars have a mean held-out data loss above the random-split baseline"
          + (f" ({', '.join(worse)} Msun)" if worse else "")
          + f"; mean over stars {_f(grp['all_stars']['data_loss']['mean'], 4)} ± "
          f"{_f(grp['all_stars']['data_loss']['std'], 4)}, median {_f(grp['all_stars']['median_data_loss']['mean'], 4)} ± "
          f"{_f(grp['all_stars']['median_data_loss']['std'], 4)}.")
        if worse:
            w("* **The random-split test loss therefore overstates generalisation to unseen stars.**")
        w("")
        rs_star = d["rs_star"]
        if rs_star:
            ps, overall = rs_star["per_star"], rs_star["overall"]
            test_all, median_train = overall["test"]["data_loss"], rs_star["median_star_train_data_loss"]
            w("To separate a lack of coverage from a star the model cannot fit at all, the random-split loss was "
              f"broken down by star (`outputs/per_star_random_split/`, the random-split models of seeds "
              f"{', '.join(map(str, rs_star['seeds']))}, retrained identically). Overall random-split test data loss "
              f"{_f(test_all['mean'], 5)} ± {_f(test_all['std'], 5)}; median training loss over stars "
              f"{_f(median_train, 5)}.")
            w("")
            if small:
                w("* The random-split test set contains "
                  + "; ".join(f"{'/'.join(map(str, ps[k]['test']['snapshots_per_seed']))} snapshots of the {k} Msun "
                              "star" for k, _ in small)
                  + " (per seed), so the random-split baseline hardly measures these stars.")
            for k in worse:
                v = ps.get(k)
                if not v or not v["train"]["data_loss"]:
                    continue
                tr, te, ratio = v["train"]["data_loss"], v["test"]["data_loss"], v["held_out_to_seen_test_ratio"]
                if tr["mean"] > median_train:
                    w(f"* {k} Msun has a training loss above the median star even when its snapshots are in training "
                      f"({_f(tr['mean'], 4)} ± {_f(tr['std'], 4)} vs median {_f(median_train, 4)}), so it is "
                      "fitted worse than most stars whether seen or not.")
                elif te and te["mean"] <= test_all["mean"]:
                    per_seed = [x for x in v.get("held_out_to_seen_test_ratio_per_seed", []) if x is not None]
                    span = f", {min(per_seed):.1f}-{max(per_seed):.1f}x across seeds" if per_seed else ""
                    w(f"* {k} Msun is fitted at least as well as the average star when its snapshots are in training "
                      f"(test loss {_f(te['mean'], 5)}), but its held-out loss is {_f(ratio['mean'], 1)} ± "
                      f"{_f(ratio['std'], 1)}x that{span}: the model can represent this star, so the held-out failure "
                      "points to missing coverage by neighbouring stars rather than to the star itself.")
                elif te:
                    w(f"* {k} Msun: test loss when seen {_f(te['mean'], 5)} (above the overall "
                      f"{_f(test_all['mean'], 5)}); held-out / seen {_f(ratio['mean'], 1)} ± {_f(ratio['std'], 1)}x.")
            w("")
        if "loto" in figs:
            w(f"![Figure 4.7]({figs['loto']})")
            w("")
            w(f"Figure 4.7 - Held-out data loss relative to the random-split test data loss (log scale; mean ± sd over "
              f"{n_seeds_l} seeds).")
            w("")
        w(f"Table 4.11 - Leave-one-track-out results, mean ± sd over {n_seeds_l} seeds "
          "(`tables/t4_13_leave_one_track_out.csv`)")
        w("")
        w(_md_table(lt, {"held_out_star_msun": "g", "data_loss_mean": ".5f", "data_loss_sd": ".5f",
                         "physics_residual_mean": ".4f", "ratio_to_random_split_mean": ".2f",
                         "ratio_to_random_split_sd": ".2f", "seen_train_data_loss_mean": ".5f",
                         "seen_test_data_loss_mean": ".5f", "held_out_to_seen_ratio_mean": ".1f"}))
        if d["rs_star"]:
            w("")
            w("`seen_*` columns: the same star when its snapshots are in the random split (training and test loss, "
              "test snapshots per seed); `held_out_to_seen_ratio` = held-out loss / that test loss, same seed.")
        w("")
    if d["heads"]:
        h = d["heads"]
        rs, lo = h["random_split"], h["leave_one_track_out"]
        lo_heads, hi_heads = min(h["heads"]), max(h["heads"])
        key = f"{hi_heads}_vs_{lo_heads}"
        s = rs["summary"]
        pair = rs["paired_comparison"][key]["test_loss"]
        mean_pair = lo["paired_comparison"][key]["mean_over_stars"]
        median_pair = lo["paired_comparison"][key]["median_over_stars"]
        lo_s = lo["summary"]
        n_seeds = len(h["seeds"])
        p_values = [pair["paired_t_p_value"], mean_pair["paired_t_p_value"], median_pair["paired_t_p_value"]]
        w("### 4.4.3 Number of attention heads")
        w("")
        w(f"Chapter 3 specifies a multi-head attention layer. {lo_heads} and {hi_heads} heads were compared with the "
          f"same configuration and {n_seeds} seeds (same seed = same split for both head counts) on the "
          f"{h['dataset_check']['samples']}-snapshot dataset, on the random split and with each of the "
          f"{len(lo['held_out_masses'])} stars held out in turn.")
        w("")
        w(f"* Random split: {lo_heads} head gave test loss {_f(s[str(lo_heads)]['test_loss']['mean'], 4)} +/- "
          f"{_f(s[str(lo_heads)]['test_loss']['std'], 4)} and {hi_heads} heads "
          f"{_f(s[str(hi_heads)]['test_loss']['mean'], 4)} +/- {_f(s[str(hi_heads)]['test_loss']['std'], 4)}; "
          f"paired by seed, {hi_heads} heads were better on {pair['seeds_where_more_heads_is_better']}/"
          f"{len(pair['seeds'])} seeds, mean difference {pair['mean_difference']:+.4f}, paired t-test "
          f"p = {pair['paired_t_p_value']:.2f}.")
        w(f"* Held-out stars: mean held-out loss over stars {_f(lo_s[str(lo_heads)]['mean_over_stars']['mean'], 4)} "
          f"+/- {_f(lo_s[str(lo_heads)]['mean_over_stars']['std'], 4)} ({lo_heads} head) and "
          f"{_f(lo_s[str(hi_heads)]['mean_over_stars']['mean'], 4)} +/- "
          f"{_f(lo_s[str(hi_heads)]['mean_over_stars']['std'], 4)} ({hi_heads} heads); paired difference "
          f"{mean_pair['mean_difference']:+.4f}, {hi_heads} heads better on "
          f"{mean_pair['seeds_where_more_heads_is_better']}/{len(mean_pair['seeds'])} seeds, "
          f"p = {mean_pair['paired_t_p_value']:.2f}. Median over stars: paired difference "
          f"{median_pair['mean_difference']:+.4f}, better on {median_pair['seeds_where_more_heads_is_better']}/"
          f"{len(median_pair['seeds'])} seeds, p = {median_pair['paired_t_p_value']:.2f}.")
        w("")
        verdict = ("No difference is significant at p < 0.05" if min(p_values) >= 0.05
                   else "At least one difference is significant at p < 0.05")
        w(f"{verdict}, so more heads give no demonstrated benefit and the final model uses "
          f"{json.loads((ROOT / 'configs' / 'pinn_training.json').read_text(encoding='utf-8'))['num_heads']} head; "
          "the layer supports any head count (`num_heads` in `configs/pinn_training.json`).")
        w("")
        if "heads" in figs:
            w(f"![Figure 4.8]({figs['heads']})")
            w("")
            w("Figure 4.8 - Loss per seed for each head count on the random split (left) and held out stars, mean "
              "over stars (right); grey lines join runs with the same seed.")
            w("")
        w("Table 4.12 - Random-split test loss per seed (`tables/t4_14_attention_heads.csv`)")
        w("")
        w(_md_table(t["t4_14_attention_heads"], {c: ".5f" for c in t["t4_14_attention_heads"].columns[1:]} | {"seed": "g"}))
        w("")
        w(f"Table 4.13 - Held-out loss per star, mean and sd over {n_seeds} seeds "
          "(`tables/t4_14b_attention_heads_held_out.csv`)")
        w("")
        hb = t["t4_14b_attention_heads_held_out"]
        w(_md_table(hb, {c: ".5f" for c in hb.columns if c.startswith("held_out_loss")}
                    | {"held_out_initial_mass_msun": "g"}))
        w("")

    # ---- 4.5
    ms = ext["model_s"]
    kl = ext["kepler_legacy"]
    w("## 4.5 External validation")
    w("")
    w("Following Chapter 3, the computed results were compared with the Standard Solar Model and with asteroseismic "
      "benchmark stars using `stellar_analyzer.core.external_validation` (Table 4.14).")
    w("")
    w(f"* **Model S** vs the 1.0 Msun MESA-Web snapshot at {ms['computed_age_gyr']:.2f} Gyr: "
      f"delta_n = {ms['delta_n']:+.3f} (n_global {ms['reference_n_global'] + ms['delta_n']:.2f} vs "
      f"{ms['reference_n_global']:.2f} for Model S with the same fitter); density-profile RMS {_pct(ms['rms'])}; "
      f"PSI = {ms['psi']:.3f}; central-pressure error {_pct(ms['central_value_error'])}; consistency threshold "
      f"{ms['consistency_threshold']:g}, result **{'consistent' if ms['consistent'] else 'not consistent'}**. The reference is "
      f"the full {ms['reference_rows']}-row Model S table, and Model S is fitted on the same kind of grid as the MESA star "
      f"({ms['reference_fit_grid']}). Fitted on its own native grid instead, Model S gives n = "
      f"{ms['reference_n_global_native_grid']:.2f}; the n_global of a profile depends on its radial sampling "
      "(Section 4.1.3), so only matched-grid values are compared. An earlier version fitted Model S on a sparse "
      "34-row subset at its native sampling and reported a spurious delta_n of about +0.6.")
    w(f"* **Kepler LEGACY** (Silva Aguirre et al. 2017): {kl['consistent']} of {kl['stars']} benchmark stars "
      f"consistent; mean |fractional mass offset| {_pct(kl['mean_abs_mass_offset'])}, mean combined mass/age RMS "
      f"{_pct(kl['mean_rms'])}. The catalogue has no internal profiles, so this is a fundamental-parameter check "
      "(mass, age) against the nearest-mass track (1.5 Msun) at the nearest age, limited by the coarse age sampling "
      "of that track.")
    w(f"* **PSI status:** {ext['psi_status']}")
    w("")
    if "model_s" in figs:
        w(f"![Figure 4.9]({figs['model_s']})")
        w("")
        w("Figure 4.9 - Density profile of the solar-age MESA-Web model and Model S.")
        w("")
    w("Table 4.14 - External validation (`tables/t4_15_external_validation.csv`)")
    w("")
    w(_md_table(t["t4_15_external_validation"][["benchmark_id", "computed_track", "computed_profile_number",
                                                "computed_age_gyr", "delta_n", "rms", "psi", "central_value_error",
                                                "consistent"]],
                {"computed_age_gyr": ".2f"}))
    w("")
    w("For Kepler rows, delta_n is the fractional mass offset and central_value_error the fractional age offset.")
    w("")

    # ---- 4.6 summary
    w("## 4.6 Summary against the objectives")
    w("")
    w("| Objective | Result |")
    w("| :--- | :--- |")
    w(f"| 2.1 Quantify the polytropic deviation | n_global {_f(f['n_global'].min(), 2)}-{_f(f['n_global'].max(), 2)} "
      f"with bootstrap sigma_n ~ {_f(f['sigma_n'].median(), 3)}; strong, systematic dependence on evolutionary stage and "
      "mass; no single n fits a star (local and piecewise indices). |")
    w(f"| 2.2 Identify the physical drivers | Radiation pressure ({mean_contrib['delta_n_rad']:.0f}%) and convection "
      f"({mean_contrib['delta_n_conv']:.0f}%) dominate on average: convection before the main sequence, nuclear "
      f"concentration on it, radiation pressure after it (growing with mass); composition gradient is negligible. Anomaly screen: {_pct(a['anomaly_rate'])} "
      "anomalous, all evolved giants outside the drivers' validity. |")
    if loto:
        worse = loto["stars_with_mean_held_out_data_loss_above_random_split"]
        w(f"| 2.3 Computational package | CLI + evidence package; PINN test loss {_f(m['test_loss'], 5)} (random split); "
          f"on {len(worse)} of {len(loto['per_star'])} unseen stars the held-out loss is above the random-split loss "
          f"(LOTO, {len(loto['seeds'])} seeds). |")
    w("")

    # ---- 4.7 limitations
    anom_all = f[f["classification"] == "Anomaly"]
    robust_all = anom_all[anom_all["anomaly_verdict_robust"].astype(bool)]
    w("## 4.7 Limitations and open items (state these in the thesis)")
    w("")
    w(f"1. **Sample scope.** {n_stars} MESA-Web stars, 0.8-5 Msun, Z = 0.02 only; not 0.1-10 Msun and not the "
      ">50,000-model MIST/BaSTI grid described in Chapter 1. The scope statement must be narrowed to match.")
    w(f"2. **Fitter bound.** {len(at_bound)} evolved snapshots hit n_global = 8 (unconstrained).")
    w(f"3. **Piecewise vs global chi^2.** The reported chi^2 values are on different quantities; the like-for-like "
      f"F-test (Section 4.1.3) favours the three-zone fit for {f_sig} of {len(f)} snapshots.")
    w(f"4. **Radial grid.** The MESA inputs are in hydrostatic balance ({hydro_pass}/{len(f)}), but the "
      f"{_grid_points(f)}-point uniform grid under-resolves the cores of evolved stars, and n_global changes with "
      "the sampling (Tables 4.4b, 4.4c). No grid is preferred: for evolved stars a single Lane-Emden index does not "
      "describe both core and envelope, so a grid uniform in mass or log r would give different, not better, values. "
      "The uniform-r grid is kept and the dependence is reported as a robustness check rather than corrected.")
    w(f"5. **Anomalies** are all evolved giants where the driver model over-predicts the deviation; no candidate with "
      f"unexplained physics was found in this sample. {len(robust_all)} of {len(anom_all)} are anomalous on every "
      f"radial grid, with n_global at or near the n = 8 bound on every grid (lowest {_f(_min_grid_n(robust_all), 2)}); "
      "the rest depend on the grid (Table 4.10b).")
    if loto:
        small = [f"{k} Msun: {v['snapshots']}" for k, v in loto["per_star"].items()
                 if any(r.startswith("small set") for r in v["reasons"])]
        worse = loto["stars_with_mean_held_out_data_loss_above_random_split"]
        w(f"6. **PINN generalisation** to an unseen star is worse than the random-split test loss suggests for "
          f"{len(worse)} of {len(loto['per_star'])} stars (Section 4.4.2)"
          + (f"; under-sampled stars ({'; '.join(small)} snapshots) give noisy estimates" if small else "")
          + ("; these stars also have a training loss above the median star when their snapshots are in training"
             if small and d["rs_star"] and all(
                 k in d["rs_star"]["stars_with_train_loss_above_median"]
                 for k in (s.split(" Msun")[0] for s in small)) else "")
          + ".")
    else:
        w("6. **PINN generalisation** to unseen stars has not been evaluated (no leave-one-track-out results).")
    w("7. **PSI** is an operational definition, not a formula from the literature.")
    w(f"8. **Model S comparison** covers one solar-age snapshot; delta_n = {ms['delta_n']:+.3f} on matched grids, but "
      "the absolute n_global of both depends on the radial grid (Section 4.1.3).")
    w("9. **PostgreSQL storage** is implemented and unit-tested, but its integration tests have not yet run against a "
      "live database.")
    w("")
    w("## Files in this folder")
    w("")
    w("* `tables/` - every table above as CSV.")
    w("* `figures/` - every figure above (300 dpi PNG); `pkg_*` figures come from the evidence package.")
    w("* `source_data/` - copies of the evidence files the numbers are read from (see `source_data/INDEX.md`).")
    return "\n".join(lines) + "\n"


SOURCE_FILES = [
    (P1 / "global_fits.csv", "Global n fits per snapshot"),
    (P1 / "piecewise_fits.csv", "Piecewise fits per snapshot"),
    (P1 / "internal_consistency.csv", "Global vs local n, chi^2 comparison"),
    (P1 / "local_indices.csv", "n_local(r) for every snapshot ({n_points} points each)"),
    (P1 / "local_n_error_propagation.csv", "n_local with propagated uncertainty"),
    (P1 / "bootstrap_protocol.json", "Bootstrap sigma_n per snapshot (1000 resamples)"),
    (P1 / "global_parameters.csv", "Mass, radius, Teff, L, age, stage per snapshot"),
    (P1 / "quality_checks.csv", "Preprocessing / hydrostatic checks (native grid and 500-point regrid)"),
    (P1 / "grid_sensitivity.csv", "n_global and anomaly verdict on the uniform-r, uniform-mass, log-r and native grids"),
    (P1 / "source_manifest.csv", "Provenance and SHA-256 of every raw profile"),
    (P2 / "deviation_summary.csv", "Mass-weighted delta_n_i per snapshot"),
    (P2 / "driver_error_propagation.csv", "Driver uncertainties (1% input error)"),
    (P2 / "radiation_error_propagation.csv", "Radiation-term error propagation"),
    (P3 / "global_residuals.csv", "delta_global per snapshot"),
    (P3 / "contribution_percentages.csv", "f_i per driver per snapshot"),
    (P3 / "anomaly_screening.csv", "Classification per snapshot"),
    (P3 / "anomaly_rate_summary.json", "Anomaly rate and exclusion counts"),
    (P3 / "excluded_snapshots.csv", "Excluded snapshots with reasons"),
    (P3 / "duplicate_snapshots.csv", "Snapshots dropped as copies of an earlier track's snapshot"),
    (P3 / "section_4_3_anomaly_screening.md", "Full Section 4.3 text and table"),
    (P4 / "machine_learning" / "training_readiness.json", "PINN metrics, LOTO, attention comparison"),
    (P4 / "validation" / "external_validation.csv", "Model S / Kepler LEGACY comparison"),
    (P4 / "validation" / "external_validation_summary.json", "External validation summary and PSI status"),
    (P4 / "validation" / "validation_summary.json", "Validation summary"),
    (ROOT / "outputs" / "loto_validation" / "results.json", "Leave-one-track-out results (multi-seed)"),
    (ROOT / "outputs" / "per_star_random_split" / "results.json", "Per-star loss on the random split (multi-seed)"),
    (ROOT / "outputs" / "attention_heads_comparison_dedup_12track" / "results.json", "Attention-head comparison raw results"),
    (ROOT / "data" / "raw" / "mesa_web_jobs_manifest.csv", "MESA-Web jobs, masses, duplicates"),
    (ROOT / "data" / "reference" / "model_s_profile_full.csv", "Model S reference (full 2482-row table)"),
    (ROOT / "data" / "reference" / "kepler_legacy_sample.csv", "Kepler LEGACY reference sample"),
    (ROOT / "configs" / "pinn_training.json", "PINN training configuration"),
    (ROOT / "models" / "README.md", "Checkpoint description"),
]


def main() -> None:
    if OUT.exists():
        resolved = OUT.resolve()
        if resolved.parent != ROOT.resolve() or resolved.name != "chapter4_results":
            raise ValueError(f"Refusing to replace unexpected directory: {resolved}")
        shutil.rmtree(resolved)
    for folder in (TABLES, FIGURES, SOURCE):
        folder.mkdir(parents=True)

    data = load()
    tables = build_tables(data)
    for name, frame in tables.items():
        frame.to_csv(TABLES / f"{name}.csv", index=False)
    figures = build_figures(data)

    index = ["# Source data", "", "Copies of the evidence files the Chapter 4 numbers are read from.", "",
             "| File | Origin | Content |", "| :--- | :--- | :--- |"]
    for path, description in SOURCE_FILES:
        if path.is_file():
            target = SOURCE / path.name
            if target.exists():
                target = SOURCE / f"{path.parent.name}_{path.name}"
            shutil.copy2(path, target)
            index.append(f"| `{target.name}` | `{path.relative_to(ROOT).as_posix()}` | "
                         f"{description.format(n_points=_grid_points(data['frame']))} |")
    index += ["", "Not copied (large): `paper_report_data/02_part2_physical_deviations/radial_deviation_profiles.csv` "
              f"(driver profiles, {_grid_points(data['frame'])} points x every snapshot) and the per-snapshot radial profiles in "
              "`paper_report_data/01_part1_polytropic_indices/profiles/`."]
    (SOURCE / "INDEX.md").write_text("\n".join(index) + "\n", encoding="utf-8")

    (OUT / "chapter4_results_report.md").write_text(build_report(data, tables, figures), encoding="utf-8")
    (OUT / "README.md").write_text(
        "# Chapter 4 results\n\n"
        "* `chapter4_results_report.md` - the results chapter (all numbers, tables, figures, limitations).\n"
        "* `tables/` - CSV of every table. `figures/` - every figure. `source_data/` - the evidence it is built from.\n\n"
        "Regenerate (after `scripts/build_paper_report_data.py`):\n\n"
        "```powershell\n.venv\\Scripts\\python.exe scripts\\build_chapter4_results.py\n```\n",
        encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()

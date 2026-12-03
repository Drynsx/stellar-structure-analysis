"""Plots + descriptions for the Phase 1 uncertainty evidence (error propagation,
local n(r) sigma bands, relative driver contributions).

Called from build_paper_report_data.py so every regenerated evidence package
carries matching PNGs and is picked up by the MANIFEST.csv checksum scan.
Can also run standalone against an already-built paper_report_data/ tree.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DRIVER_COLS = ["delta_n_rad", "delta_n_mu", "delta_n_conv", "delta_n_deg", "delta_n_nuc"]
SIGMA_COLS = ["sigma_delta_n_rad", "sigma_delta_n_mu", "sigma_delta_n_conv", "sigma_delta_n_deg", "sigma_delta_n_nuc"]
DRIVER_LABELS = ["Radiation\npressure", "Composition\ngradient", "Convection", "Degeneracy", "Nuclear\nconcentration"]
PALETTE = ["#2E6F95", "#E68A2E", "#4C9A5B", "#8460A8", "#C4453D"]

plt.rcParams.update({
    "font.size": 13,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "savefig.facecolor": "white",
})


def _short_label(star_id: str) -> str:
    return star_id.replace("mesa_model_", "").replace("_profile", " p")


def _style_axes(ax) -> None:
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)


def _star_order(star_ids: list[str]) -> list[str]:
    return sorted(set(star_ids))


def plot_local_n_error_propagation(part1: Path, rows: list[dict]) -> Path:
    """01_part1_polytropic_indices/plots/local_n_error_propagation.png

    Local polytropic index n(r) with its finite-difference-propagated 1-sigma
    band (from stellar_analyzer.core.uncertainty.propagate_local_n_error),
    one line per star, 50-point radial subsample.
    """

    df = pd.DataFrame(rows)
    stars = _star_order(df["star_id"].tolist())
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(11, 6.5))
    for i, star_id in enumerate(stars):
        grp = df[df["star_id"] == star_id].sort_values("radius_fraction")
        color = cmap(i % 10)
        ax.plot(grp["radius_fraction"], grp["n_local"], linewidth=1.8, color=color,
                label=_short_label(star_id), zorder=3)
        ax.fill_between(grp["radius_fraction"], grp["n_local"] - grp["sigma_n_local"],
                         grp["n_local"] + grp["sigma_n_local"], color=color, alpha=0.18, zorder=2)
    ax.axhline(1.5, color="#222222", linestyle="--", linewidth=1.6, label="Ideal n = 1.5", zorder=1)
    ax.set_xlabel(r"$r / R_\ast$")
    ax.set_ylabel(r"$n_{local}(r) \pm \sigma$")
    ax.set_title("Local Polytropic Index with Propagated Uncertainty")
    ax.legend(fontsize=9, ncol=3, loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc")
    _style_axes(ax)
    fig.tight_layout()
    out_dir = part1 / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "local_n_error_propagation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    (out_dir / "local_n_error_propagation.md").write_text(
        "# Local n(r) Error Propagation\n\n"
        "Shows `n_local(r)` per star with a shaded band of +/- 1 sigma, "
        "propagated from a 1% assumed relative uncertainty on pressure and "
        "density through the local-index fit via finite differences "
        "(`stellar_analyzer.core.uncertainty.propagate_local_n_error`).\n\n"
        "Source data: `01_part1_polytropic_indices/local_n_error_propagation.csv` "
        "(50-point radial subsample per star; full-resolution 500-point sigma is "
        "available from the same core function but not exported here for cost).\n\n"
        "Method reference: Chapter 3, Part 1, pages 22-23 (bootstrap and propagated uncertainty).\n",
        encoding="utf-8",
    )
    return out_path


def plot_driver_error_propagation(part2: Path, rows: list[dict]) -> Path:
    """02_part2_physical_deviations/plots/driver_error_propagation.png

    Per-star, per-driver base delta_n value with its propagated 1-sigma error
    bar for all five physical deviation drivers under a 1% assumed relative
    input uncertainty. The four radial drivers are the mass-weighted averages
    <delta_n_i> with sigma from independent per-zone Monte Carlo errors; the
    nuclear term is the core-luminosity ratio over all zones.
    """

    df = pd.DataFrame(rows)
    stars = _star_order(df["star_id"].tolist())
    df = df.set_index("star_id").loc[stars].reset_index()

    x = np.arange(len(stars))
    width = 0.15
    fig, ax = plt.subplots(figsize=(13, 7))
    for i, (col, sigma_col, label, color) in enumerate(zip(DRIVER_COLS, SIGMA_COLS, DRIVER_LABELS, PALETTE)):
        offset = (i - 2) * width
        ax.bar(x + offset, df[col], width=width * 0.9, yerr=df[sigma_col], capsize=3,
               color=color, edgecolor="white", linewidth=0.8, label=label.replace("\n", " "), zorder=3)
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_xticks(x)
    ax.set_xticklabels([_short_label(s) for s in stars], rotation=30, ha="right")
    ax.set_ylabel(r"mass-weighted $\langle\delta n_i\rangle$ (symlog)")
    ax.set_title("Physical Driver Values with Propagated Uncertainty")
    ax.legend(fontsize=10, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.28),
              frameon=True, facecolor="white", edgecolor="#cccccc")
    _style_axes(ax)
    fig.tight_layout()
    out_dir = part2 / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "driver_error_propagation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    (out_dir / "driver_error_propagation.md").write_text(
        "# Physical Driver Error Propagation\n\n"
        "Bar height is each driver's `delta_n` value evaluated at the profile "
        "center point (index 0); error bars are the propagated 1-sigma "
        "uncertainty under a 1% assumed relative uncertainty on that driver's "
        "physical inputs, computed by finite-difference quadrature "
        "(`stellar_analyzer.core.uncertainty.propagate_delta_n_{rad,mu,conv,deg,nuc}_error`). "
        "Y-axis is symlog because driver magnitudes span several orders (e.g. "
        "composition-gradient ~1e-9 vs convective ~1).\n\n"
        "Source data: `02_part2_physical_deviations/driver_error_propagation.csv`.\n\n"
        "Method reference: Chapter 3, Part 1, pages 22-23 (bootstrap and propagated uncertainty); "
        "Part 2, pages 24-35 (per-driver deviation definitions).\n",
        encoding="utf-8",
    )
    return out_path


def plot_contribution_percentages(part3: Path, rows: list[dict]) -> Path:
    """03_part3_global_comparison/plots/contribution_percentages.png

    100%-stacked bar of each driver's share of the total absolute deviation
    explained, per star (stellar_analyzer.core.deviation_drivers.compute_relative_contributions).
    """

    df = pd.DataFrame(rows)
    pivot = df.pivot(index="star_id", columns="driver", values="absolute_contribution_percent")
    stars = _star_order(pivot.index.tolist())
    pivot = pivot.loc[stars].reindex(columns=DRIVER_COLS).fillna(0.0)

    x = np.arange(len(stars))
    fig, ax = plt.subplots(figsize=(12, 6.5))
    bottom = np.zeros(len(stars))
    for col, label, color in zip(DRIVER_COLS, DRIVER_LABELS, PALETTE):
        ax.bar(x, pivot[col], bottom=bottom, width=0.6, color=color, edgecolor="white",
               linewidth=1, label=label.replace("\n", " "), zorder=3)
        bottom += pivot[col].to_numpy()
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of total absolute deviation (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([_short_label(s) for s in stars], rotation=30, ha="right")
    ax.set_title("Relative Contribution of Each Physical Driver")
    ax.legend(fontsize=10, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.24),
              frameon=True, facecolor="white", edgecolor="#cccccc")
    _style_axes(ax)
    fig.tight_layout()
    out_dir = part3 / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "contribution_percentages.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    (out_dir / "contribution_percentages.md").write_text(
        "# Relative Driver Contribution Percentages\n\n"
        "100%-stacked bar: each driver's share of `sum(|delta_n_i|)` per star, "
        "from `stellar_analyzer.core.deviation_drivers.compute_relative_contributions`. "
        "Read together with the global residual `delta_global` (see "
        "`global_residuals.csv`) to judge how much of the observed deviation "
        "each physical mechanism explains before anomaly screening.\n\n"
        "Source data: `03_part3_global_comparison/contribution_percentages.csv`.\n\n"
        "Method reference: Chapter 3, Part 3, pages 36-37 (global residual and relative contributions).\n",
        encoding="utf-8",
    )
    return out_path


def plot_internal_consistency(part1: Path, rows: list[dict]) -> Path:
    """01_part1_polytropic_indices/plots/internal_external_validation.png

    Global n vs radial-mean local n (internal consistency / "external-style"
    check against the ideal n=1.5 baseline standing in for the Standard Solar
    Model reference point, since no independent SSM/asteroseismology track is
    bundled yet) plus chi2 improvement of piecewise over global fit.
    """

    df = pd.DataFrame(rows)
    stars = _star_order(df["star_id"].tolist())
    df = df.set_index("star_id").loc[stars].reset_index()
    x = np.arange(len(stars))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    ax.scatter(df["n_global"], df["radial_mean_n_local"], s=90, color="#2E6F95",
               edgecolor="white", linewidth=1, zorder=3)
    lims = [min(df["n_global"].min(), df["radial_mean_n_local"].min()) - 0.05,
            max(df["n_global"].max(), df["radial_mean_n_local"].max()) + 0.05]
    ax.plot(lims, lims, linestyle="--", color="#888888", linewidth=1.4, label="1:1 agreement", zorder=1)
    ax.axvline(1.5, color="#C4453D", linestyle=":", linewidth=1.4, label="Ideal n = 1.5", zorder=1)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r"$n_{global}$")
    ax.set_ylabel(r"radial-mean $n_{local}$")
    ax.set_title("Global vs. Local Index Agreement")
    ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#cccccc")
    _style_axes(ax)

    ax = axes[1]
    ax.bar(x - 0.2, df["chi2_global"], width=0.4, color="#C4453D", label=r"$\chi^2$ global", zorder=3)
    ax.bar(x + 0.2, df["chi2_piecewise"], width=0.4, color="#4C9A5B", label=r"$\chi^2$ piecewise", zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([_short_label(s) for s in stars], rotation=30, ha="right")
    ax.set_ylabel(r"$\chi^2$ (log scale)")
    ax.set_title("Piecewise Fit Improvement over Global Fit")
    ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#cccccc")
    _style_axes(ax)

    fig.tight_layout()
    out_dir = part1 / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "internal_external_validation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    (out_dir / "internal_external_validation.md").write_text(
        "# Internal Consistency / External Validation\n\n"
        "Left: global polytropic index `n_global` vs. the radial mean of the "
        "local index `n_local(r)`, checked against the ideal n=1.5 polytrope "
        "line. Right: chi-squared goodness of fit for the single global index "
        "vs. the piecewise (equality-constrained) fit, log scale.\n\n"
        "**Honest scope note**: this validation is internal (global vs. local vs. "
        "piecewise fits on the same MESA-Web track) plus a comparison to the ideal "
        "n=1.5 polytrope baseline. No independent Standard Solar Model or "
        "asteroseismology dataset is bundled in this evidence package yet "
        "(see `stellar_analyzer/core/data_loader.py` — external reference loaders "
        "are not implemented). Treat this as proof-of-concept internal validation, "
        "not the full external cross-check described in the methodology.\n\n"
        "Source data: `01_part1_polytropic_indices/internal_consistency.csv`.\n\n"
        "Method reference: Chapter 3, Part 1, pages 20-23 (fit comparison and validation).\n",
        encoding="utf-8",
    )
    return out_path


def plot_driver_correlation(part2: Path, rows: list[dict]) -> Path:
    """02_part2_physical_deviations/plots/driver_delta_global_correlation.png

    Correlation matrix between the five deviation drivers and delta_global —
    the analysis that tests whether the five physical mechanisms actually
    explain the observed global residual (the paper's core hypothesis).
    """

    df = pd.DataFrame(rows)
    cols = DRIVER_COLS + ["delta_global"]
    labels = DRIVER_LABELS + ["delta_global"]
    corr = df[cols].corr(method="pearson").to_numpy()

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([lbl.replace("\n", " ") for lbl in labels], rotation=40, ha="right")
    ax.set_yticklabels([lbl.replace("\n", " ") for lbl in labels])
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                     color="white" if abs(corr[i, j]) > 0.6 else "black", fontsize=9)
    ax.set_title("Deviation Driver vs. Global Residual Correlation")
    fig.colorbar(im, ax=ax, shrink=0.85, label="Pearson r")
    fig.tight_layout()

    out_dir = part2 / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "driver_delta_global_correlation.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    (out_dir / "driver_delta_global_correlation.md").write_text(
        "# Driver-vs-Global-Residual Correlation\n\n"
        "Pearson correlation between each of the five `delta_n_i` drivers and "
        "`delta_global` (the anomaly score), across all evidence stars. This is "
        "the analysis that actually tests the paper's hypothesis: that the five "
        "physical mechanisms account for observed deviations from the ideal "
        "n=1.5 polytrope, rather than leaving unexplained residual.\n\n"
        "**Sample-size caveat**: computed over the current bundled evidence "
        "(1 MESA-Web track, 8 snapshots). Correlation coefficients on n=8 are "
        "noisy point estimates, not a statistically powered test — read as "
        "proof-of-concept, not the full 50,000-model-scope analysis in Chapter 1.\n\n"
        "Source data: `02_part2_physical_deviations/deviation_summary.csv` joined "
        "with `03_part3_global_comparison/global_residuals.csv` on `star_id`.\n\n"
        "Method reference: Chapter 3, Part 2, pages 24-35 (deviation drivers); "
        "Part 3, pages 36-37 (global residual).\n",
        encoding="utf-8",
    )
    return out_path


def plot_anomaly_screening(part3: Path, rows: list[dict]) -> Path:
    """03_part3_global_comparison/plots/delta_global_distribution.png

    delta_global per star against the +/-5.0 anomaly threshold, colored by
    classification, plus a note on the three interpretation cases and the
    current proof-of-concept sample size.
    """

    df = pd.DataFrame(rows)
    stars = _star_order(df["star_id"].tolist())
    df = df.set_index("star_id").loc[stars].reset_index()
    x = np.arange(len(stars))
    threshold = float(df["anomaly_threshold"].iloc[0]) if "anomaly_threshold" in df else 5.0

    colors = ["#4C9A5B" if s == "Normal" else "#C4453D" for s in df["status"]]

    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.bar(x, df["delta_global"], color=colors, edgecolor="white", linewidth=1, zorder=3)
    ax.axhline(threshold, color="#222222", linestyle="--", linewidth=1.4, label=f"Anomaly threshold (+-{threshold:g})")
    ax.axhline(-threshold, color="#222222", linestyle="--", linewidth=1.4)
    ax.axhline(0, color="#888888", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([_short_label(s) for s in stars], rotation=30, ha="right")
    ax.set_ylabel(r"$\delta_{global} = (n_{obs} - n_{base}) - \sum \langle \delta n_i \rangle$")
    ax.set_title("Global Anomaly Screening")
    ax.legend(fontsize=9, frameon=True, facecolor="white", edgecolor="#cccccc")
    _style_axes(ax)
    fig.tight_layout()

    out_dir = part3 / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "delta_global_distribution.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    n_normal = int((df["status"] == "Normal").sum())
    n_anomalous = len(df) - n_normal
    (out_dir / "delta_global_distribution.md").write_text(
        "# delta_global Distribution and Anomaly Screening\n\n"
        f"`delta_global` per star vs. the +/-{threshold:g} anomaly threshold "
        "(`stellar_analyzer/core/deviation_drivers.py::ANOMALY_THRESHOLD`). "
        f"Current evidence: {n_normal} Normal, {n_anomalous} flagged as "
        "anomalous, out of the bundled sample.\n\n"
        "**Three interpretation cases** (Chapter 3, Part 3):\n"
        "1. `|delta_global| <= threshold` and drivers explain most of the "
        "observed deviation -> Normal, structure fully accounted for by known physics.\n"
        "2. `|delta_global| <= threshold` but one driver dominates the "
        "explained deviation (e.g. convective surface layer) -> Normal, "
        "attributed to that specific mechanism (see `diagnostic_reason` in "
        "`anomaly_screening.csv`).\n"
        "3. `|delta_global| > threshold` -> Anomalous, deviation not accounted "
        "for by the five known drivers; candidate for further investigation "
        "(unresolved physics, data/reduction error, or a genuinely unusual star).\n\n"
        "**Honest scope note**: all bundled snapshots currently fall under "
        "cases 1-2 (Normal) because the evidence package covers 1 MESA-Web "
        "track / 8 snapshots, not the full 50,000-model scope described in "
        "Chapter 1. No anomalous (case 3) example is yet present in this "
        "proof-of-concept package.\n\n"
        "Source data: `03_part3_global_comparison/global_residuals.csv`, "
        "`anomaly_screening.csv`.\n\n"
        "Method reference: Chapter 3, Part 3, pages 36-38 (anomaly screening and interpretation).\n",
        encoding="utf-8",
    )
    return out_path


def generate_evidence_plots(
    part1: Path,
    part2: Path,
    part3: Path,
    local_n_rows: list[dict],
    driver_rows: list[dict],
    contribution_rows: list[dict],
    internal_consistency_rows: list[dict] | None = None,
    deviation_summary_rows: list[dict] | None = None,
    global_residual_rows: list[dict] | None = None,
) -> list[Path]:
    written = []
    if local_n_rows:
        written.append(plot_local_n_error_propagation(part1, local_n_rows))
    if driver_rows:
        written.append(plot_driver_error_propagation(part2, driver_rows))
    if contribution_rows:
        written.append(plot_contribution_percentages(part3, contribution_rows))
    if internal_consistency_rows:
        written.append(plot_internal_consistency(part1, internal_consistency_rows))
    if deviation_summary_rows and global_residual_rows:
        merged = pd.merge(
            pd.DataFrame(deviation_summary_rows),
            pd.DataFrame(global_residual_rows)[["star_id", "delta_global"]],
            on="star_id", how="inner",
        )
        written.append(plot_driver_correlation(part2, merged.to_dict("records")))
    if global_residual_rows:
        written.append(plot_anomaly_screening(part3, global_residual_rows))
    return written


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "paper_report_data"
    p1, p2, p3 = (
        root / "01_part1_polytropic_indices",
        root / "02_part2_physical_deviations",
        root / "03_part3_global_comparison",
    )
    local_n = pd.read_csv(p1 / "local_n_error_propagation.csv").to_dict("records")
    driver = pd.read_csv(p2 / "driver_error_propagation.csv").to_dict("records")
    contrib = pd.read_csv(p3 / "contribution_percentages.csv").to_dict("records")
    internal_consistency = pd.read_csv(p1 / "internal_consistency.csv").to_dict("records")
    deviation_summary = pd.read_csv(p2 / "deviation_summary.csv").to_dict("records")
    global_residuals = pd.read_csv(p3 / "global_residuals.csv").to_dict("records")
    paths = generate_evidence_plots(
        p1, p2, p3, local_n, driver, contrib,
        internal_consistency, deviation_summary, global_residuals,
    )
    print("Wrote:")
    for path in paths:
        print(f"  {path}")

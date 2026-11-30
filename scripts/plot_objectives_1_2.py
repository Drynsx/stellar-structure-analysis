"""Graphs for objective 1 (deviation quantification) and objective 2 (physical drivers).

Reads paper_report_data/01_part1_polytropic_indices and 02_part2_physical_deviations,
writes PNGs to outputs/objectives_1_2/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable

ROOT = Path(__file__).resolve().parents[1]
PART1 = ROOT / "paper_report_data" / "01_part1_polytropic_indices"
PART2 = ROOT / "paper_report_data" / "02_part2_physical_deviations"
OUT = ROOT / "outputs" / "objectives_1_2"
OUT.mkdir(parents=True, exist_ok=True)

DRIVER_COLS = ["delta_n_rad", "delta_n_mu", "delta_n_conv", "delta_n_nuc", "delta_n_deg"]
DRIVER_LABELS = ["Radiation\npressure", "Composition\ngradient", "Convection", "Nuclear\nconcentration", "Degeneracy"]

POSTER_PALETTE = ["#2E6F95", "#E68A2E", "#4C9A5B", "#C4453D", "#8460A8"]

plt.rcParams.update({
    "font.size": 14,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 19,
    "axes.titleweight": "bold",
    "axes.labelsize": 15,
    "axes.labelweight": "bold",
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "savefig.facecolor": "white",
})


def short_label(star_id: str) -> str:
    return star_id.replace("mesa_model_", "").replace("_profile", " p")


def mass_label(mass: float) -> str:
    return f"{mass:.5f}" + r" $M_\odot$"


def age_label(age_yr: float) -> str:
    if age_yr < 1:
        return f"{age_yr * 365.25:.1f} d"
    if age_yr < 1e3:
        return f"{age_yr:.0f} yr"
    if age_yr < 1e6:
        return f"{age_yr / 1e3:.1f} kyr"
    if age_yr < 1e9:
        return f"{age_yr / 1e6:.1f} Myr"
    return f"{age_yr / 1e9:.2f} Gyr"


def style_axes(ax):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)


def objective1_global_deviation():
    global_fits = pd.read_csv(PART1 / "global_fits.csv")
    global_params = pd.read_csv(PART1 / "global_parameters.csv")
    df = global_fits.merge(global_params[["star_id", "mass_msun", "age_years", "evolution_stage"]], on="star_id")
    df = df.sort_values("age_years")

    n_base = 1.5
    df["deviation_from_base"] = df["n_global"] - n_base
    labels = [age_label(a) for a in df["age_years"]]

    fig, ax = plt.subplots(figsize=(12, 6.5))
    x = np.arange(len(df))
    bars = ax.bar(x, df["deviation_from_base"], color="#2E6F95", width=0.6,
                   edgecolor="white", linewidth=1.2, zorder=3)
    for bar, val in zip(bars, df["deviation_from_base"]):
        ax.annotate(f"{val:+.2f}", (bar.get_x() + bar.get_width() / 2, val),
                    xytext=(0, 6 if val >= 0 else -14), textcoords="offset points",
                    ha="center", fontsize=11, fontweight="bold")
    ax.axhline(0, color="#222222", linewidth=1.2, zorder=2)
    ax.set_ylabel(r"$n_{observed} - n_{base}$  (base $n=1.5$)")
    ax.set_xlabel("Stellar age (evolutionary stage)")
    ax.set_title(r"Single $1\,M_\odot$ evolutionary track ($M \approx$ const.)",
                 fontsize=12, style="italic", fontweight="normal", color="#555555", pad=14)
    fig.suptitle("Global Polytropic-Index Deviation vs. Ideal Polytrope", fontsize=19, fontweight="bold", y=1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.margins(y=0.15)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "obj1_global_deviation_bar.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.scatter(df["mass_msun"], df["n_global"], c="#D9622B", s=140,
               edgecolor="white", linewidth=1.4, zorder=3)
    df_sorted = df.sort_values("n_global").reset_index(drop=True)
    for i, row in df_sorted.iterrows():
        side = 1 if i % 2 == 0 else -1
        ax.annotate(mass_label(row["mass_msun"]),
                    (row["mass_msun"], row["n_global"]), fontsize=9, fontweight="bold",
                    xytext=(55 * side, 0), textcoords="offset points",
                    ha="left" if side > 0 else "right", va="center",
                    arrowprops=dict(arrowstyle="-", color="#999999", linewidth=0.8))
    ax.axhline(n_base, color="#888888", linestyle="--", linewidth=1.5, label="Ideal polytrope n=1.5", zorder=2)
    ax.set_xlabel(r"Mass ($M_\odot$)")
    ax.set_ylabel(r"$n_{global}$ (fitted)")
    ax.set_title("Fitted Global Polytropic Index vs. Stellar Mass")
    ax.set_xlim(df["mass_msun"].min() - 0.0006, df["mass_msun"].max() + 0.0006)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="lower left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "obj1_global_n_vs_mass.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return df


def objective1_local_profiles():
    local = pd.read_csv(PART1 / "local_indices.csv")
    global_params = pd.read_csv(PART1 / "global_parameters.csv")
    age_by_star = global_params.set_index("star_id")["age_years"]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    cmap = plt.get_cmap("plasma")
    norm = LogNorm(vmin=max(age_by_star.min(), 1e-3), vmax=age_by_star.max())
    for star_id, grp in local.groupby("star_id"):
        grp = grp.sort_values("radius_fraction")
        age = max(age_by_star.loc[star_id], 1e-3)
        ax.plot(grp["radius_fraction"], grp["n_local"], linewidth=2.2,
                color=cmap(norm(age)), alpha=0.9)
    ax.axhline(1.5, color="#2E6F95", linestyle="--", linewidth=2.2, label="Ideal n = 1.5", zorder=1)
    ax.set_xlabel(r"$r / R_\ast$")
    ax.set_ylabel(r"$n_{local}(r)$")
    ax.set_title("Local Polytropic Index Profiles: Realistic vs. Ideal")
    ax.set_ylim(0, 10)
    ax.legend(fontsize=11, frameon=True, facecolor="white", edgecolor="#cccccc", loc="upper right")
    style_axes(ax)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Stellar age (yr, log scale)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "obj1_local_n_profiles.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def objective2_driver_contributions():
    summary = pd.read_csv(PART2 / "deviation_summary.csv")
    global_params = pd.read_csv(PART1 / "global_parameters.csv")
    summary = summary.merge(global_params[["star_id", "mass_msun", "age_years"]], on="star_id")
    summary = summary.sort_values("age_years")
    labels = [age_label(a) for a in summary["age_years"]]

    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(summary))
    bottom = np.zeros(len(summary))
    for col, label, color in zip(DRIVER_COLS, DRIVER_LABELS, POSTER_PALETTE):
        ax.bar(x, summary[col], bottom=bottom, label=label.replace("\n", " "), color=color,
               edgecolor="white", linewidth=1, zorder=3, width=0.6)
        bottom += summary[col].to_numpy()
    ax.set_ylabel(r"$\langle \delta n_i \rangle$ (mean over profile)")
    ax.set_xlabel("Stellar age (evolutionary stage)")
    ax.set_title(r"Single $1\,M_\odot$ evolutionary track ($M \approx$ const.)",
                 fontsize=12, style="italic", fontweight="normal", color="#555555", pad=14)
    fig.suptitle("Contribution of Five Physical Drivers per Star", fontsize=19, fontweight="bold", y=1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.legend(fontsize=11, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.24),
              frameon=True, facecolor="white", edgecolor="#cccccc")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "obj2_driver_stacked_bar.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    means = summary[DRIVER_COLS].mean().reindex(DRIVER_COLS)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    bars = ax.bar([lbl.replace("\n", " ") for lbl in DRIVER_LABELS], means.values,
                  color=POSTER_PALETTE, edgecolor="white", linewidth=1.2, zorder=3, width=0.6)
    for bar, val in zip(bars, means.values):
        ax.annotate(f"{val:.3f}", (bar.get_x() + bar.get_width() / 2, val),
                    xytext=(0, 6), textcoords="offset points", ha="center",
                    fontsize=12, fontweight="bold")
    ax.set_ylabel(r"Mean $\langle \delta n_i \rangle$ across all stars")
    ax.set_title("Average Impact of Each Physical Driver")
    ax.tick_params(axis="x", rotation=15)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "obj2_driver_average_impact.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def despike_zero_dropouts(y: np.ndarray, max_run: int = 3) -> np.ndarray:
    """Interpolate over short isolated zero-runs (grid-classification flip artifacts),
    leaving genuine extended zero regions untouched."""
    y = y.copy()
    is_zero = y == 0
    idx = 0
    n = len(y)
    while idx < n:
        if is_zero[idx]:
            start = idx
            while idx < n and is_zero[idx]:
                idx += 1
            run_len = idx - start
            if run_len <= max_run and start > 0 and idx < n:
                y[start:idx] = np.nan
        else:
            idx += 1
    finite = ~np.isnan(y)
    if finite.sum() >= 2:
        y[~finite] = np.interp(np.flatnonzero(~finite), np.flatnonzero(finite), y[finite])
    return y


def objective2_radial_driver_profiles():
    radial = pd.read_csv(PART2 / "radial_deviation_profiles.csv")
    global_params = pd.read_csv(PART1 / "global_parameters.csv")
    age_by_star = global_params.set_index("star_id")["age_years"]

    radial = radial[radial["radius_fraction"] <= 0.98]

    driver_cols = ["delta_n_rad", "delta_n_mu", "delta_n_conv", "delta_n_nuc_global", "delta_n_deg"]
    titles = [lbl.replace("\n", " ") for lbl in DRIVER_LABELS]
    driver_ylims = {
        "delta_n_rad": (0, 0.032),
        "delta_n_mu": (0, 0.13),
        "delta_n_conv": (0, 2.5),
        "delta_n_nuc_global": (0, 0.25),
        "delta_n_deg": (0, 0.14),
    }
    star_ids = sorted(radial["star_id"].unique())
    cmap = plt.get_cmap("plasma")
    norm = LogNorm(vmin=max(age_by_star.min(), 1e-3), vmax=age_by_star.max())

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    axes = axes.flatten()
    for ax, col, title in zip(axes, driver_cols, titles):
        for star_id in star_ids:
            grp = radial[radial["star_id"] == star_id].sort_values("radius_fraction")
            age = max(age_by_star.loc[star_id], 1e-3)
            r = grp["radius_fraction"].to_numpy()
            y = grp[col].to_numpy()
            if col == "delta_n_nuc_global":
                core = r <= 0.25
                r, y = r[core], y[core]
            elif col == "delta_n_conv":
                y = despike_zero_dropouts(y)
            ax.plot(r, y, linewidth=2.0, color=cmap(norm(age)))
        ax.axhline(0, color="#999999", linewidth=0.8, zorder=1)
        ax.set_title(title, fontsize=15, fontweight="bold")
        ax.set_ylim(*driver_ylims[col])
        style_axes(ax)
    for ax in axes[3:]:
        ax.set_xlabel(r"$r / R_\ast$")
    axes[-1].axis("off")

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[-1], fraction=0.9, pad=0.0, location="left")
    cbar.set_label("Stellar age (yr, log scale)", fontsize=13, fontweight="bold")

    fig.suptitle("Radial Profiles of Each Physical Deviation Driver", fontsize=21, fontweight="bold", y=0.99)
    fig.supylabel(r"$\delta n_i(r)$", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0.01, 0, 1, 0.96))
    fig.savefig(OUT / "obj2_driver_radial_profiles.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    objective1_global_deviation()
    objective1_local_profiles()
    objective2_driver_contributions()
    objective2_radial_driver_profiles()
    print(f"Graphs written to {OUT}")


if __name__ == "__main__":
    main()

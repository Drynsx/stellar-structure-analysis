"""Graphs for objective 1 (deviation quantification) and objective 2 (physical drivers).

Reads the current evidence package (paper_report_data/, every analysed snapshot of
every track) and writes PNGs to outputs/objectives_1_2/. With dozens of snapshots,
per-snapshot curves are summarised per evolutionary stage (median and 16-84%
band) instead of being drawn one by one.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PART1 = ROOT / "paper_report_data" / "01_part1_polytropic_indices"
PART2 = ROOT / "paper_report_data" / "02_part2_physical_deviations"
PART3 = ROOT / "paper_report_data" / "03_part3_global_comparison"
OUT = ROOT / "outputs" / "objectives_1_2"

DRIVERS = ["delta_n_rad", "delta_n_mu", "delta_n_conv", "delta_n_nuc", "delta_n_deg"]
DRIVER_NAMES = {"delta_n_rad": "Radiation pressure", "delta_n_mu": "Composition gradient",
                "delta_n_conv": "Convection", "delta_n_nuc": "Nuclear concentration",
                "delta_n_deg": "Degeneracy"}
DRIVER_COLORS = {"delta_n_rad": "#2E6F95", "delta_n_mu": "#E68A2E", "delta_n_conv": "#4C9A5B",
                 "delta_n_nuc": "#C4453D", "delta_n_deg": "#8460A8"}

STAGES = ["pre-main-sequence", "main-sequence", "post-main-sequence", "core-helium-burning",
          "post-core-helium-burning"]
STAGE_SHORT = {"pre-main-sequence": "Pre-MS", "main-sequence": "Main sequence",
               "post-main-sequence": "Post-MS", "core-helium-burning": "Core He burning",
               "post-core-helium-burning": "Post-core He"}
STAGE_COLORS = {"pre-main-sequence": "#4C78A8", "main-sequence": "#59A14F", "post-main-sequence": "#EDC948",
                "core-helium-burning": "#F28E2B", "post-core-helium-burning": "#B6403A"}
N_BOUND = 8.0

plt.rcParams.update({
    "font.size": 12,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 12.5,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10.5,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#555555",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "savefig.facecolor": "white",
})


def load_snapshots() -> pd.DataFrame:
    """One row per analysed snapshot with stage, mass, fit and driver values."""

    frame = (
        pd.read_csv(PART1 / "global_fits.csv")[["star_id", "n_global", "at_bound"]]
        .merge(pd.read_csv(PART1 / "global_parameters.csv")[["star_id", "age_years", "evolution_stage"]], on="star_id")
        .merge(pd.read_csv(PART1 / "source_manifest.csv")[["star_id", "track_id", "initial_mass_msun"]], on="star_id")
        .merge(pd.read_csv(PART3 / "global_residuals.csv")[["star_id", "n_base", "delta_n_observed"]], on="star_id")
        .merge(pd.read_csv(PART2 / "deviation_summary.csv"), on="star_id")
    )
    frame["at_bound"] = frame["at_bound"].astype(bool)
    return frame


def present_stages(frame: pd.DataFrame) -> list[str]:
    return [s for s in STAGES if s in set(frame["evolution_stage"])]


def title_single(ax, title: str, note: str) -> None:
    """Bold title and grey note above a single-axes figure."""

    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=26)
    ax.text(0, 1.015, note, transform=ax.transAxes, fontsize=10.5, color="#666666", ha="left", va="bottom")


def title_multi(fig, title: str, note: str) -> None:
    """Bold title on top, note as a caption under a multi-panel figure."""

    fig.suptitle(title, x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.01, -0.01, note, fontsize=10.5, color="#666666", ha="left", va="top")


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def objective1_deviation_by_stage(frame: pd.DataFrame) -> None:
    """n_observed - n_base per snapshot, grouped by stage (strip plot + median)."""

    stages = present_stages(frame)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for i, stage in enumerate(stages):
        group = frame[frame["evolution_stage"] == stage]
        x = i + rng.uniform(-0.18, 0.18, len(group))
        free = ~group["at_bound"].to_numpy()
        ax.scatter(x[free], group["delta_n_observed"][free], s=34, color=STAGE_COLORS[stage],
                   edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter(x[~free], group["delta_n_observed"][~free], s=40, facecolor="white",
                   edgecolor=STAGE_COLORS[stage], linewidth=1.4, marker="^", zorder=3)
        median = group["delta_n_observed"].median()
        ax.plot([i - 0.3, i + 0.3], [median, median], color="#222222", linewidth=2.2, zorder=4)
        ax.text(i + 0.33, median, f"{median:+.2f}", va="center", fontsize=10, color="#222222")
    ax.axhline(0, color="#888888", linewidth=1)
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels([f"{STAGE_SHORT[s]}\n(n={int((frame['evolution_stage'] == s).sum())})" for s in stages])
    ax.set_xlim(-0.5, len(stages) - 0.4)
    ax.set_ylabel(r"$n_{global} - n_{base}$")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[
        Line2D([], [], color="#222222", linewidth=2.2, label="Stage median"),
        Line2D([], [], marker="^", linestyle="", markerfacecolor="white", markeredgecolor="#555555",
               label=r"$n_{global}$ at the $n=8$ bound (lower limit)"),
    ], loc="upper left")
    title_single(ax, "Objective 1 - Deviation of the global polytropic index from the ideal polytrope",
                 f"{len(frame)} snapshots, {frame['track_id'].nunique()} MESA tracks; "
                 r"$n_{base}$ = 1.5 ($T_{eff}\leq$ 10$^4$ K) or 3")
    fig.tight_layout()
    save(fig, "obj1_global_deviation_bar.png")


def objective1_n_vs_mass(frame: pd.DataFrame) -> None:
    """n_global against initial mass, coloured by stage."""

    stages = present_stages(frame)
    masses = sorted(frame["initial_mass_msun"].unique())
    offsets = np.linspace(-0.016, 0.016, len(stages))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for offset, stage in zip(offsets, stages):
        group = frame[frame["evolution_stage"] == stage]
        x = group["initial_mass_msun"] * 10 ** offset
        free = ~group["at_bound"].to_numpy()
        ax.scatter(x[free], group["n_global"][free], s=38, color=STAGE_COLORS[stage],
                   edgecolor="white", linewidth=0.6, label=STAGE_SHORT[stage], zorder=3)
        ax.scatter(x[~free], group["n_global"][~free], s=44, facecolor="white", edgecolor=STAGE_COLORS[stage],
                   linewidth=1.4, marker="^", zorder=3)
    for reference, label in ((1.5, "n = 1.5"), (3.0, "n = 3")):
        ax.axhline(reference, color="#999999", linestyle="--", linewidth=1)
        ax.text(1.005, reference, label, transform=ax.get_yaxis_transform(), va="center", fontsize=9.5,
                color="#777777", clip_on=False)
    ax.axhline(N_BOUND, color="#B6403A", linestyle=":", linewidth=1)
    ax.text(1.005, N_BOUND, "fit bound", transform=ax.get_yaxis_transform(), va="center", fontsize=9.5,
            color="#B6403A", clip_on=False)
    ax.set_xscale("log")
    ax.set_xticks(masses)
    ax.set_xticklabels([f"{m:g}" for m in masses])
    ax.minorticks_off()
    ax.set_xlabel(r"Initial mass ($M_\odot$)")
    ax.set_ylabel(r"$n_{global}$")
    ax.set_ylim(0, N_BOUND + 0.6)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="^", linestyle="", markerfacecolor="white", markeredgecolor="#555555"))
    labels.append("at bound (lower limit)")
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=6, fontsize=10)
    title_single(ax, "Objective 1 - Fitted global polytropic index against stellar mass",
                 "Points at one mass are offset slightly by stage so they do not overlap; "
                 "500-point grid uniform in r")
    fig.tight_layout()
    save(fig, "obj1_global_n_vs_mass.png")


def _stage_band(table: pd.DataFrame, column: str, grid: np.ndarray,
                x: str = "radius_fraction", centre: str = "median") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    curves = []
    for _, group in table.groupby("star_id"):
        group = group.sort_values(x)
        curves.append(np.interp(grid, group[x], group[column]))
    curves = np.vstack(curves)
    middle = np.mean(curves, axis=0) if centre == "mean" else np.median(curves, axis=0)
    return middle, np.percentile(curves, 16, axis=0), np.percentile(curves, 84, axis=0)


def objective1_local_profiles(frame: pd.DataFrame) -> None:
    """n_local(r): median and 16-84% band per stage, one panel per stage."""

    local = pd.read_csv(PART1 / "local_indices.csv").merge(frame[["star_id", "evolution_stage"]], on="star_id")
    stages = present_stages(frame)
    grid = np.linspace(0.0, 1.0, 400)
    fig, axes = plt.subplots(1, len(stages), figsize=(16, 4.6), sharey=True)
    for ax, stage in zip(axes, stages):
        table = local[local["evolution_stage"] == stage]
        median, low, high = _stage_band(table, "n_local", grid)
        color = STAGE_COLORS[stage]
        ax.fill_between(grid, low, high, color=color, alpha=0.22, linewidth=0)
        ax.plot(grid, median, color=color, linewidth=2.2)
        for reference in (1.5, 3.0):
            ax.axhline(reference, color="#999999", linestyle="--", linewidth=0.9)
        ax.set_title(f"{STAGE_SHORT[stage]} ({table['star_id'].nunique()})", fontsize=12.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(-1, 8)
        ax.set_xlabel(r"$r/R$")
    axes[0].set_ylabel(r"$n_{local}(r)$")
    axes[0].text(0.98, 1.5, "1.5", ha="right", va="bottom", fontsize=9, color="#777777",
                 transform=axes[0].get_yaxis_transform())
    axes[0].text(0.98, 3.0, "3", ha="right", va="bottom", fontsize=9, color="#777777",
                 transform=axes[0].get_yaxis_transform())
    title_multi(fig, "Objective 1 - Local polytropic index profiles by evolutionary stage",
                "Line: median over the stage's snapshots (count in brackets); band: 16-84% range. View limited to "
                r"$-1<n<8$: $n_{local}=1/(\Gamma-1)$ diverges where $\Gamma=d\ln P/d\ln\rho\to1$, "
                "near the centre and the surface.")
    fig.tight_layout()
    save(fig, "obj1_local_n_profiles.png")


def objective2_stacked_by_stage(frame: pd.DataFrame) -> None:
    """Mean <delta n_i> per stage, stacked by driver."""

    stages = present_stages(frame)
    means = frame.groupby("evolution_stage")[DRIVERS].mean().reindex(stages)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    x = np.arange(len(stages))
    bottom = np.zeros(len(stages))
    for driver in DRIVERS:
        ax.bar(x, means[driver], bottom=bottom, width=0.62, color=DRIVER_COLORS[driver],
               edgecolor="white", linewidth=0.8, label=DRIVER_NAMES[driver], zorder=3)
        bottom += means[driver].to_numpy()
    for xi, total in zip(x, bottom):
        ax.text(xi, total, f"{total:.2f}", ha="center", va="bottom", fontsize=10, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{STAGE_SHORT[s]}\n(n={int((frame['evolution_stage'] == s).sum())})" for s in stages])
    ax.set_ylabel(r"Mean $\langle\delta n_i\rangle$ (stacked)")
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.08)
    ax.legend(loc="upper left", ncol=2)
    title_single(ax, "Objective 2 - Contribution of the five physical drivers by evolutionary stage",
                 r"Mass-weighted $\langle\delta n_i\rangle$ averaged over each stage's snapshots")
    fig.tight_layout()
    save(fig, "obj2_driver_stacked_bar.png")


def objective2_average_impact(frame: pd.DataFrame) -> None:
    """Mean <delta n_i> over all snapshots, sorted horizontal bars."""

    means = frame[DRIVERS].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(means))
    ax.barh(y, means.values, color=[DRIVER_COLORS[d] for d in means.index], height=0.6, zorder=3)
    for yi, value in zip(y, means.values):
        ax.text(value, yi, f"  {value:.3f}", va="center", fontsize=10.5, color="#333333")
    ax.set_yticks(y)
    ax.set_yticklabels([DRIVER_NAMES[d] for d in means.index])
    ax.set_xlabel(r"Mean $\langle\delta n_i\rangle$ over all snapshots")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)
    title_single(ax, "Objective 2 - Average size of each physical driver",
                 f"{len(frame)} snapshots, {frame['track_id'].nunique()} MESA tracks")
    fig.tight_layout()
    save(fig, "obj2_driver_average_impact.png")


def _mass_fraction(group: pd.DataFrame) -> pd.Series:
    """m(r)/M from the density profile: cumulative integral of rho r^2 dr."""

    r = group["radius_fraction"].to_numpy()
    integrand = group["density_g_cm3"].to_numpy() * r**2
    mass = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(r))])
    return pd.Series(mass / mass[-1], index=group.index)


def objective2_radial_driver_profiles(frame: pd.DataFrame) -> None:
    """delta_n_i(r) per radial driver: median per stage; nuclear term as a per-stage strip."""

    radial = pd.read_csv(PART2 / "radial_deviation_profiles.csv").merge(
        frame[["star_id", "evolution_stage"]], on="star_id")
    radial = radial.sort_values(["star_id", "radius_fraction"])
    radial["mass_fraction"] = radial.groupby("star_id", group_keys=False).apply(_mass_fraction)
    radial = radial[radial["radius_fraction"] <= 0.98]
    stages = present_stages(frame)
    grid = np.linspace(0.0, 1.0, 400)
    radial_drivers = ["delta_n_rad", "delta_n_conv", "delta_n_deg", "delta_n_mu"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.6))
    axes = axes.flatten()
    for ax, driver in zip(axes, radial_drivers):
        top = 0.0
        for stage in stages:
            median, low, high = _stage_band(radial[radial["evolution_stage"] == stage], driver, grid,
                                            x="mass_fraction", centre="mean")
            ax.fill_between(grid, low, high, color=STAGE_COLORS[stage], alpha=0.10, linewidth=0)
            ax.plot(grid, median, color=STAGE_COLORS[stage], linewidth=2)
            top = max(top, float(np.nanmax(high)), float(np.nanmax(median)))
        ax.set_title(DRIVER_NAMES[driver], fontsize=13)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, top * 1.08 if top > 0 else 1)
        ax.set_xlabel(r"Enclosed mass fraction $m/M$")
        ax.set_ylabel(r"$\delta n_i$")

    ax = axes[4]
    rng = np.random.default_rng(1)
    for i, stage in enumerate(stages):
        values = frame.loc[frame["evolution_stage"] == stage, "delta_n_nuc"]
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(values)), values, s=26, color=STAGE_COLORS[stage],
                   edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels([STAGE_SHORT[s].replace(" ", "\n", 1) for s in stages], fontsize=9.5)
    ax.set_title("Nuclear concentration (one value per snapshot)", fontsize=13)
    ax.set_ylabel(r"$\delta n_{nuc}$")
    ax.set_ylim(-0.02, 0.55)
    ax.grid(axis="x", visible=False)

    axes[5].axis("off")
    axes[5].legend(handles=[Line2D([], [], color=STAGE_COLORS[s], linewidth=3, label=STAGE_SHORT[s])
                            for s in stages], loc="center", title="Evolutionary stage", fontsize=11.5,
                   title_fontsize=12)
    title_multi(fig, "Objective 2 - Radial profiles of the physical deviation drivers",
                "Plotted against enclosed mass, the coordinate the mass-weighted averages use (in evolved stars most of "
                "the mass sits in a core a few % of R wide). Line: mean over the stage's snapshots, as in the bar charts; band: 16-84% range;\n"
                "each panel has its own y-scale. The nuclear term is one number per snapshot (core share of nuclear "
                "luminosity), so it is shown as points.")
    fig.tight_layout()
    save(fig, "obj2_driver_radial_profiles.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = load_snapshots()
    objective1_deviation_by_stage(frame)
    objective1_n_vs_mass(frame)
    objective1_local_profiles(frame)
    objective2_stacked_by_stage(frame)
    objective2_average_impact(frame)
    objective2_radial_driver_profiles(frame)
    print(f"Graphs written to {OUT} ({len(frame)} snapshots)")


if __name__ == "__main__":
    main()

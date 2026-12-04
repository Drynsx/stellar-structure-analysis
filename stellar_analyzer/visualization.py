"""Desktop, terminal, and exported plots for analyzed stellar profiles."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json

import numpy as np

from stellar_analyzer.ui import success

PLOT_FIELDS = {
    "density": ("rho", "Density", "g cm^-3", True),
    "pressure": ("pressure", "Pressure", "dyn cm^-2", True),
    "temperature": ("temperature", "Temperature", "K", True),
    "local-n": ("n_local", "Local polytropic index", "n", False),
}


def _series(result: dict[str, Any], field: str) -> tuple[np.ndarray, np.ndarray, str, str, bool]:
    key, title, unit, log_scale = PLOT_FIELDS[field]
    profile = result["profile"]
    radius = np.asarray(profile["radius_fraction"], dtype=float)
    values = np.asarray(result["n_local"] if key == "n_local" else profile[key], dtype=float)
    mask = np.isfinite(radius) & np.isfinite(values)
    if log_scale:
        mask &= values > 0
        values = np.log10(np.clip(values, 1e-300, None))
        unit = f"log10({unit})"
    return radius[mask], values[mask], title, unit, log_scale


# The terminal plot fits in 72 x 20 characters: 11 columns of y labels + the grid,
# and 5 lines (title, caption, y label, x axis, x label) + a legend line for local-n.
PLOT_TOTAL_WIDTH, PLOT_TOTAL_HEIGHT = 72, 20
_Y_LABEL_WIDTH = 9
PLOT_MAX_WIDTH = PLOT_TOTAL_WIDTH - _Y_LABEL_WIDTH - 2
PLOT_MAX_HEIGHT = PLOT_TOTAL_HEIGHT - 6

PLOT_CAPTIONS = {
    "density": "Density falls fast from the core to the surface.",
    "pressure": "Pressure is highest in the core and drops toward the surface.",
    "temperature": "The core is hottest; the temperature falls toward the surface.",
    "local-n": "How squeezable the gas is, layer by layer (higher n = softer).",
}


def _caption(field: str, title: str, x: np.ndarray, y: np.ndarray) -> str:
    """The plain-English caption, unless this star breaks the usual centre-to-surface fall."""

    if field != "local-n" and float(x[int(np.argmax(y))]) > float(x.min()) + 0.1 * float(np.ptp(x)):
        return f"How {title.lower()} changes from the core (left) to the surface (right)."
    return PLOT_CAPTIONS[field]


def terminal_plot_text(result: dict[str, Any], field: str, width: int = PLOT_MAX_WIDTH,
                       height: int = PLOT_MAX_HEIGHT) -> str:
    """ASCII plot of one radial profile, at most 72 columns x 20 lines."""

    x, y, title, unit, log_scale = _series(result, field)
    if len(x) < 2:
        raise ValueError(f"Not enough valid values to plot {field}")
    width = max(30, min(width, PLOT_MAX_WIDTH))
    height = max(8, min(height, PLOT_MAX_HEIGHT))
    caption = _caption(field, title, x, y)
    reference = None
    legend = None
    if field == "local-n":
        reference = float(result.get("global_fit", {}).get("n_global", float("nan")))
        low, high = LOCAL_N_VIEW
        clipped = bool(np.any((y < low) | (y > high)))
        y = np.clip(y, low, high)
        if np.isfinite(reference):
            reference = float(np.clip(reference, low, high))
            legend = f"* local n    - - - global n = {result['global_fit']['n_global']:.4g}"
        else:
            reference = None
            legend = "* local n"
        if clipped:
            legend += f"   (outside {low:g}..{high:g}: drawn at edge)"
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    if reference is not None:
        ymin, ymax = min(ymin, reference), max(ymax, reference)
    xr, yr = max(xmax - xmin, 1e-12), max(ymax - ymin, 1e-12)

    grid = [[" " for _ in range(width)] for _ in range(height)]
    if reference is not None:
        ref_row = int(np.clip(round((ymax - reference) / yr * (height - 1)), 0, height - 1))
        for column in range(0, width, 2):
            grid[ref_row][column] = "-"
    columns = np.clip(((x - xmin) / xr * (width - 1)).astype(int), 0, width - 1)
    rows = np.clip(((ymax - y) / yr * (height - 1)).astype(int), 0, height - 1)
    for row, column in zip(rows, columns):
        grid[row][column] = "*"

    y_label = "local polytropic index n (no units)" if field == "local-n" else f"{title.lower()}, {unit}"
    name = str(result.get("input", {}).get("name", "")).encode("ascii", "replace").decode("ascii")
    pad = " " * _Y_LABEL_WIDTH
    lines = [f"{title} vs radius" + (f" - {name}" if name else ""), caption, f"y: {y_label}"]
    for index, row in enumerate(grid):
        label = f"{ymax:>{_Y_LABEL_WIDTH}.3g}" if index == 0 else f"{ymin:>{_Y_LABEL_WIDTH}.3g}" if index == height - 1 else pad
        lines.append(f"{label} {'+' if index in (0, height - 1) else '|'}" + "".join(row).rstrip())
    lines.append(f"{pad} +" + "-" * width)
    left, right, middle = f"{xmin:.2g}", f"{xmax:.2g}", "x: radius (r/R)"
    gap = width - len(left) - len(right)
    lines.append(f"{pad}  {left}{middle.center(gap)}{right}".rstrip())
    if legend:
        lines.append(legend)
    return "\n".join(line[:PLOT_TOTAL_WIDTH] for line in lines)


def terminal_plot(result: dict[str, Any], field: str, width: int = PLOT_MAX_WIDTH, height: int = PLOT_MAX_HEIGHT) -> None:
    print()
    print(terminal_plot_text(result, field, width, height))


def save_plot(result: dict[str, Any], field: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure = create_figure(result, field)
    figure.savefig(destination, dpi=180)
    import matplotlib.pyplot as plt
    plt.close(figure)
    success(f"Graph saved to {Path(destination).resolve()}")


LOCAL_N_VIEW = (-1.0, 8.0)


def _frame_local_n(axis, x: np.ndarray, y: np.ndarray) -> None:
    """Keep the local-n view on the physical range.

    n_local = 1 / (Gamma - 1) with Gamma = d ln P / d ln rho diverges where
    Gamma passes through 1 (near the centre, at composition jumps). Plotting the
    full range lets a few such points squash the rest of the profile, so the
    view is fixed to LOCAL_N_VIEW (widened if the bulk of the data needs it),
    off-scale points are marked at the edge, and their count is stated.
    """

    low, high = LOCAL_N_VIEW
    bulk_low, bulk_high = np.nanpercentile(y, [25, 75])
    low, high = min(low, float(bulk_low) - 1.0), max(high, float(bulk_high) + 1.0)
    outside = (y < low) | (y > high)
    axis.set_ylim(low, high)
    for reference, label in ((1.5, "n = 1.5 (convective)"), (3.0, "n = 3 (radiative)")):
        axis.axhline(reference, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=1)
        axis.text(1.008, reference, label, transform=axis.get_yaxis_transform(), ha="left", va="center",
                  fontsize=8.5, color="#64748B", clip_on=False)
    if outside.any():
        edge = np.where(y[outside] > high, high, low)
        axis.scatter(x[outside], edge, marker="|", s=22, linewidths=0.9, color="#DC2626", clip_on=False, zorder=4)
        axis.text(0.0, -0.16, f"{int(outside.sum())} off-scale points (red ticks): "
                  r"$n_{local}=1/(\Gamma-1)$ diverges as $\Gamma\to1$", transform=axis.transAxes, ha="left", va="top",
                  fontsize=8.5, color="#B91C1C")


def create_figure(result: dict[str, Any], field: str):
    """Create the publication-style figure shared by the GUI and PNG export."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import AutoMinorLocator

    x, y, title, unit, _ = _series(result, field)
    if len(x) < 2:
        raise ValueError(f"Not enough valid values to plot {field}")

    figure = Figure(figsize=(9.6, 5.8), dpi=100, facecolor="#F8FAFC", constrained_layout=True)
    axis = figure.add_subplot(111)
    axis.set_facecolor("#FFFFFF")
    axis.plot(x, y, color="#2563EB", linewidth=2.0, solid_capstyle="round", label=title)
    if field == "local-n":
        _frame_local_n(axis, x, y)
    else:
        axis.fill_between(x, y, float(np.nanmin(y)), color="#2563EB", alpha=0.065)
    axis.set_title(title, loc="left", fontsize=17, fontweight="semibold", color="#0F172A", pad=18)
    axis.text(0, 1.015, "Radial stellar structure profile", transform=axis.transAxes,
              fontsize=9.5, color="#64748B", va="bottom")
    axis.set_xlabel("Normalized radius  r / R", color="#334155", labelpad=10)
    axis.set_ylabel("$n_{local}$" if field == "local-n" else unit, color="#334155", labelpad=10)
    axis.set_xlim(0, 1)
    axis.grid(True, which="major", color="#CBD5E1", linewidth=0.8, alpha=0.65)
    axis.grid(True, which="minor", color="#E2E8F0", linewidth=0.5, alpha=0.45)
    axis.xaxis.set_minor_locator(AutoMinorLocator(2))
    axis.yaxis.set_minor_locator(AutoMinorLocator(2))
    axis.tick_params(colors="#475569", labelsize=9)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#94A3B8")
    axis.text(1, -0.16, f"{len(x):,} valid radial samples", transform=axis.transAxes,
              ha="right", va="top", fontsize=8.5, color="#64748B")
    if field == "local-n":
        diagnostics = result.get("local_n_diagnostics", {})
        if diagnostics.get("warning"):
            axis.text(
                0.012,
                0.965,
                f"Local n quality: {diagnostics.get('status', 'warning')}",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=8.7,
                color="#92400E",
                bbox={
                    "boxstyle": "round,pad=0.38",
                    "facecolor": "#FEF3C7",
                    "edgecolor": "#F59E0B",
                    "linewidth": 0.8,
                },
            )
    return figure


def _metric(parent, label: str, value: str) -> None:
    """Render a compact, readable stellar metadata card."""
    import tkinter as tk

    card = tk.Frame(parent, bg="#FFFFFF", padx=14, pady=8, highlightbackground="#E2E8F0",
                    highlightthickness=1)
    card.pack(side="left", padx=(0, 8))
    tk.Label(card, text=label.upper(), bg="#FFFFFF", fg="#64748B",
             font=("Segoe UI Semibold", 7)).pack(anchor="w")
    tk.Label(card, text=value, bg="#FFFFFF", fg="#0F172A",
             font=("Segoe UI Semibold", 10)).pack(anchor="w")


def _graph_toolbar(parent, canvas, navigation_toolbar) -> None:
    """Render an explicit graph control bar that remains visible at all sizes."""
    import tkinter as tk
    from tkinter import ttk

    bar = tk.Frame(parent, bg="#FFFFFF", padx=12, pady=8,
                   highlightbackground="#E2E8F0", highlightthickness=1)
    bar.pack(fill="x", padx=8, pady=(8, 0))
    tk.Label(bar, text="GRAPH CONTROLS", bg="#FFFFFF", fg="#64748B",
             font=("Segoe UI Semibold", 7)).pack(side="left", padx=(0, 12))
    actions = (
        ("Reset", navigation_toolbar.home),
        ("← Back", navigation_toolbar.back),
        ("Forward →", navigation_toolbar.forward),
        ("Pan", navigation_toolbar.pan),
        ("Zoom", navigation_toolbar.zoom),
        ("Save image…", navigation_toolbar.save_figure),
    )
    for text, command in actions:
        ttk.Button(bar, text=text, command=command, takefocus=True).pack(side="left", padx=(0, 6))
    tk.Label(bar, text="Ctrl+S: save  •  Ctrl+R: reset  •  Esc: close", bg="#FFFFFF", fg="#94A3B8",
             font=("Segoe UI", 8)).pack(side="right")
    canvas.get_tk_widget().bind("<Control-s>", lambda _event: navigation_toolbar.save_figure())
    canvas.get_tk_widget().bind("<Control-r>", lambda _event: navigation_toolbar.home())


def show_plot_window(result: dict[str, Any], initial_field: str = "density") -> None:
    """Open a native desktop window with one professional tab per graph."""
    try:
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    except ImportError as exc:
        raise RuntimeError("The desktop graph window requires Tkinter and Matplotlib.") from exc

    root = tk.Tk()
    root.title("Stellar Analyzer — Radial Profiles")
    root.geometry("1120x760")
    root.minsize(820, 560)
    root.configure(bg="#F1F5F9")

    style = ttk.Style(root)
    if "vista" in style.theme_names():
        style.theme_use("vista")
    style.configure("Graph.TNotebook", background="#F1F5F9", borderwidth=0)
    style.configure("Graph.TNotebook.Tab", padding=(18, 9), font=("Segoe UI", 10))
    style.configure("TButton", padding=(10, 5), font=("Segoe UI", 9))
    style.map("Graph.TNotebook.Tab", foreground=[("selected", "#1D4ED8")],
              background=[("selected", "#FFFFFF")])

    header = tk.Frame(root, bg="#0F172A", padx=24, pady=16)
    header.pack(fill="x")
    title_group = tk.Frame(header, bg="#0F172A")
    title_group.pack(side="left")
    tk.Label(title_group, text="Stellar structure", bg="#0F172A", fg="#F8FAFC",
             font=("Segoe UI Semibold", 18)).pack(anchor="w")
    tk.Label(title_group, text="Interactive radial profile explorer", bg="#0F172A", fg="#94A3B8",
             font=("Segoe UI", 9)).pack(anchor="w")
    source = result.get("input", {}).get("name", "MESA profile")
    profile_number = result.get("source", {}).get("profile_number")
    detail = source + (f"  •  Profile {profile_number}" if profile_number is not None else "")
    tk.Label(header, text=detail, bg="#1E293B", fg="#CBD5E1", padx=12, pady=6,
             font=("Segoe UI Semibold", 9)).pack(side="right", pady=(5, 0))

    metadata = tk.Frame(root, bg="#F1F5F9", padx=22, pady=12)
    metadata.pack(fill="x")
    stellar = result.get("input", {})
    fit = result.get("global_fit", {})
    _metric(metadata, "Mass", f"{stellar.get('mass', '—'):.4g} M☉" if isinstance(stellar.get("mass"), (int, float)) else "—")
    _metric(metadata, "Temperature", f"{stellar.get('teff', '—'):.0f} K" if isinstance(stellar.get("teff"), (int, float)) else "—")
    _metric(metadata, "Age", f"{stellar.get('age', '—'):.4g} Gyr" if isinstance(stellar.get("age"), (int, float)) else "—")
    _metric(metadata, "Global n", f"{fit.get('n_global', '—'):.3f}" if isinstance(fit.get("n_global"), (int, float)) else "—")
    tk.Label(metadata, text="Use the toolbar to zoom, pan, reset, or export",
             bg="#F1F5F9", fg="#64748B", font=("Segoe UI", 9)).pack(side="right", pady=12)

    notebook = ttk.Notebook(root, style="Graph.TNotebook")
    notebook.pack(fill="both", expand=True, padx=14, pady=(0, 14))
    tabs: dict[str, tk.Frame] = {}
    for field, (_, title, _, _) in PLOT_FIELDS.items():
        tab = tk.Frame(notebook, bg="#F8FAFC")
        notebook.add(tab, text=title)
        figure = create_figure(result, field)
        canvas = FigureCanvasTkAgg(figure, master=tab)
        navigation_toolbar = NavigationToolbar2Tk(canvas, tab, pack_toolbar=False)
        _graph_toolbar(tab, canvas, navigation_toolbar)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=(8, 0))
        tabs[field] = tab
    notebook.select(tabs[initial_field])
    root.bind("<Escape>", lambda _event: root.destroy())
    root.mainloop()


def show_screen_window(records: list[dict[str, Any]]) -> None:
    """Open a native desktop window for anomaly-screening arrays."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError as exc:
        raise RuntimeError("The desktop anomaly window requires Tkinter.") from exc

    if not records:
        raise ValueError("No anomaly-screening records to display")

    columns = (
        "star_profile_id",
        "mass",
        "age_gyr",
        "teff_k",
        "n_global",
        "delta_global",
        "classification",
        "diagnostic_reason",
    )
    headings = {
        "star_profile_id": "Star/Profile",
        "mass": "Mass",
        "age_gyr": "Age (Gyr)",
        "teff_k": "Teff (K)",
        "n_global": "Global n",
        "delta_global": "δ global",
        "classification": "Class",
        "diagnostic_reason": "Diagnostic reason",
    }

    def fmt(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.4g}"
        if value is None:
            return "-"
        return str(value)

    root = tk.Tk()
    root.title("Stellar Analyzer — Anomaly Screening")
    root.geometry("1180x720")
    root.minsize(900, 540)
    root.configure(bg="#F1F5F9")

    style = ttk.Style(root)
    if "vista" in style.theme_names():
        style.theme_use("vista")
    style.configure("Screen.Treeview", rowheight=30, font=("Segoe UI", 9), borderwidth=0)
    style.configure("Screen.Treeview.Heading", font=("Segoe UI Semibold", 9), padding=(8, 8))
    style.configure("TButton", padding=(10, 5), font=("Segoe UI", 9))

    header = tk.Frame(root, bg="#0F172A", padx=24, pady=16)
    header.pack(fill="x")
    title_group = tk.Frame(header, bg="#0F172A")
    title_group.pack(side="left")
    tk.Label(title_group, text="Anomaly screening", bg="#0F172A", fg="#F8FAFC",
             font=("Segoe UI Semibold", 18)).pack(anchor="w")
    tk.Label(title_group, text="Global residual array and candidate identification", bg="#0F172A", fg="#94A3B8",
             font=("Segoe UI", 9)).pack(anchor="w")
    anomaly_count = sum(1 for row in records if row.get("classification") == "Anomaly")
    badge = f"{len(records):,} stars  •  {anomaly_count:,} anomalies"
    tk.Label(header, text=badge, bg="#1E293B", fg="#CBD5E1", padx=12, pady=6,
             font=("Segoe UI Semibold", 9)).pack(side="right", pady=(5, 0))

    metadata = tk.Frame(root, bg="#F1F5F9", padx=22, pady=12)
    metadata.pack(fill="x")
    _metric(metadata, "Rows", f"{len(records):,}")
    _metric(metadata, "Anomalies", f"{anomaly_count:,}")
    _metric(metadata, "Threshold", f"|δ| > {fmt(records[0].get('threshold', 5.0))}")

    table_frame = tk.Frame(root, bg="#F8FAFC", padx=14, pady=14)
    table_frame.pack(fill="both", expand=True)
    tree = ttk.Treeview(table_frame, columns=columns, show="headings", style="Screen.Treeview")
    widths = {
        "star_profile_id": 170,
        "mass": 80,
        "age_gyr": 95,
        "teff_k": 90,
        "n_global": 90,
        "delta_global": 95,
        "classification": 95,
        "diagnostic_reason": 430,
    }
    for column in columns:
        tree.heading(column, text=headings[column])
        tree.column(column, width=widths[column], anchor="w", stretch=column == "diagnostic_reason")
    tree.tag_configure("normal", background="#FFFFFF", foreground="#0F172A")
    tree.tag_configure("anomaly", background="#FEF3C7", foreground="#92400E")
    for row in records:
        tag = "anomaly" if row.get("classification") == "Anomaly" else "normal"
        tree.insert("", "end", values=[fmt(row.get(column)) for column in columns], tags=(tag,))

    y_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=tree.yview)
    x_scroll = ttk.Scrollbar(table_frame, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
    tree.grid(row=0, column=0, sticky="nsew")
    y_scroll.grid(row=0, column=1, sticky="ns")
    x_scroll.grid(row=1, column=0, sticky="ew")
    table_frame.grid_rowconfigure(0, weight=1)
    table_frame.grid_columnconfigure(0, weight=1)

    controls = tk.Frame(root, bg="#FFFFFF", padx=12, pady=8,
                        highlightbackground="#E2E8F0", highlightthickness=1)
    controls.pack(fill="x", padx=14, pady=(0, 14))
    tk.Label(controls, text="ARRAY CONTROLS", bg="#FFFFFF", fg="#64748B",
             font=("Segoe UI Semibold", 7)).pack(side="left", padx=(0, 12))

    def save_json() -> None:
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path:
            Path(path).write_text(json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
            messagebox.showinfo("Saved", f"Saved anomaly array to {path}")

    def save_csv() -> None:
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            import pandas as pd
            pd.DataFrame(records).to_csv(path, index=False)
            messagebox.showinfo("Saved", f"Saved anomaly array to {path}")

    ttk.Button(controls, text="Save JSON", command=save_json).pack(side="left", padx=(0, 6))
    ttk.Button(controls, text="Save CSV", command=save_csv).pack(side="left", padx=(0, 6))
    ttk.Button(controls, text="Close", command=root.destroy).pack(side="left", padx=(0, 6))
    tk.Label(controls, text="Double-click a row to inspect the diagnostic reason  •  Esc: close",
             bg="#FFFFFF", fg="#94A3B8", font=("Segoe UI", 8)).pack(side="right")

    def inspect_row(_event=None) -> None:
        selected = tree.selection()
        if not selected:
            return
        values = tree.item(selected[0], "values")
        messagebox.showinfo(str(values[0]), str(values[-1]))

    tree.bind("<Double-1>", inspect_row)
    root.bind("<Escape>", lambda _event: root.destroy())
    root.mainloop()

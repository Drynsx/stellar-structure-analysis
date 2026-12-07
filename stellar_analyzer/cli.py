"""Command-line interface for analysis and PINN lifecycle operations."""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
import re
import sys
import traceback

import numpy as np
import pandas as pd
from rich.panel import Panel

from stellar_analyzer import __version__
from stellar_analyzer import cli_art
from stellar_analyzer.cli_art import Progress, add_global_flags, art_enabled, show
from stellar_analyzer.core.deviation_drivers import ANOMALY_THRESHOLD
from stellar_analyzer.core.data_loader import list_mesa_profiles
from stellar_analyzer.core.errors import MissingColumnsError, MissingProfileColumnsError
from stellar_analyzer.core.pipeline import analyze_mesa_job, analyze_profile, analyze_star, batch_analyze
from stellar_analyzer.ui import (
    command_header, console, show_analysis, show_command_guide, show_error, show_profiles, show_workflow, success,
)
from stellar_analyzer.visualization import PLOT_FIELDS, PLOT_MAX_HEIGHT, PLOT_MAX_WIDTH
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOB = ROOT / "data" / "raw" / "MESA-Web_Job_03242664908"
DEFAULT_DATASET = ROOT / "data" / "processed" / "pinn_dataset.npz"
# The bundled job's Sun-like snapshot at 4.6 Gyr: what `analyze` and `plot FIELD` use when given no input.
DEFAULT_PROFILE = 8
PROFILE_EXTENSIONS = {".data", ".profile", ".txt", ".csv"}


COMMAND_GUIDES = {
    "demo": {
        "rows": [("(nothing)", "no options: it runs profiles, analyze and screen on the bundled star")],
        "examples": [".\\stellar demo"],
    },
    "profiles": {
        "rows": [("--job", "MESA-Web job folder; leave blank for bundled example data"), ("--json", "print the snapshot list as JSON")],
        "examples": [".\\stellar profiles", ".\\stellar profiles --job data\\raw\\MESA-Web_1.0M"],
    },
    "analyze": {
        "rows": [("star", "type mass, effective temperature, metallicity, and age"), ("mesa", "choose a MESA-Web job and profile number"), ("profile", "give one uploaded MESA/MIST/BaSTI radial-profile file")],
        "examples": [".\\stellar analyze", ".\\stellar analyze mesa --profile 8",
                     ".\\stellar analyze star --mass 1 --teff 5778 --age 4.6", ".\\stellar analyze profile data\\uploads\\mist\\profile1.data"],
    },
    "screen": {
        "rows": [("catalog", "CSV upload with name,mass,teff,metallicity,age columns"), ("mesa", "screen all or selected snapshots in a MESA-Web job"), ("profile", "screen one or more uploaded profile files"), ("folder", "screen every supported profile file inside a folder")],
        "examples": [".\\stellar screen", ".\\stellar screen catalog stars.csv --output outputs\\anomaly_array.json",".\\stellar screen folder data\\uploads\\mist --format csv --output outputs\\mist_anomalies.csv"],
    },
    "plot": {
        "rows": [("field", "density, pressure, temperature, or local-n"), ("--profile", "MESA profile number to plot"), ("--save", "optional PNG export path")],
        "examples": [".\\stellar plot density --profile 8", ".\\stellar plot local-n --profile 8 --save outputs\\local_n.png"],
    },
    "batch": {
        "rows": [("input", "CSV catalog with mass,teff,metallicity,age"), ("--output", "CSV file for full batch analysis results")],
        "examples": [".\\stellar batch stars.csv --output outputs\\catalog_results.csv"],
    },
    "uncertainty": {
        "rows": [("--profile", "MESA profile number"), ("--bootstrap", "number of resamples, usually 1000"), ("--seed", "integer seed for reproducible output")],
        "examples": [".\\stellar uncertainty --profile 8 --bootstrap 1000 --seed 42 --output outputs\\uncertainty.json"],
    },
    "prepare-pinn": {
        "rows": [("--job", "repeat once per MESA-Web star/track"), ("--min-samples", "fail unless enough profiles are found"), ("--grid", "optional HDF5 radial-profile grid")],
        "examples": [".\\stellar prepare-pinn --job data\\raw\\MESA-Web_0.8M --job data\\raw\\MESA-Web_1.0M --min-samples 150"],
    },
    "dataset-info": {
        "rows": [("data", "prepared .npz or .h5 dataset path; defaults to bundled PINN dataset")],
        "examples": [".\\stellar dataset-info", ".\\stellar dataset-info data\\processed\\pinn_grid.h5"],
    },
    "train-pinn": {
        "rows": [("--data", "prepared PINN dataset"), ("--config", "training JSON config"), ("--epochs", "optional override for quick smoke tests")],
        "examples": [".\\stellar train-pinn --config configs\\pinn_training.json", ".\\stellar train-pinn --epochs 2 --device cpu"],
    },
    "predict": {
        "rows": [("--checkpoint", "trained PINN weights"), ("--mass/--teff/--age", "stellar attributes to predict")],
        "examples": [".\\stellar predict --mass 1 --teff 5778 --age 4.6 --output outputs\\sun_pinn.json"],
    },
    "validate-pinn": {
        "rows": [("--checkpoint", "trained PINN weights"), ("--profile", "MESA profile to compare against")],
        "examples": [".\\stellar validate-pinn --profile 8"],
    },
    "validate-external": {
        "rows": [
            ("--job/path", "MESA-Web job or profile file to validate"),
            ("--kic", "match a specific Kepler LEGACY star by KIC (default: nearest Teff)"),
            ("--threshold", "fractional consistency threshold (default: 0.25)"),
        ],
        "examples": [".\\stellar validate-external mesa --profile 8", ".\\stellar validate-external profile data\\uploads\\mist\\profile1.data"],
    },
}


def _ask(prompt: str, *, default: str | None = None, choices: tuple[str, ...] = ()) -> str:
    """Prompt until the user supplies a usable value."""
    suffix = f" [{default}]" if default is not None else ""
    if choices:
        suffix += f" ({'/'.join(choices)})"
    while True:
        console.print(f"[muted]{prompt}{suffix}[/muted]")
        value = input("> ").strip()
        value = value or default or ""
        if value and (not choices or value in choices):
            return value
        console.print(f"[warning]Enter {'one of ' + ', '.join(choices) if choices else 'a value'}.[/warning]")


def _show_welcome(args, *, more_help: bool) -> None:
    """Welcome banner + first steps. Only `stellar` (no arguments) and `stellar guide` call this,
    once each, so the banner never appears inside another command."""

    if show(args, cli_art.welcome_banner(__version__), cli_art.welcome_plain(__version__)):
        print()
    print(cli_art.first_steps(more_help=more_help))
    print()


def _run_guide(args) -> None:
    """Build and run a common command through a step-by-step prompt."""
    _show_welcome(args, more_help=False)
    command_header("guide", "Guided command builder")
    console.print(Panel("Answer each field, or press Enter to accept the suggested value.",
                        title="[label] Guided setup [/label]", title_align="left", border_style="grey35"))
    task = _ask("What would you like to do", default="analyze", choices=("analyze", "plot", "profiles"))
    if task == "profiles":
        argv = ["profiles"]
    elif task == "plot":
        field = _ask("Which quantity", default="density", choices=tuple(PLOT_FIELDS))
        profile = _ask("MESA profile number", default="8")
        argv = ["plot", field, "--profile", profile]
    else:
        source = _ask("What kind of input", default="mesa", choices=("mesa", "star", "profile"))
        argv = ["analyze", source]
        if source == "mesa":
            argv += ["--profile", _ask("MESA profile number", default="8")]
        elif source == "profile":
            argv += [_ask("Path to the profile file")]
        else:
            argv += [
                "--name", _ask("Star name", default="Custom Star"),
                "--mass", _ask("Mass in solar masses", default="1"),
                "--teff", _ask("Effective temperature in kelvin", default="5778"),
                "--metallicity", _ask("Metallicity [Fe/H]", default="0"),
                "--age", _ask("Age in billions of years", default="4.6"),
            ]
    console.print(f"\n[muted]Running:[/muted] [accent].\\stellar {' '.join(argv)}[/accent]\n")
    if main(argv) != 0:
        raise RuntimeError("The guided command did not complete successfully.")


def _run_command_guide(command: str) -> None:
    """Run a command-specific question guide and execute the built command."""

    command_header(command, "Guided command builder")
    console.print(Panel("Answer each field, or press Enter to accept the suggested value.",
                        title="[label] Guided setup [/label]", title_align="left", border_style="grey35"))
    if command == "demo":
        argv = ["demo"]
    elif command == "profiles":
        argv = ["profiles", "--job", _ask("MESA-Web job folder", default=str(DEFAULT_JOB))]
    elif command == "analyze":
        source = _ask("What kind of input", default="mesa", choices=("mesa", "star", "profile"))
        argv = ["analyze", source]
        if source == "mesa":
            argv += ["--job", _ask("MESA-Web job folder", default=str(DEFAULT_JOB))]
            argv += ["--profile", _ask("Profile number", default="8")]
        elif source == "star":
            argv += [
                "--name", _ask("Star name", default="Custom Star"),
                "--mass", _ask("Mass in solar masses", default="1"),
                "--teff", _ask("Effective temperature in kelvin", default="5778"),
                "--metallicity", _ask("Metallicity [Fe/H]", default="0"),
                "--age", _ask("Age in billions of years", default="4.6"),
            ]
        else:
            argv += [_ask("Path to uploaded profile file")]
        output = _ask("Output JSON path; type skip to print normally", default="skip")
        if output.lower() != "skip":
            argv += ["--output", output]
    elif command == "screen":
        source = _ask("What are users uploading", default="folder", choices=("folder", "catalog", "mesa", "profile"))
        argv = ["screen", source]
        if source == "folder":
            argv += [_ask("Folder containing MIST/profile files", default="data\\uploads\\mist")]
        elif source == "catalog":
            argv += [_ask("CSV catalog path", default="stars.csv")]
        elif source == "mesa":
            argv += ["--job", _ask("MESA-Web job folder", default=str(DEFAULT_JOB))]
            profiles = _ask("Profile numbers, comma-separated; type all for every profile", default="all")
            if profiles.lower() != "all":
                for profile in [item.strip() for item in profiles.split(",") if item.strip()]:
                    argv += ["--profile", profile]
        else:
            files = _ask("Profile file paths, comma-separated")
            argv += [item.strip() for item in files.split(",") if item.strip()]
        destination = _ask("Where should the anomaly array go", default="window", choices=("window", "json", "csv", "terminal"))
        if destination == "terminal":
            fmt = _ask("Terminal format", default="json", choices=("json", "csv"))
            argv += ["--terminal", "--format", fmt]
        elif destination in {"json", "csv"}:
            output = _ask("Output path", default=f"outputs\\{source}_anomaly_array.{destination}")
            argv += ["--format", destination, "--output", output]
    elif command == "plot":
        field = _ask("Which graph", default="density", choices=tuple(PLOT_FIELDS))
        argv = ["plot", field, "--profile", _ask("MESA profile number", default="8")]
        save = _ask("PNG save path; type skip to only open the graph", default="skip")
        if save.lower() != "skip":
            argv += ["--save", save]
    elif command == "batch":
        argv = ["batch", _ask("CSV catalog path", default="stars.csv"), "--output", _ask("Output CSV path", default="outputs\\catalog_results.csv")]
    elif command == "uncertainty":
        argv = [
            "uncertainty",
            "--profile", _ask("MESA profile number", default="8"),
            "--bootstrap", _ask("Bootstrap resamples", default="1000"),
            "--seed", _ask("Random seed", default="42"),
            "--output", _ask("Output JSON path", default="outputs\\uncertainty.json"),
        ]
    elif command == "prepare-pinn":
        jobs = _ask("MESA-Web job folders, comma-separated", default=str(DEFAULT_JOB))
        argv = ["prepare-pinn"]
        for job in [item.strip() for item in jobs.split(",") if item.strip()]:
            argv += ["--job", job]
        argv += ["--min-samples", _ask("Minimum profiles required", default="3")]
    elif command == "dataset-info":
        argv = ["dataset-info", _ask("Dataset path", default=str(DEFAULT_DATASET))]
    elif command == "train-pinn":
        argv = ["train-pinn", "--config", _ask("Training config path", default="configs\\pinn_training.json")]
        epochs = _ask("Epoch override; type skip to use config", default="skip")
        if epochs.lower() != "skip":
            argv += ["--epochs", epochs]
    elif command == "predict":
        argv = [
            "predict",
            "--mass", _ask("Mass in solar masses", default="1"),
            "--teff", _ask("Effective temperature in kelvin", default="5778"),
            "--metallicity", _ask("Metallicity [Fe/H]", default="0"),
            "--age", _ask("Age in billions of years", default="4.6"),
            "--output", _ask("Output JSON path", default="outputs\\prediction.json"),
        ]
    elif command == "validate-pinn":
        argv = ["validate-pinn", "--profile", _ask("MESA profile number", default="8")]
    elif command == "validate-external":
        argv = ["validate-external", "mesa", "--profile", _ask("MESA profile number", default="8")]
    else:
        raise ValueError(f"No interactive guide is defined for {command}")

    console.print(f"\n[muted]Running:[/muted] [accent].\\stellar {' '.join(argv)}[/accent]\n")
    if main(argv) != 0:
        raise RuntimeError("The guided command did not complete successfully.")


HELP_TOPICS = {"star": "what the program measures: a star's layers and the polytropic index n"}


def _show_star_topic(args) -> None:
    """`stellar help star`: labelled star cross-section, then what n and the five drivers mean."""

    command_header("help", "star")
    if show(args, cli_art.STAR_DIAGRAM, cli_art.STAR_DIAGRAM_PLAIN):
        print()
    print(cli_art.STAR_EXPLANATION)
    print()


def _run_help(args) -> None:
    command = args.topic
    if command is None:
        rows = [(name, description) for name, description in HELP_TOPICS.items()]
        rows += [
            (name, "interactive: " + guide["examples"][0].replace(".\\stellar ", ".\\stellar ") + "  |  use --guide to answer questions")
            for name, guide in COMMAND_GUIDES.items()
        ]
        show_command_guide(
            "help",
            rows,
            [
                ".\\stellar help star",
                ".\\stellar help screen",
                ".\\stellar screen --guide",
                ".\\stellar analyze --guide",
                ".\\stellar help all",
            ],
        )
        return
    if command == "star":
        _show_star_topic(args)
        return
    if command == "all":
        _show_star_topic(args)
        for name in COMMAND_GUIDES:
            guide = COMMAND_GUIDES[name]
            show_command_guide(name, guide["rows"], guide["examples"])
        return
    if command not in COMMAND_GUIDES:
        raise ValueError(f"Unknown guide topic: {command}. Use one of: {', '.join(COMMAND_GUIDES)}")
    guide = COMMAND_GUIDES[command]
    show_command_guide(command, guide["rows"], guide["examples"])


def _maybe_show_guide(args, command: str) -> bool:
    if getattr(args, "guide", False):
        _run_command_guide(command)
        return True
    return False


def _full_path(path: str | Path) -> str:
    """The absolute path of a file a command wrote, so the user can find it from anywhere."""

    return str(Path(path).resolve())


def _note(message: str) -> None:
    """A one-line muted note, e.g. that a default input was used. Never used in JSON/CSV output."""

    console.print(f"Note: {message}", style="muted", markup=False, highlight=False, soft_wrap=True)


def _write_json(value: object, output: str | None = None) -> None:
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {_full_path(path)}")
    else:
        print(text)


def _summary(result: dict) -> dict:
    return {
        "input": result["input"],
        "source": result["source"],
        "preprocessing": result["preprocessing"],
        "global_fit": result["global_fit"],
        "piecewise_fit": result["piecewise_fit"],
        "deviation_factors": result["deviation_factors"],
        "anomaly_score": result["anomaly_score"],
        "status": result["status"],
    }


def _screening_reason(status: str, anomaly_score: float, convective_delta: float | None = None) -> str:
    if status == "Anomaly":
        return (
            f"|delta_global| = {abs(anomaly_score):.3f} exceeds the {ANOMALY_THRESHOLD:.1f} "
            "threshold, suggesting unresolved physics beyond the five drivers."
        )
    if convective_delta is not None and abs(convective_delta) > 0.25:
        return (
            f"Deviation is explained by convection (delta_n_conv = {convective_delta:.3f}); "
            "surface/convection structure is not an unresolved anomaly."
        )
    return (
        f"|delta_global| = {abs(anomaly_score):.3f} remains below the {ANOMALY_THRESHOLD:.1f} "
        "threshold after subtracting the five physical drivers."
    )


def _screening_record(star_id: str, result: dict) -> dict:
    factors = result.get("deviation_factors", {})
    return {
        "star_profile_id": star_id,
        "mass": result.get("input", {}).get("mass"),
        "age_gyr": result.get("input", {}).get("age"),
        "teff_k": result.get("input", {}).get("teff"),
        "n_global": result.get("global_fit", {}).get("n_global"),
        "delta_n_rad": factors.get("delta_n_rad"),
        "delta_n_mu": factors.get("delta_n_mu"),
        "delta_n_conv": factors.get("delta_n_conv"),
        "delta_n_nuc": factors.get("delta_n_nuc"),
        "delta_n_deg": factors.get("delta_n_deg"),
        "delta_global": result.get("anomaly_score"),
        "threshold": ANOMALY_THRESHOLD,
        "classification": result.get("status"),
        "diagnostic_reason": _screening_reason(
            result.get("status", "Normal"),
            float(result.get("anomaly_score", 0.0)),
            factors.get("delta_n_conv"),
        ),
    }


def _write_records(records: list[dict], output: Path | None, output_format: str) -> None:
    if output_format == "csv":
        frame = pd.DataFrame(records)
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(output, index=False)
            success(f"Wrote {len(records)} anomaly-screening rows -> {_full_path(output)}")
        else:
            print(frame.to_csv(index=False))
        return
    _write_json(records, str(output) if output else None)


def _run_profiles(args) -> None:
    if _maybe_show_guide(args, "profiles"):
        return
    snapshots = list_mesa_profiles(args.job)
    if args.json:
        _write_json(snapshots)
        return
    command_header("profiles", "MESA-Web snapshots")
    show_profiles(snapshots)


def _use_bundled_star(args, **values) -> None:
    """Fill in what `stellar analyze` / `stellar screen` typed with no input leave unset (mesa source,
    bundled job, human output). Only called when no source was given, so explicit input never changes."""

    defaults = {"source": "mesa", "job": DEFAULT_JOB, "profile": None, "output": None, "json": False,
                "full": False, "format": None, "terminal": False}
    for name, value in {**defaults, **values}.items():
        setattr(args, name, value)


def _show_meaning(args, text: str) -> None:
    """The "What does this mean?" lines after a human-readable analyze/screen result, unless --quiet."""

    if not getattr(args, "quiet", False):
        print()
        print(text)


def _run_analyze(args) -> None:
    if _maybe_show_guide(args, "analyze"):
        return
    if args.source is None:
        _use_bundled_star(args, profile=DEFAULT_PROFILE)
        _note(f"no input given, so this measures the bundled example star: MESA profile {DEFAULT_PROFILE}, "
              f"a Sun-like star at 4.6 billion years. Same as:  .\\stellar analyze mesa --profile {DEFAULT_PROFILE}")
    if args.source == "star":
        result = analyze_star({"name": args.name, "mass": args.mass, "teff": args.teff,
                               "metallicity": args.metallicity, "age": args.age})
    elif args.source == "mesa":
        result = analyze_mesa_job(args.job, args.profile)
    else:
        result = analyze_profile(args.path, n_points=args.points)
    selected = result if args.full else _summary(result)
    if args.output or args.json:
        _write_json(selected, args.output)
    else:
        command_header("analyze", result["source"].get("type", args.source))
        show_workflow(["Loaded stellar profile", "Validated and normalized 500 radial samples",
                       "Fitted global and piecewise polytropes", "Calculated physical deviations"])
        show_analysis(result)
        if art_enabled(args):
            print(cli_art.analysis_card(result))
        _show_meaning(args, cli_art.analysis_meaning(result))
        if art_enabled(args):
            print(cli_art.next_step(*_analyze_next_step(args, result)))


def _quote(value: object) -> str:
    text = str(value)
    return f'"{text}"' if " " in text else text


def _analyze_next_step(args, result: dict) -> tuple[str, str]:
    """The exact follow-up command for an analysis, and why to run it."""

    if args.source == "mesa":
        command = f".\\stellar plot local-n --profile {result['source']['profile_number']}"
        if Path(args.job).resolve() != DEFAULT_JOB.resolve():
            command += f" --job {_quote(args.job)}"
        return command, "see where n changes inside the star"
    if args.source == "profile":
        return f".\\stellar validate-external profile {_quote(args.path)}", "compare with the Sun's model"
    return ".\\stellar help star", "what these numbers mean"


def _run_plot(args) -> None:
    if _maybe_show_guide(args, "plot"):
        return
    from stellar_analyzer.visualization import save_plot, show_plot_window, terminal_plot

    if args.save_only and not args.save:
        raise ValueError("--save-only requires --save PATH")
    if args.profile is None and Path(args.job).resolve() == DEFAULT_JOB.resolve():
        # Only for the bundled job: with --job, no --profile still means that job's last snapshot.
        args.profile = DEFAULT_PROFILE
        _note(f"no --profile given, so this plots profile {DEFAULT_PROFILE} (the Sun today).")
    result = analyze_mesa_job(args.job, args.profile)
    if args.terminal and not args.save_only:
        terminal_plot(result, args.field, args.width, args.height)
    elif not args.save_only:
        show_plot_window(result, args.field)
    if args.save:
        save_plot(result, args.field, args.save)


def _run_batch(args) -> None:
    if _maybe_show_guide(args, "batch"):
        return
    command_header("batch", Path(args.input).name)
    frame = pd.read_csv(args.input)
    with Progress("Analyzing catalog", len(frame), args=args) as progress:
        result = batch_analyze(frame, progress=progress.callback)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    success(f"Analyzed {len(result)} stars -> {_full_path(output)}")


def _run_screen(args) -> None:
    if _maybe_show_guide(args, "screen"):
        return
    if args.source is None:
        _use_bundled_star(args)
        _note("no input given, so this checks every snapshot of the bundled example star. "
              "Same as:  .\\stellar screen mesa")
    records: list[dict] = []
    if args.source == "catalog":
        frame = pd.read_csv(args.input)
        required = {"mass", "teff", "age"}
        missing = required.difference(frame.columns)
        if missing:
            raise MissingColumnsError(f"Catalog is missing columns: {', '.join(sorted(missing))}", missing,
                                      args.input, required=["mass", "teff", "age"])
        with Progress("Screening stars", len(frame), args=args) as progress:
            for index, row in frame.iterrows():
                name = str(row.get("name", f"star_{index + 1}"))
                result = analyze_star({
                    "name": name,
                    "mass": float(row["mass"]),
                    "teff": float(row["teff"]),
                    "metallicity": float(row.get("metallicity", 0.0)),
                    "age": float(row["age"]),
                })
                records.append(_screening_record(name, result))
                progress.update(len(records), f"star: {name}")
    elif args.source == "mesa":
        records = _screen_mesa_records(args.job, args.profile, args)
    else:
        paths = getattr(args, "path", [])
        if args.source == "folder":
            if not args.folder.is_dir():
                raise FileNotFoundError(f"Profile folder not found: {args.folder}")
            paths = sorted(
                item for item in args.folder.rglob("*")
                if item.is_file() and item.suffix.lower() in PROFILE_EXTENSIONS
            )
            if not paths:
                raise ValueError(f"No supported profile files found in {args.folder}")
        with Progress("Screening stars", len(paths), args=args) as progress:
            for path in paths:
                result = analyze_profile(path, n_points=args.points)
                records.append(_screening_record(path.stem, result))
                progress.update(len(records), f"star: {path.name}")

    if not records:
        raise ValueError("No stars/profiles were available for anomaly screening")
    if args.output or args.terminal:
        _write_records(records, args.output, args.format or "json")
        return
    _print_screen_summary(args, records)
    _show_meaning(args, cli_art.screen_meaning(records))
    from stellar_analyzer.visualization import show_screen_window
    try:
        show_screen_window(records)
    except Exception as exc:  # no Tkinter, no display, or the window failed to open
        if getattr(args, "debug", False):
            traceback.print_exc()
        print(f"\nThe desktop table could not open ({type(exc).__name__}); the results are above.")
        print(f"To save them:  .\\stellar screen {args.source} ... --format csv --output results.csv")


def _screen_mesa_records(job: Path, profiles: list[int] | None, args) -> list[dict]:
    """Screening records for the snapshots of one MESA-Web job (all of them when profiles is None)."""

    snapshots = list_mesa_profiles(job)
    selected = [item for item in snapshots if profiles is None or int(item["profile_number"]) in profiles]
    records: list[dict] = []
    with Progress("Screening stars", len(selected), args=args) as progress:
        for item in selected:
            profile_number = int(item["profile_number"])
            result = analyze_mesa_job(job, profile_number)
            records.append(_screening_record(f"profile_{profile_number}", result))
            progress.update(len(records), f"star: profile{profile_number}.data")
    return records


DEMO_STEPS = (
    ("profiles", "A computer simulation (MESA) followed a Sun-like star through its life and saved "
                 "snapshots of its insides, called profiles."),
    ("analyze", f"We measure today's Sun (profile {DEFAULT_PROFILE}): its polytropic index n says how "
                "squeezable its gas is, and the verdict says whether known physics explains it."),
    ("screen", "We repeat that check for every snapshot and flag any whose delta_global, the part "
               f"known physics can't explain, is above {ANOMALY_THRESHOLD:g} or below -{ANOMALY_THRESHOLD:g}."),
)


def _demo_step(number: int, command: str, sentence: str) -> None:
    console.print()
    console.print(f"Step {number} of {len(DEMO_STEPS)}: {command}", style="accent_bold", markup=False)
    console.print(sentence, markup=False, highlight=False)
    console.print()


def _run_demo(args) -> None:
    """profiles -> analyze -> screen on the bundled job, one plain sentence per step."""

    console.print("Stellar Structure Analyzer demo: three steps on the bundled example star.",
                  style="bold", markup=False)
    _demo_step(1, *DEMO_STEPS[0])
    show_profiles(list_mesa_profiles(DEFAULT_JOB))
    _note("try it yourself:  .\\stellar profiles")

    _demo_step(2, *DEMO_STEPS[1])
    result = analyze_mesa_job(DEFAULT_JOB, DEFAULT_PROFILE)
    show_analysis(result)
    if art_enabled(args):
        print(cli_art.analysis_card(result))
    _show_meaning(args, cli_art.analysis_meaning(result))
    _note("try it yourself:  .\\stellar analyze")

    _demo_step(3, *DEMO_STEPS[2])
    records = _screen_mesa_records(DEFAULT_JOB, None, args)
    _print_screen_summary(args, records)
    _show_meaning(args, cli_art.screen_meaning(records))
    _note("try it yourself:  .\\stellar screen")

    console.print()
    console.print("Demo done. Next, see the star's insides as a graph:  .\\stellar plot density",
                  markup=False, highlight=False)


def _print_screen_summary(args, records: list[dict]) -> None:
    """Terminal table + tally for screening in window mode (never in --terminal/--output mode)."""

    print(cli_art.screen_table(records))
    print()
    print(cli_art.screen_tally(records))
    if len(records) == 1 and art_enabled(args):
        record = records[0]
        print()
        print(cli_art.anomaly_gauge(float(record["delta_global"]), anomalous=record["classification"] == "Anomaly"))


def _run_uncertainty(args) -> None:
    if _maybe_show_guide(args, "uncertainty"):
        return
    from stellar_analyzer.core.uncertainty import bootstrap_global_n

    result = analyze_mesa_job(args.job, args.profile)
    profile = result["profile"]
    with Progress("Bootstrap resamples", args.bootstrap, args=args) as progress:
        bootstrap = bootstrap_global_n(
            np.asarray(profile["radius"]), np.asarray(profile["rho"]),
            float(result["input"]["teff"]), args.bootstrap, args.seed, progress=progress.callback,
        )
    samples = bootstrap.pop("samples")
    if args.include_samples:
        bootstrap["samples"] = samples.tolist()
    bootstrap["profile"] = args.profile
    bootstrap["job"] = str(args.job)
    if args.output:
        command_header("uncertainty", f"profile {args.profile}")
        show_workflow([f"Completed {bootstrap['n_success']} / {bootstrap['requested_resamples']} resampled fits",
                       "Calculated the 95% confidence interval"])
    _write_json(bootstrap, str(args.output) if args.output else None)


def _run_prepare(args) -> None:
    if _maybe_show_guide(args, "prepare-pinn"):
        return
    from stellar_analyzer.ml.training_data import prepare_hdf5_grid_dataset, prepare_mesa_datasets

    if args.grid:
        output = args.output or ROOT / "data" / "processed" / "pinn_grid.h5"
        with Progress("Preparing PINN data", args.limit, args=args) as progress:
            summary = prepare_hdf5_grid_dataset(args.grid, output, args.points, args.limit, progress=progress.callback)
    else:
        jobs = args.job or [DEFAULT_JOB]
        with Progress("Preparing PINN data", args=args) as progress:
            summary = prepare_mesa_datasets(jobs, args.output or DEFAULT_DATASET, args.points, args.min_samples,
                                            progress=progress.callback)
    _write_json(summary)
    print(f"Wrote {_full_path(summary['output'])}", file=sys.stderr)  # stderr: stdout stays pure JSON


def _training_config(args):
    from dataclasses import fields
    from stellar_analyzer.ml.pinn_model import TrainingConfig

    values = {}
    if args.config:
        values.update(json.loads(Path(args.config).read_text(encoding="utf-8")))
    valid = {field.name for field in fields(TrainingConfig)}
    unknown = set(values).difference(valid)
    if unknown:
        raise ValueError(f"Unknown training configuration: {', '.join(sorted(unknown))}")
    for name in valid:
        value = getattr(args, name, None)
        if value is not None:
            values[name] = value
    return TrainingConfig(**values)


def _run_train(args) -> None:
    if _maybe_show_guide(args, "train-pinn"):
        return
    from stellar_analyzer.ml.pinn_model import load_training_dataset, train_pinn

    config = _training_config(args)
    summary = train_pinn(load_training_dataset(args.data), config=config)
    _write_json(summary)
    print(f"Wrote {_full_path(summary['weights'])}", file=sys.stderr)  # stderr: stdout stays pure JSON


def _run_dataset_info(args) -> None:
    if _maybe_show_guide(args, "dataset-info"):
        return
    from stellar_analyzer.ml.training_data import inspect_dataset

    _write_json(inspect_dataset(args.data))


def _run_predict(args) -> None:
    if _maybe_show_guide(args, "predict"):
        return
    import torch
    from stellar_analyzer.ml.pinn_model import (
        DELTA_NAMES,
        build_input_features,
        inverse_transform_delta_n,
        load_pinn_weights,
    )

    radius = np.linspace(0.0, 1.0, args.points, dtype=np.float32)
    shape = np.ones_like(radius)
    features = build_input_features(args.mass * shape, args.teff * shape, args.metallicity * shape,
                                    args.age * shape, radius).astype(np.float32)
    model = load_pinn_weights(args.checkpoint)
    with torch.no_grad():
        prediction = model(torch.from_numpy(features).unsqueeze(0))
    value = {
        "input": {"mass": args.mass, "teff": args.teff, "metallicity": args.metallicity, "age": args.age},
        "delta_n": dict(zip(DELTA_NAMES, inverse_transform_delta_n(prediction["delta_n"][0]).tolist())),
        "profile_schema": ["theta", "scaled_log_rho", "scaled_log_pressure"],
        "profiles": prediction["profiles"][0].tolist(),
    }
    _write_json(value, args.output)


def _sanitize_for_json(value):
    """Replace NaN with None recursively so json.dumps(allow_nan=False) succeeds."""

    if isinstance(value, dict):
        return {key: _sanitize_for_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_for_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _run_validate_external(args) -> None:
    if _maybe_show_guide(args, "validate-external"):
        return
    from stellar_analyzer.core.external_validation import validate_pipeline_result
    from stellar_analyzer.core.pipeline import analyze_mesa_job, analyze_profile

    if args.source == "mesa":
        result = analyze_mesa_job(str(args.job), args.profile)
    else:
        result = analyze_profile(str(args.path), n_points=args.points)

    report = validate_pipeline_result(result, kic=args.kic, consistency_threshold=args.threshold)
    _write_json(_sanitize_for_json(report), args.output)


def _run_validate(args) -> None:
    if _maybe_show_guide(args, "validate-pinn"):
        return
    import torch
    from stellar_analyzer.core.data_loader import load_mesa_web_job
    from stellar_analyzer.ml.pinn_model import DELTA_NAMES, inverse_transform_delta_n, load_pinn_weights
    from stellar_analyzer.ml.training_data import build_model_tensors

    model_data = load_mesa_web_job(args.job, args.profile)
    features, expected_profiles, _, expected_delta, _ = build_model_tensors(model_data, args.points)
    model = load_pinn_weights(args.checkpoint)
    with torch.no_grad():
        prediction = model(torch.from_numpy(features).unsqueeze(0))
    predicted_delta = inverse_transform_delta_n(prediction["delta_n"][0]).numpy()
    predicted_profiles = prediction["profiles"][0].numpy()
    value = {
        "checkpoint": str(args.checkpoint),
        "profile": args.profile,
        "delta_mae": float(np.mean(np.abs(predicted_delta - expected_delta))),
        "profile_rmse": {
            name: float(np.sqrt(np.mean((predicted_profiles[:, index] - expected_profiles[:, index]) ** 2)))
            for index, name in enumerate(("theta", "scaled_log_rho", "scaled_log_pressure"))
        },
        "deviations": {
            name: {"analytical": float(expected_delta[index]), "pinn": float(predicted_delta[index]),
                   "absolute_error": float(abs(predicted_delta[index] - expected_delta[index]))}
            for index, name in enumerate(DELTA_NAMES)
        },
    }
    _write_json(value, args.output)


GLOBAL_FLAG_NAMES = frozenset(flag for flag, _, _ in cli_art.GLOBAL_FLAGS)
_INVALID_CHOICE = re.compile(
    r"argument (?P<arg>[^:]+): invalid choice: (?P<value>'[^']*'|\S+) \(choose from (?P<choices>.*)\)$"
)
# argv of the running command, so parser errors (raised before args exist) can honour --no-art/--debug.
_active_argv: list[str] = []


def _plain_notices(argv: list[str]) -> bool:
    return "--no-art" in argv or cli_art.art_disabled_by_user(None)


class StellarArgumentParser(argparse.ArgumentParser):
    """ArgumentParser whose "invalid choice" errors suggest the closest valid word."""

    def error(self, message: str):
        match = _INVALID_CHOICE.search(message)
        if match is None:
            super().error(message)
        value = match["value"].strip("'")
        choices = [item.strip().strip("'") for item in match["choices"].split(",")]
        close = difflib.get_close_matches(value, choices, n=1, cutoff=0.5)
        noun = "command" if match["arg"] in {"command", "<command>", "source"} else f"value for {match['arg']}"
        hint = f"Did you mean:  .\\{self.prog} {close[0]}" if close else f"Choices: {', '.join(choices)}"
        notice = cli_art.error_notice(f"Unknown {noun}: {value}", hint, f"See every option:  .\\{self.prog} --help",
                                      plain=_plain_notices(_active_argv))
        print(notice, file=sys.stderr)
        if "--debug" in _active_argv:
            print(f"{self.prog}: error: {message}", file=sys.stderr)
        self.exit(2)


def _friendly_notice(exc: BaseException, plain: bool) -> str | None:
    """A beginner-friendly 3-line notice for the common input mistakes, or None."""

    if isinstance(exc, MissingProfileColumnsError):
        return cli_art.error_notice(
            f"No radius, density or pressure columns in {Path(exc.path).name}",
            "MIST track tables are not radial profiles (no layer data).",
            "Which files work: data\\raw\\mist_grid\\README.md", plain=plain)
    if isinstance(exc, MissingColumnsError):
        where = f" in {Path(exc.path).name}" if exc.path else ""
        return cli_art.error_notice(
            f"CSV catalog{where} is missing columns: {', '.join(exc.missing)}",
            f"Its first (header) line must name: {', '.join(exc.required or exc.missing)}",
            "Example header line:  name,mass,teff,metallicity,age", plain=plain)
    if isinstance(exc, FileNotFoundError):
        path = getattr(exc, "filename", None) or str(exc).split(": ", 1)[-1]
        return cli_art.error_notice(
            "File or folder not found", f"Looked for: {path}",
            "Check the spelling, or list the example data:  .\\stellar profiles", plain=plain)
    return None


def _report_error(exc: BaseException, argv: list[str]) -> None:
    notice = _friendly_notice(exc, _plain_notices(argv))
    if notice is None:
        show_error(str(exc))
    else:
        print(notice, file=sys.stderr)
    if "--debug" in argv:
        traceback.print_exception(exc)


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Keeps the line breaks of descriptions and epilogs, so each example stays one copy-paste line."""

    def __init__(self, prog: str) -> None:
        super().__init__(prog, max_help_position=26)


# `stellar --help` lists the commands in these two groups, in this order. Each summary says what the
# user gets; every command's own --help starts with "<command>: <summary>." and ends with one example.
START_HERE = {
    "demo": "watch the program work on the example star, step by step",
    "profiles": "see the example star snapshots you can analyze",
    "analyze": "measure one star: its polytropic index n and a verdict",
    "screen": "check many stars and list any that look unusual",
    "plot": "draw a graph of one star's insides, centre to surface",
    "guide": "answer questions one at a time; it builds the command",
    "help": "get short cards with examples, e.g.  .\\stellar help star",
}
ADVANCED = {
    "batch": "get a fast results table for a big CSV of stars",
    "uncertainty": "find out how sure the polytropic index n is",
    "validate-external": "compare results with the Sun's model and real stars",
    "prepare-pinn": "turn MESA stars into a training file for the PINN",
    "train-pinn": "teach the PINN from a training file",
    "validate-pinn": "check the trained PINN against the full calculation",
    "predict": "ask the trained PINN about a star you describe",
    "dataset-info": "see what is inside a PINN training file",
}
COMMAND_SUMMARIES = {**START_HERE, **ADVANCED}

_LIMIT = f"{ANOMALY_THRESHOLD:g}"
GLOSSARY = f"""\
Words you will see:
  profile     one snapshot of a star's insides: density, pressure and
              temperature listed layer by layer, centre to surface
  MESA        free software astronomers use to simulate a star's life;
              MESA-Web runs it online; one "job" = one simulated star
  MIST        a published library of ready-made MESA star models
  polytropic index n
              one number for how squeezable a star's gas is: small n =
              stiff, large n = soft (the Sun is close to 3)
  delta_global
              what is left of n after five known physical effects are
              taken away; above {_LIMIT} or below -{_LIMIT} = unusual star (anomaly)
  PINN        physics-informed neural network: a machine-learning model
              trained to obey the equations of a star
  bootstrap   re-fitting many reshuffled copies of the data to see how
              much the answer wobbles (its uncertainty)"""

# Jargon is explained again inside each command that uses it, so every --help screen reads on its own.
# Help strings go through %-formatting: write a literal percent sign as %%.
EXAMPLE_PROFILE = r"data\raw\MESA-Web_Job_03242664908\profile8.data"
JOB_HELP = "MESA-Web job folder, i.e. one simulated star (default: the bundled Sun-like star)"
PROFILE_NUMBER_HELP = "snapshot number from  .\\stellar profiles  (default: the last one; 8 = the Sun today)"
GUIDE_FLAG_HELP = "ask questions one at a time and build this command for you"
QUIET_HELP = "hide the 'What does this mean?' lines under the result"
POINTS_HELP = "layers the star is resampled onto, evenly spaced centre to surface (default: %(default)s)"
STAR_FLAG_HELP = {
    "mass": "mass compared with the Sun: Sun = 1 (allowed 0.08 to 80)",
    "teff": "surface temperature in kelvin, called Teff: Sun = 5778 (allowed 1500 to 60000)",
    "metallicity": "share of elements heavier than helium, written [Fe/H]: 0 = like the Sun, "
                   "-1 = ten times less (allowed -4 to 1; default: 0)",
    "age": "age in billions of years (Gyr): Sun = 4.6 (allowed 0 to 14)",
}
VERDICT_TEXT = (
    "delta_global: what is left of n after five known physical effects\n"
    "(radiation, composition, convection, nuclear burning, degeneracy)\n"
    f"are taken away. Above {_LIMIT} or below -{_LIMIT} = ANOMALY (unusual star);\n"
    "anything else = NORMAL."
)


def _description(name: str, summary: str, details: str) -> str:
    return f"{name}: {summary}.\n\n{details}"


def _example(example: str) -> str:
    return f"Example (copy and paste):\n  {example}"


def _add_command(commands, name: str, details: str, example: str) -> argparse.ArgumentParser:
    """A top-level command: its summary, then details, then one example."""

    return commands.add_parser(name, description=_description(name, COMMAND_SUMMARIES[name], details),
                               epilog=_example(example), formatter_class=_HelpFormatter)


def _add_source(sources, command: str, name: str, summary: str, details: str,
                example: str) -> argparse.ArgumentParser:
    """A second-level command such as `analyze mesa`."""

    return sources.add_parser(name, help=summary, description=_description(f"{command} {name}", summary, details),
                              epilog=_example(example), formatter_class=_HelpFormatter)


def _top_level_description() -> str:
    def block(title: str, rows: dict[str, str]) -> str:
        width = max(map(len, rows)) + 2
        return "\n".join([title, *(f"  {name:<{width}}{summary}" for name, summary in rows.items())])

    return "\n\n".join([
        "Stellar Structure Analyzer: measure how stars hold themselves up,\n"
        "and find stars whose insides don't match known physics.",
        block("Start here:", START_HERE),
        block("Advanced:", ADVANCED),
        "Every command has its own help and example:  .\\stellar analyze --help",
    ])


def _add_star_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mass", type=float, required=True, metavar="SOLAR_MASSES", help=STAR_FLAG_HELP["mass"])
    parser.add_argument("--teff", type=float, required=True, metavar="KELVIN", help=STAR_FLAG_HELP["teff"])
    parser.add_argument("--metallicity", type=float, default=0.0, metavar="FE_H", help=STAR_FLAG_HELP["metallicity"])
    parser.add_argument("--age", type=float, required=True, metavar="GYR", help=STAR_FLAG_HELP["age"])


def build_parser() -> argparse.ArgumentParser:
    parser = StellarArgumentParser(
        prog="stellar",
        description=_top_level_description(),
        epilog=GLOSSARY + "\n\n" + _example(".\\stellar demo"),
        formatter_class=_HelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"stellar-analyzer {__version__}",
                        help="show the version number and stop")
    # The grouped lists in the description replace argparse's one flat list of commands.
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>", help=argparse.SUPPRESS)
    # Set after add_subparsers, which builds every subcommand's prog ("stellar analyze") from the usage.
    parser.usage = "%(prog)s <command> [options]"

    guide = _add_command(
        commands, "guide",
        "No flags to remember: pick from the choices shown, or press Enter to\n"
        "accept the suggestion. It prints the full command it built, so you\n"
        "can learn it, and then runs it.",
        ".\\stellar guide",
    )
    guide.set_defaults(func=_run_guide)

    demo = _add_command(
        commands, "demo",
        "Runs three commands on the bundled Sun-like star and explains each\n"
        "in one sentence: profiles (the snapshots), analyze (today's Sun) and\n"
        "screen (every snapshot). Nothing is saved, and no window opens.",
        ".\\stellar demo",
    )
    demo.set_defaults(func=_run_demo)

    help_command = _add_command(
        commands, "help",
        "One card per command with its main options and examples to copy.\n"
        "'star' explains what the program measures, with a picture of a star;\n"
        "'all' shows every card. For every option of a command, type\n"
        "  .\\stellar <command> --help",
        ".\\stellar help star",
    )
    help_command.add_argument("topic", nargs="?", metavar="topic", choices=[*HELP_TOPICS, *COMMAND_GUIDES.keys(), "all"],
                              help="a command name such as analyze, 'star' for what the program measures, "
                                   "or 'all' (default: list the topics)")
    help_command.set_defaults(func=_run_help)

    profiles = _add_command(
        commands, "profiles",
        "A profile is one snapshot of a star's insides: density, pressure and\n"
        "temperature, layer by layer. MESA is star-simulation software, and\n"
        "one MESA-Web job is one simulated star saved at several ages. This\n"
        "lists each snapshot's number; use it with --profile in other commands.",
        ".\\stellar profiles",
    )
    profiles.add_argument("--job", type=Path, default=DEFAULT_JOB, help=JOB_HELP)
    profiles.add_argument("--json", action="store_true", help="print the list as JSON (text for other programs)")
    profiles.add_argument("--guide", action="store_true", help=GUIDE_FLAG_HELP)
    profiles.set_defaults(func=_run_profiles)

    analyze = _add_command(
        commands, "analyze",
        "The polytropic index n is one number for how squeezable the star's\n"
        "gas is (small n = stiff, large n = soft; the Sun is close to 3).\n"
        "You get n, the five physical effects that shift it, and a verdict.\n\n"
        + VERDICT_TEXT + "\n\n"
        "With nothing after 'analyze' it measures the bundled Sun-like star\n"
        f"(profile {DEFAULT_PROFILE}). To pick another star, choose where it comes from,\n"
        "then see that choice's help:  .\\stellar analyze mesa --help",
        ".\\stellar analyze",
    )
    analyze.add_argument("--quiet", action="store_true", help=QUIET_HELP)
    analyze.set_defaults(func=_run_analyze, source=None)
    sources = analyze.add_subparsers(dest="source", required=False, title="where the star comes from")
    star = _add_source(
        sources, "analyze", "star", "measure a star you describe with numbers",
        "From mass, temperature, metallicity and age the program builds a\n"
        "simple stand-in model of the star (a 'surrogate') and measures that.\n"
        "Quick, but rougher than a real profile: n can differ a lot from\n"
        "'analyze mesa' for the same star.",
        ".\\stellar analyze star --name Sun --mass 1 --teff 5778 --age 4.6",
    )
    star.add_argument("--name", default="Custom Star", help="label shown in the results (default: %(default)s)")
    _add_star_flags(star)
    mesa = _add_source(
        sources, "analyze", "mesa", "measure one snapshot of a MESA-Web star",
        "MESA is star-simulation software and MESA-Web runs it online; one\n"
        "job is one star saved at several ages (profiles). With no options\n"
        "this measures the bundled Sun-like star at its last snapshot (8 =\n"
        "the Sun today). List the snapshots with  .\\stellar profiles",
        ".\\stellar analyze mesa --profile 8",
    )
    mesa.add_argument("--job", type=Path, default=DEFAULT_JOB, help=JOB_HELP)
    mesa.add_argument("--profile", type=int, help=PROFILE_NUMBER_HELP)
    profile = _add_source(
        sources, "analyze", "profile", "measure a profile file you already have",
        "A profile file lists a star's insides layer by layer. Accepted: MESA\n"
        "profile files (profileN.data) and MIST or BaSTI profiles (MIST and\n"
        "BaSTI are published libraries of star models). MIST track tables,\n"
        "with one row per age and no layers, do not work.",
        f".\\stellar analyze profile {EXAMPLE_PROFILE}",
    )
    profile.add_argument("path", type=Path, help="the profile file to read")
    profile.add_argument("--points", type=int, default=500, help=POINTS_HELP)
    for source in (star, mesa, profile):
        source.add_argument("--output", help="save the result to this JSON file instead of showing tables")
        source.add_argument("--json", action="store_true",
                            help="print the result as JSON (text for other programs) instead of tables")
        source.add_argument("--full", action="store_true",
                            help="with --json or --output: also include every layer's numbers")
        # SUPPRESS: `analyze --quiet mesa` keeps the flag given before the source.
        source.add_argument("--quiet", action="store_true", default=argparse.SUPPRESS, help=QUIET_HELP)
        source.add_argument("--guide", action="store_true", help=GUIDE_FLAG_HELP)
        source.set_defaults(func=_run_analyze)

    plot = _add_command(
        commands, "plot",
        "Opens a window with the graph: the left edge is the centre of the\n"
        "star, the right edge its surface. Choose what to draw:\n"
        "  density, pressure, temperature   how each changes with depth\n"
        "  local-n   the polytropic index n (how squeezable the gas is),\n"
        "            measured separately in each layer",
        ".\\stellar plot density",
    )
    plot.add_argument("field", choices=list(PLOT_FIELDS), help="what to draw (see the list above)")
    plot.add_argument("--job", type=Path, default=DEFAULT_JOB, help=JOB_HELP)
    plot.add_argument("--profile", type=int,
                      help=f"snapshot number from  .\\stellar profiles  (default: {DEFAULT_PROFILE}, the Sun "
                           "today; with --job, that job's last snapshot)")
    plot.add_argument("--save", type=Path, help="also save the graph as a PNG picture at this path")
    plot.add_argument("--save-only", action="store_true", help="only save the PNG (needs --save); no window opens")
    plot.add_argument("--terminal", action="store_true",
                      help="draw the graph with text characters here instead of opening a window")
    plot.add_argument("--width", type=int, default=PLOT_MAX_WIDTH,
                      help=f"graph width in characters, with --terminal (max {PLOT_MAX_WIDTH})")
    plot.add_argument("--height", type=int, default=PLOT_MAX_HEIGHT,
                      help=f"graph height in lines, with --terminal (max {PLOT_MAX_HEIGHT})")
    plot.add_argument("--guide", action="store_true", help=GUIDE_FLAG_HELP)
    plot.set_defaults(func=_run_plot)

    batch = _add_command(
        commands, "batch",
        "A CSV file is a table saved as text, one star per line. Its first\n"
        "line must name the columns mass,teff,metallicity,age (name is\n"
        "optional). This uses a fast approximation instead of the full\n"
        "calculation that 'screen catalog' runs, so it copes with thousands\n"
        "of stars. The output CSV opens in Excel or any spreadsheet.",
        ".\\stellar batch data\\examples\\stars.csv --output outputs\\stars_results.csv",
    )
    batch.add_argument("input", type=Path, help="CSV file of stars with columns mass,teff,metallicity,age")
    batch.add_argument("--output", required=True, help="CSV file to write the results to (required)")
    batch.add_argument("--guide", action="store_true", help=GUIDE_FLAG_HELP)
    batch.set_defaults(func=_run_batch)

    screen = _add_command(
        commands, "screen",
        "Each star gets its polytropic index n (how squeezable its gas is) and\n"
        + VERDICT_TEXT + "\n"
        "Results open in a desktop table, unless you add --terminal (print\n"
        "them here) or --output FILE (save them).\n\n"
        "With nothing after 'screen' it checks every snapshot of the bundled\n"
        "Sun-like star. To check other stars, choose what to check, then see\n"
        "that choice's help:  .\\stellar screen catalog --help",
        ".\\stellar screen",
    )
    screen.add_argument("--quiet", action="store_true", help=QUIET_HELP)
    screen.set_defaults(func=_run_screen, source=None)
    screen_sources = screen.add_subparsers(dest="source", required=False, title="what to check")
    screen_catalog = _add_source(
        screen_sources, "screen", "catalog", "check every star in a CSV list",
        "A CSV file is a table saved as text. Its first line must name the\n"
        "columns name,mass,teff,metallicity,age (name and metallicity are\n"
        "optional). Each star is measured from these numbers, like\n"
        "'analyze star'.",
        ".\\stellar screen catalog data\\examples\\stars.csv",
    )
    screen_catalog.add_argument("input", type=Path, help="CSV file of stars, one per line")
    screen_mesa = _add_source(
        screen_sources, "screen", "mesa", "check every snapshot of a MESA-Web star",
        "MESA is star-simulation software and MESA-Web runs it online; one\n"
        "job is one star saved at several ages (profiles). With no options\n"
        "this checks every snapshot of the bundled Sun-like star.",
        ".\\stellar screen mesa",
    )
    screen_mesa.add_argument("--job", type=Path, default=DEFAULT_JOB, help=JOB_HELP)
    screen_mesa.add_argument("--profile", type=int, action="append",
                             help="snapshot number to check; repeat for more, e.g. --profile 2 --profile 8 "
                                  "(default: all)")
    screen_profile = _add_source(
        screen_sources, "screen", "profile", "check profile files you name",
        "A profile file lists a star's insides layer by layer: MESA\n"
        "profileN.data files, or MIST or BaSTI profiles (MIST and BaSTI are\n"
        "published libraries of star models).",
        f".\\stellar screen profile {EXAMPLE_PROFILE}",
    )
    screen_profile.add_argument("path", type=Path, nargs="+", help="one or more profile files, separated by spaces")
    screen_profile.add_argument("--points", type=int, default=500, help=POINTS_HELP)
    screen_folder = _add_source(
        screen_sources, "screen", "folder", "check every profile file in a folder",
        "A profile file lists a star's insides layer by layer. This reads\n"
        "every .data, .profile, .txt and .csv file in the folder and its\n"
        "subfolders, so keep only profile files there.",
        ".\\stellar screen folder data\\examples\\profiles",
    )
    screen_folder.add_argument("folder", type=Path, help="folder that holds the profile files")
    screen_folder.add_argument("--points", type=int, default=500, help=POINTS_HELP)
    for screen_source in (screen_catalog, screen_mesa, screen_profile, screen_folder):
        screen_source.add_argument("--output", type=Path, help="save the results to this file instead of "
                                                               "opening the desktop table")
        screen_source.add_argument("--format", choices=("json", "csv"), default=None,
                                   help="layout for --output and --terminal: json (default) or csv, "
                                        "which opens in Excel")
        screen_source.add_argument("--terminal", action="store_true",
                                   help="print the results here instead of opening the desktop table")
        screen_source.add_argument("--quiet", action="store_true", default=argparse.SUPPRESS, help=QUIET_HELP)
        screen_source.add_argument("--guide", action="store_true", help=GUIDE_FLAG_HELP)
        screen_source.set_defaults(func=_run_screen)

    uncertainty = _add_command(
        commands, "uncertainty",
        "Uses the bootstrap: the fit for n (how squeezable the star's gas is)\n"
        "is repeated on many reshuffled copies of the star's layers, and the\n"
        "spread of the answers shows how much n wobbles. You get a 95% range\n"
        "for n. Prints JSON (text for other programs) unless you use --output.",
        ".\\stellar uncertainty --profile 8 --bootstrap 100 --output outputs\\uncertainty.json",
    )
    uncertainty.add_argument("--job", type=Path, default=DEFAULT_JOB, help=JOB_HELP)
    uncertainty.add_argument("--profile", type=int, required=True,
                             help="snapshot number from  .\\stellar profiles  (required; 8 = the Sun today)")
    uncertainty.add_argument("--bootstrap", type=int, default=1000, metavar="RESAMPLES",
                             help="how many re-fits: more = steadier answer but slower; the default "
                                  "takes several minutes, 100 is a quick try (default: %(default)s)")
    uncertainty.add_argument("--seed", type=int, default=42,
                             help="starting number for the random reshuffling; the same seed gives the same "
                                  "answer every time (default: %(default)s)")
    uncertainty.add_argument("--output", type=Path, help="save the result to this JSON file instead of printing it")
    uncertainty.add_argument("--include-samples", action="store_true",
                             help="also keep every re-fitted n, not just the summary")
    uncertainty.add_argument("--guide", action="store_true", help=GUIDE_FLAG_HELP)
    uncertainty.set_defaults(func=_run_uncertainty)

    prepare = _add_command(
        commands, "prepare-pinn",
        "A PINN (physics-informed neural network) is a machine-learning model\n"
        "trained to obey the equations of a star. This collects every profile\n"
        "(snapshot of a star's insides) from one or more MESA-Web jobs\n"
        "(simulated stars) into one training file.\n"
        "Without --output it REPLACES data\\processed\\pinn_dataset.npz, the\n"
        "file train-pinn uses by default.",
        ".\\stellar prepare-pinn --output outputs\\pinn_example.npz",
    )
    prepare.add_argument(
        "--job",
        type=Path,
        action="append",
        default=None,
        help="MESA-Web job folder to include; repeat --job once per star (default: the bundled Sun-like star)",
    )
    prepare.add_argument("--grid", type=Path,
                         help="use an HDF5 file (a data-file format) holding many profiles instead of --job")
    prepare.add_argument("--output", type=Path, help="training file to write (default: "
                                                     "data\\processed\\pinn_dataset.npz, or pinn_grid.h5 with --grid)")
    prepare.add_argument("--points", type=int, default=500,
                         help="layers kept per profile, evenly spaced centre to surface (default: %(default)s)")
    prepare.add_argument("--limit", type=int, help="with --grid: use only the first N profiles")
    prepare.add_argument("--min-samples", type=int, default=3,
                         help="stop with an error if fewer profiles than this are found (default: %(default)s)")
    prepare.add_argument("--guide", action="store_true", help=GUIDE_FLAG_HELP)
    prepare.set_defaults(func=_run_prepare)

    info = _add_command(
        commands, "dataset-info",
        "Prints, as JSON (text for other programs), how many profiles (star\n"
        "snapshots) a PINN training file holds and the shape of its arrays.\n"
        "PINN = physics-informed neural network; prepare-pinn makes the file.",
        ".\\stellar dataset-info",
    )
    info.add_argument("data", type=Path, nargs="?", default=DEFAULT_DATASET,
                      help="training file, .npz or .h5 (default: data\\processed\\pinn_dataset.npz)")
    info.add_argument("--guide", action="store_true", help=GUIDE_FLAG_HELP)
    info.set_defaults(func=_run_dataset_info)

    train = _add_command(
        commands, "train-pinn",
        "The PINN (physics-informed neural network) learns from the training\n"
        "file made by prepare-pinn; the trained model is saved as a\n"
        "'checkpoint' file. Without --output it REPLACES\n"
        "models\\pinn_checkpoint.pt, the model predict and validate-pinn use.\n"
        "Settings come from --config; any flag below overrides that setting.\n"
        "An epoch is one pass through all the training data.",
        ".\\stellar train-pinn --epochs 2 --device cpu --output outputs\\pinn_example.pt",
    )
    train.add_argument("--data", type=Path, default=DEFAULT_DATASET,
                       help="training file from prepare-pinn (default: data\\processed\\pinn_dataset.npz)")
    train.add_argument("--config", type=Path, help="JSON file of training settings, e.g. configs\\pinn_training.json")
    train.add_argument("--epochs", type=int, help="passes through the training data; 2 = a quick test")
    train.add_argument("--batch-size", type=int, dest="batch_size", help="profiles used per learning step")
    train.add_argument("--learning-rate", type=float, dest="learning_rate",
                       help="size of each learning step: too big = unstable, too small = slow")
    train.add_argument("--lambda-physics", type=float, dest="lambda_physics",
                       help="how much obeying the star equations counts against matching the data")
    train.add_argument("--patience", type=int, help="stop early after this many epochs without improvement")
    train.add_argument("--seed", type=int, help="starting number for randomness; the same seed repeats the same run")
    train.add_argument("--device", choices=["auto", "cpu", "cuda"],
                       help="where to compute: cpu, cuda (an NVIDIA graphics card), or auto (cuda if found)")
    train.add_argument("--num-heads", type=int, dest="num_heads",
                       help="attention heads in the model's RadialAttention layer (an advanced model setting)")
    train.add_argument("--output", dest="output_path",
                       help="checkpoint file to save (default: models\\pinn_checkpoint.pt)")
    train.add_argument("--guide", action="store_true", help=GUIDE_FLAG_HELP)
    train.set_defaults(func=_run_train)

    predict = _add_command(
        commands, "predict",
        "An instant estimate from the trained PINN (physics-informed neural\n"
        "network) instead of the full calculation: the five effects that\n"
        "shift the polytropic index n, and the star's insides layer by layer.\n"
        "The JSON output is long, so --output is recommended. Needs a trained\n"
        "checkpoint (model file) from train-pinn.",
        ".\\stellar predict --mass 1 --teff 5778 --age 4.6 --output outputs\\predict_example.json",
    )
    predict.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "pinn_checkpoint.pt",
                         help="trained model file from train-pinn (default: models\\pinn_checkpoint.pt)")
    _add_star_flags(predict)
    predict.add_argument("--points", type=int, default=500,
                         help="layers to predict, evenly spaced centre to surface (default: %(default)s)")
    predict.add_argument("--output", help="save the prediction to this JSON file instead of printing it")
    predict.add_argument("--guide", action="store_true", help=GUIDE_FLAG_HELP)
    predict.set_defaults(func=_run_predict)

    validate_external = _add_command(
        commands, "validate-external",
        "Checks a result against two outside references:\n"
        "  Model S        the standard computer model of the Sun\n"
        "  Kepler LEGACY  real stars measured by the Kepler space telescope\n"
        "                 from how they vibrate (asteroseismology)\n"
        "Prints JSON (text for other programs) with, for each reference:\n"
        "  delta_n     difference in the polytropic index n\n"
        "  rms         typical size of the difference between the two\n"
        "  psi         Model S only: how alike the two density curves are in\n"
        "              shape (defined by this program, 1 = same, 0 = unlike)\n"
        "  consistent  true when the difference is within --threshold\n\n"
        "First choose what to check, then see that choice's help:\n"
        "  .\\stellar validate-external mesa --help",
        ".\\stellar validate-external mesa --profile 8",
    )
    validate_external_sources = validate_external.add_subparsers(dest="source", required=True, title="what to check")
    validate_external_mesa = _add_source(
        validate_external_sources, "validate-external", "mesa", "check one snapshot of a MESA-Web star",
        "MESA is star-simulation software and MESA-Web runs it online; one\n"
        "job is one star saved at several ages (profiles).",
        ".\\stellar validate-external mesa --profile 8",
    )
    validate_external_mesa.add_argument("--job", type=Path, default=DEFAULT_JOB, help=JOB_HELP)
    validate_external_mesa.add_argument("--profile", type=int, help=PROFILE_NUMBER_HELP)
    validate_external_profile = _add_source(
        validate_external_sources, "validate-external", "profile", "check a profile file you already have",
        "A profile file lists a star's insides layer by layer: MESA\n"
        "profileN.data files, or MIST or BaSTI profiles (MIST and BaSTI are\n"
        "published libraries of star models).",
        f".\\stellar validate-external profile {EXAMPLE_PROFILE}",
    )
    validate_external_profile.add_argument("path", type=Path, help="the profile file to read")
    validate_external_profile.add_argument("--points", type=int, default=500, help=POINTS_HELP)
    for validate_external_source in (validate_external_mesa, validate_external_profile):
        validate_external_source.add_argument(
            "--kic", type=int,
            help="pick the Kepler LEGACY star by its KIC number, its ID in the Kepler catalog "
                 "(default: the star closest in temperature)",
        )
        validate_external_source.add_argument(
            "--threshold", type=float, default=0.25,
            help="largest difference still called consistent, as a fraction: 0.25 = 25%% (default: %(default)s)",
        )
        validate_external_source.add_argument("--output", help="save the report to this JSON file instead of printing it")
        validate_external_source.add_argument("--guide", action="store_true", help=GUIDE_FLAG_HELP)
        validate_external_source.set_defaults(func=_run_validate_external)

    validate = _add_command(
        commands, "validate-pinn",
        "Runs the trained PINN (physics-informed neural network) on one MESA\n"
        "snapshot and compares it with the full calculation. Prints JSON:\n"
        "  delta_mae     average error in the five physical effects\n"
        "  profile_rmse  typical error in the star's insides, per quantity\n"
        "Smaller is better; 0 = perfect.",
        ".\\stellar validate-pinn --profile 8",
    )
    validate.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "pinn_checkpoint.pt",
                          help="trained model file from train-pinn (default: models\\pinn_checkpoint.pt)")
    validate.add_argument("--job", type=Path, default=DEFAULT_JOB, help=JOB_HELP)
    validate.add_argument("--profile", type=int, default=8,
                          help="snapshot number from  .\\stellar profiles  (default: %(default)s, the Sun today)")
    validate.add_argument("--points", type=int, default=500,
                          help="layers compared, evenly spaced centre to surface (default: %(default)s)")
    validate.add_argument("--output", help="save the report to this JSON file instead of printing it")
    validate.add_argument("--guide", action="store_true", help=GUIDE_FLAG_HELP)
    validate.set_defaults(func=_run_validate)

    add_global_flags(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    global _active_argv
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    _active_argv = effective_argv
    try:
        parser = build_parser()
        if all(item in GLOBAL_FLAG_NAMES for item in effective_argv):  # `stellar`, `stellar --no-art`, ...
            flags = argparse.Namespace(**{dest: flag in effective_argv for flag, dest, _ in cli_art.GLOBAL_FLAGS})
            _show_welcome(flags, more_help=True)
            return 0
        if "--guide" in effective_argv:
            topic = next((item for item in effective_argv if item in COMMAND_GUIDES), "screen")
            _run_command_guide(topic)
            return 0
        args = parser.parse_args(effective_argv)
        args.func(args)
        return 0
    except (FileNotFoundError, ValueError, ImportError, RuntimeError) as exc:
        _report_error(exc, effective_argv)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

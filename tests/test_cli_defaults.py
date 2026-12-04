"""Short-path defaults (`analyze`, `screen`, `plot FIELD`, `demo`), "What does this mean?" lines, --quiet,
and full paths for written files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stellar_analyzer import cli, cli_art
from stellar_analyzer.cli import DEFAULT_JOB, DEFAULT_PROFILE, build_parser, main
from stellar_analyzer.core.data_loader import list_mesa_profiles
from stellar_analyzer.core.pipeline import analyze_mesa_job

BUNDLED_PROFILES = [int(item["profile_number"]) for item in list_mesa_profiles(DEFAULT_JOB)]


@pytest.fixture(scope="module")
def sun_result():
    """One real analysis of the bundled profile 8, reused by the spies below."""

    return analyze_mesa_job(DEFAULT_JOB, DEFAULT_PROFILE)


@pytest.fixture
def mesa_calls(monkeypatch, sun_result):
    """Record (job, profile) for every analyze_mesa_job call the CLI makes; return the real profile-8 result."""

    calls: list[tuple[Path, int | None]] = []

    def spy(job, profile=None):
        calls.append((Path(job), profile))
        return sun_result

    monkeypatch.setattr(cli, "analyze_mesa_job", spy)
    return calls


@pytest.fixture
def screen_window(monkeypatch):
    """Stand-in for the Tkinter results table; collects the records it would have shown."""

    shown: list[list[dict]] = []
    monkeypatch.setattr("stellar_analyzer.visualization.show_screen_window", lambda records: shown.append(records))
    return shown


def _flat(text: str) -> str:
    return text.replace("\n", "")


# analyze -------------------------------------------------------------------

def test_analyze_with_no_arguments_uses_bundled_profile_8_and_says_so(mesa_calls, capsys):
    assert main(["analyze"]) == 0
    assert mesa_calls == [(DEFAULT_JOB, DEFAULT_PROFILE)]
    out = _flat(capsys.readouterr().out)
    assert "Note: no input given" in out
    assert f".\\stellar analyze mesa --profile {DEFAULT_PROFILE}" in out


def test_analyze_with_no_arguments_runs_the_real_pipeline(capsys):
    assert main(["analyze", "--no-art"]) == 0
    out = capsys.readouterr().out
    assert f"profile{DEFAULT_PROFILE}.data" in out
    assert "What does this mean?" in out


@pytest.mark.parametrize("argv, expected", [
    (["analyze", "mesa"], (DEFAULT_JOB, None)),  # explicit source: still the job's last snapshot
    (["analyze", "mesa", "--profile", "3"], (DEFAULT_JOB, 3)),
])
def test_analyze_with_arguments_keeps_current_behaviour(mesa_calls, capsys, argv, expected):
    assert main(argv) == 0
    assert mesa_calls == [expected]
    assert "Note:" not in capsys.readouterr().out


def test_analyze_parser_leaves_source_unset_without_input():
    args = build_parser().parse_args(["analyze"])
    assert args.source is None and args.func is cli._run_analyze


# screen --------------------------------------------------------------------

def test_screen_with_no_arguments_screens_every_bundled_snapshot(mesa_calls, screen_window, capsys):
    assert main(["screen"]) == 0
    assert mesa_calls == [(DEFAULT_JOB, number) for number in BUNDLED_PROFILES]
    assert len(screen_window) == 1 and len(screen_window[0]) == len(BUNDLED_PROFILES)
    out = _flat(capsys.readouterr().out)
    assert "Note: no input given" in out and ".\\stellar screen mesa" in out
    assert "What does this mean?" in out


def test_screen_with_arguments_keeps_current_behaviour(mesa_calls, capsys):
    assert main(["screen", "mesa", "--profile", "2", "--terminal"]) == 0
    assert mesa_calls == [(DEFAULT_JOB, 2)]
    out = capsys.readouterr().out
    assert "Note:" not in out
    assert json.loads(out)[0]["star_profile_id"] == "profile_2"


# plot ----------------------------------------------------------------------

def test_plot_field_alone_defaults_to_profile_8(mesa_calls, capsys):
    assert main(["plot", "density", "--terminal"]) == 0
    assert mesa_calls == [(DEFAULT_JOB, DEFAULT_PROFILE)]
    assert f"plots profile {DEFAULT_PROFILE}" in capsys.readouterr().out


@pytest.mark.parametrize("extra, expected_profile", [(["--profile", "3"], 3), ([], None)])
def test_plot_with_arguments_keeps_current_behaviour(mesa_calls, capsys, tmp_path, extra, expected_profile):
    job = tmp_path if not extra else DEFAULT_JOB  # with --job and no --profile: that job's last snapshot
    assert main(["plot", "density", "--job", str(job), *extra, "--terminal"]) == 0
    assert mesa_calls == [(job, expected_profile)]
    assert "Note:" not in capsys.readouterr().out


# demo ----------------------------------------------------------------------

def test_demo_runs_profiles_analyze_screen_with_one_sentence_each(mesa_calls, screen_window, capsys):
    assert main(["demo"]) == 0
    assert mesa_calls[0] == (DEFAULT_JOB, DEFAULT_PROFILE)
    assert mesa_calls[1:] == [(DEFAULT_JOB, number) for number in BUNDLED_PROFILES]
    assert screen_window == []  # the demo never opens a window
    out = capsys.readouterr().out
    positions = [out.index(f"Step {number} of 3: {name}") for number, name in
                 enumerate(("profiles", "analyze", "screen"), 1)]
    assert positions == sorted(positions)
    for _, sentence in cli.DEMO_STEPS:
        assert sentence.count(". ") == 0 and sentence.endswith(".")  # one sentence
    assert out.count("What does this mean?") == 2


def test_demo_is_listed_in_help_and_has_a_guide(capsys):
    assert "demo" in cli.START_HERE and "demo" in cli.COMMAND_GUIDES
    assert main(["help", "demo"]) == 0
    assert ".\\stellar demo" in capsys.readouterr().out


# "What does this mean?" ----------------------------------------------------

def _meaning_body(text: str) -> list[str]:
    title, *body = text.split("\n")
    assert title == cli_art.MEANING_TITLE
    return body


def test_analysis_meaning_explains_n_threshold_and_top_driver(sun_result):
    body = _meaning_body(cli_art.analysis_meaning(sun_result))
    assert len(body) <= cli_art.MEANING_MAX_LINES
    assert all(len(line) <= cli_art.MAX_WIDTH for line in body)
    assert cli_art.n_meaning(sun_result["global_fit"]["n_global"]) in body[0]
    assert "below 5.0" in body[1]
    assert "nuclear concentration" in body[2]  # largest |delta n| for the bundled Sun


def test_analysis_meaning_reports_an_anomaly_above_the_line(sun_result):
    anomalous = {**sun_result, "anomaly_score": -7.5, "status": "Anomaly"}
    assert "|delta_global| = 7.5 is above 5.0" in cli_art.analysis_meaning(anomalous)


def test_screen_meaning_summarises_many_stars():
    records = [
        {"star_profile_id": "a", "n_global": 1.5, "delta_global": 0.4, "classification": "Normal",
         "delta_n_rad": 0.0, "delta_n_mu": 0.0, "delta_n_conv": 0.9, "delta_n_nuc": 0.1, "delta_n_deg": 0.0},
        {"star_profile_id": "b", "n_global": 3.0, "delta_global": 6.2, "classification": "Anomaly",
         "delta_n_rad": 0.0, "delta_n_mu": 0.0, "delta_n_conv": 0.8, "delta_n_nuc": 0.2, "delta_n_deg": 0.0},
        {"star_profile_id": "c", "n_global": 2.0, "delta_global": 1.0, "classification": "Normal",
         "delta_n_rad": 0.0, "delta_n_mu": 0.0, "delta_n_conv": 0.0, "delta_n_nuc": 0.3, "delta_n_deg": 0.0},
    ]
    body = _meaning_body(cli_art.screen_meaning(records))
    assert len(body) <= cli_art.MEANING_MAX_LINES
    assert all(len(line) <= cli_art.MAX_WIDTH for line in body)
    assert "1.5 to 3" in body[0]
    assert "1 of 3 have |delta_global| above 5.0" in body[1]
    assert "in 2 of 3: convection" in body[2]


@pytest.mark.parametrize("argv", [["analyze", "--quiet"], ["analyze", "--quiet", "mesa"], ["analyze", "mesa", "--quiet"]])
def test_quiet_hides_the_meaning_lines_for_analyze(mesa_calls, capsys, argv):
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "What does this mean?" not in out and "Global n" in out


def test_quiet_hides_the_meaning_lines_for_screen(mesa_calls, screen_window, capsys):
    assert main(["screen", "mesa", "--quiet"]) == 0
    assert "What does this mean?" not in capsys.readouterr().out


@pytest.mark.parametrize("argv", [
    ["analyze", "mesa", "--json"],
    ["screen", "mesa", "--terminal"],
    ["screen", "mesa", "--terminal", "--format", "csv"],
])
def test_meaning_lines_never_reach_json_or_csv(mesa_calls, capsys, argv):
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "What does this mean?" not in out and "Note:" not in out
    if "csv" in argv:
        assert out.startswith("star_profile_id,")
    else:
        json.loads(out)


# Full paths for written files ----------------------------------------------

def test_written_files_are_reported_with_their_full_path(mesa_calls, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "stars.csv").write_text("name,mass,teff,metallicity,age\nsun,1,5778,0,4.6\n", encoding="utf-8")
    commands = {
        "analyze.json": ["analyze", "mesa", "--output", "analyze.json"],
        "screen.csv": ["screen", "mesa", "--profile", "8", "--format", "csv", "--output", "screen.csv"],
        "screen.json": ["screen", "mesa", "--profile", "8", "--output", "screen.json"],
        "batch.csv": ["batch", "stars.csv", "--output", "batch.csv"],
        "graph.png": ["plot", "density", "--save", "graph.png", "--save-only"],
    }
    for name, argv in commands.items():
        assert main(argv) == 0, name
        out = _flat(capsys.readouterr().out)
        assert str((tmp_path / name).resolve()) in out, name
        assert (tmp_path / name).is_file(), name


def test_pinn_commands_report_full_paths_on_stderr_and_keep_stdout_json(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("stellar_analyzer.ml.training_data.prepare_mesa_datasets",
                        lambda *args, **kwargs: {"output": "data.npz"})
    monkeypatch.setattr("stellar_analyzer.ml.pinn_model.load_training_dataset", lambda path: None)
    monkeypatch.setattr("stellar_analyzer.ml.pinn_model.train_pinn",
                        lambda dataset, config: {"weights": "model.pt"})
    for argv, name in ((["prepare-pinn"], "data.npz"), (["train-pinn", "--epochs", "1"], "model.pt")):
        assert main(argv) == 0
        captured = capsys.readouterr()
        json.loads(captured.out)
        assert f"Wrote {(tmp_path / name).resolve()}" in captured.err

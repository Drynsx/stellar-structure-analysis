import argparse
import io
from pathlib import Path

import pytest

from stellar_analyzer import __version__, cli_art
from stellar_analyzer.cli import DEFAULT_JOB, build_parser, main
from stellar_analyzer.cli_art import (
    ART_PIECES, CARD_MAX_LINES, MAX_WIDTH, Progress, analysis_card, anomaly_gauge, art_enabled, art_problems,
    color_enabled, first_steps, is_plain_ascii, pick, screen_table, screen_tally, show, welcome_banner,
)
from stellar_analyzer.core.pipeline import analyze_mesa_job
from stellar_analyzer.ui import format_number
from stellar_analyzer.visualization import terminal_plot_text

SNAPSHOTS = Path(__file__).parent / "snapshots"


class FakeStream(io.StringIO):
    def __init__(self, tty=True, encoding="utf-8"):
        super().__init__()
        self._tty = tty
        self._encoding = encoding

    def isatty(self):
        return self._tty

    @property
    def encoding(self):
        return self._encoding


TTY = FakeStream(tty=True)
PIPE = FakeStream(tty=False)
CLEAN_ENV: dict[str, str] = {}


def parse(*argv):
    return build_parser().parse_args(list(argv))


def enabled(args, stream=TTY, environ=CLEAN_ENV, width=80):
    return art_enabled(args, stream=stream, environ=environ, width=width)


def assert_fits(text, max_lines=None):
    assert is_plain_ascii(text), text
    lines = text.split("\n")
    assert max(len(line) for line in lines) <= MAX_WIDTH, text
    if max_lines is not None:
        assert len(lines) <= max_lines, text


@pytest.fixture(scope="module")
def profile8():
    return analyze_mesa_job(DEFAULT_JOB, 8)


@pytest.fixture
def tty(monkeypatch):
    """Make stdout and stderr look like a wide interactive terminal with art allowed.

    capsys swaps sys.stdout when the test body starts, so patch the check, not the stream.
    """

    monkeypatch.setattr(cli_art, "_is_tty", lambda _stream: True)
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.delenv("STELLAR_NO_ART", raising=False)


# Rule 2: machine output and non-TTY stdout ---------------------------------

def test_art_enabled_for_human_output_on_a_wide_tty():
    assert enabled(parse("analyze", "mesa", "--profile", "8"))
    assert enabled(parse("plot", "density", "--terminal"))
    assert enabled(parse("help"))
    assert enabled(parse("screen", "mesa"))  # window mode: results table goes to the terminal


def test_art_enabled_accepts_no_args():
    assert enabled(None)
    assert not enabled(None, stream=PIPE)


def test_no_art_when_stdout_is_piped_or_redirected():
    assert not enabled(parse("analyze", "mesa"), stream=PIPE)


def test_no_art_when_stream_has_no_isatty_or_is_closed():
    assert not enabled(None, stream=object())

    class ClosedStream:
        def isatty(self):
            raise ValueError("I/O operation on closed file")

    assert not enabled(None, stream=ClosedStream())


@pytest.mark.parametrize("argv", [
    ("analyze", "mesa", "--output", "result.json"),
    ("analyze", "star", "--mass", "1", "--teff", "5778", "--age", "4.6", "--json"),
    ("profiles", "--json"),
    ("screen", "mesa", "--terminal"),
    ("screen", "mesa", "--terminal", "--format", "csv"),
    ("screen", "folder", "data", "--format", "json"),
    ("screen", "catalog", "stars.csv", "--output", "out.csv"),
    ("batch", "stars.csv", "--output", "out.csv"),
    ("train-pinn", "--output", "model.pt"),
])
def test_no_art_for_machine_output_flags(argv):
    assert not enabled(parse(*argv))


@pytest.mark.parametrize("command", sorted(cli_art.JSON_ONLY_COMMANDS))
def test_no_art_for_commands_whose_stdout_is_json(command):
    assert not enabled(argparse.Namespace(command=command))


# Rule 3: --no-art, STELLAR_NO_ART, NO_COLOR --------------------------------

@pytest.mark.parametrize("argv", [
    ("--no-art", "plot", "density"),
    ("plot", "density", "--no-art"),
    ("analyze", "--no-art", "mesa"),
    ("analyze", "mesa", "--profile", "8", "--no-art"),
    ("--no-art", "help"),
])
def test_no_art_flag_works_before_or_after_the_subcommand(argv):
    args = parse(*argv)
    assert args.no_art is True
    assert not enabled(args)


def test_global_flags_default_to_false():
    args = parse("plot", "density")
    assert (args.no_art, args.fancy, args.debug) == (False, False, False)
    assert parse("--fancy", "plot", "density").fancy is True
    assert parse("plot", "density", "--fancy").fancy is True
    assert parse("plot", "density", "--debug").debug is True


@pytest.mark.parametrize("value", ["1", "true", "YES", " on "])
def test_stellar_no_art_env_disables_art(value):
    assert not enabled(parse("help"), environ={"STELLAR_NO_ART": value})


@pytest.mark.parametrize("value", ["", "0", "false", "no"])
def test_stellar_no_art_env_false_values_keep_art(value):
    assert enabled(parse("help"), environ={"STELLAR_NO_ART": value})


def test_no_color_removes_colour_but_not_art():
    env = {"NO_COLOR": "1"}
    assert enabled(parse("help"), environ=env)
    assert not color_enabled(env)
    assert color_enabled({})
    assert color_enabled({"NO_COLOR": ""})


# Rule 4: width -------------------------------------------------------------

def test_narrow_terminal_disables_art():
    args = parse("help")
    assert not enabled(args, width=MAX_WIDTH - 1)
    assert enabled(args, width=MAX_WIDTH)


def test_real_terminal_width_is_used_by_default(monkeypatch):
    monkeypatch.setenv("COLUMNS", "40")
    assert not art_enabled(None, stream=TTY, environ=CLEAN_ENV)
    monkeypatch.setenv("COLUMNS", "120")
    assert art_enabled(None, stream=TTY, environ=CLEAN_ENV)


# pick / show ---------------------------------------------------------------

ART, PLAIN, FANCY = "+--+\n|ok|\n+--+", "ok", "┌──┐"


def choose(args, stream=TTY, environ=CLEAN_ENV, width=80):
    return pick(args, ART, PLAIN, fancy=FANCY, stream=stream, environ=environ, width=width)


def test_pick_falls_back_to_plain_line_when_narrow_or_no_art():
    assert choose(parse("help")) == ART
    assert choose(parse("help"), width=40) == PLAIN
    assert choose(parse("help", "--no-art")) == PLAIN
    assert choose(parse("help"), environ={"STELLAR_NO_ART": "1"}) == PLAIN


def test_pick_prints_nothing_at_all_for_machine_output():
    assert choose(parse("help"), stream=PIPE) == ""
    assert choose(parse("analyze", "mesa", "--json"), width=40) == ""


def test_fancy_art_needs_flag_and_an_encodable_stream():
    assert choose(parse("help", "--fancy")) == FANCY
    assert choose(parse("help", "--fancy"), stream=FakeStream(encoding="cp1252")) == ART
    assert choose(parse("help", "--fancy"), width=40) == PLAIN
    assert choose(parse("help")) == ART


def test_show_writes_only_to_a_tty():
    out = FakeStream()
    assert show(parse("help"), "[art]", "plain", stream=out, environ=CLEAN_ENV, width=80)
    assert out.getvalue() == "[art]\n"
    piped = FakeStream(tty=False)
    assert not show(parse("help"), "[art]", "plain", stream=piped, environ=CLEAN_ENV, width=80)
    assert piped.getvalue() == ""


# Rules 1, 5, 6: the art itself ---------------------------------------------

@pytest.mark.parametrize("name", sorted(ART_PIECES))
def test_every_art_piece_follows_the_rules(name):
    art, plain, max_lines = ART_PIECES[name]
    assert art_problems(art, max_lines, plain=plain) == []
    assert len(plain) <= MAX_WIDTH


def test_art_problems_reports_each_broken_rule():
    assert not is_plain_ascii("café")
    assert not is_plain_ascii("tab\there")
    problems = art_problems("★\n" + "x" * (MAX_WIDTH + 1) + "\n3", 2, plain="a\nb")
    assert len(problems) == 4


# Welcome banner ------------------------------------------------------------

def test_welcome_banner_is_pure_ascii_and_at_most_72_columns():
    banner = welcome_banner(__version__)
    assert_fits(banner, cli_art.BANNER_MAX_LINES)
    assert "STELLAR STRUCTURE ANALYZER" in banner
    assert f"version {__version__}" in banner
    assert_fits(first_steps(more_help=True))
    assert first_steps().count(".\\stellar ") == 3


def test_parser_version_matches_package_version():
    with pytest.raises(SystemExit):
        parse("--version")


def test_no_arguments_shows_banner_and_first_steps(tty, capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert out.count("STELLAR STRUCTURE ANALYZER") == 1
    assert "\\    |    /" in out  # the star logo
    assert "1. See example stars:" in out and ".\\stellar screen mesa" in out


def test_no_arguments_piped_prints_first_steps_without_art(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "STELLAR STRUCTURE ANALYZER" not in out
    assert "1. See example stars:" in out


def test_no_art_flag_alone_prints_plain_banner_line(tty, capsys):
    assert main(["--no-art"]) == 0
    out = capsys.readouterr().out
    assert f"STELLAR STRUCTURE ANALYZER {__version__}" in out
    assert "\\    |    /" not in out


def test_guide_shows_banner_once_and_nested_command_does_not(tty, capsys, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _prompt="": "profiles")
    assert main(["guide"]) == 0
    out = capsys.readouterr().out
    assert out.count("STELLAR STRUCTURE ANALYZER") == 1
    assert "MESA snapshots" in out  # the guided `profiles` command really ran


@pytest.mark.parametrize("argv", [["help"], ["profiles"], ["help", "star"]])
def test_banner_never_appears_inside_other_commands(tty, capsys, argv):
    assert main(argv) == 0
    assert "STELLAR STRUCTURE ANALYZER" not in capsys.readouterr().out


# stellar help star ---------------------------------------------------------

def test_help_star_draws_labelled_layers_and_explains_n(tty, capsys):
    assert main(["help", "star"]) == 0
    out = capsys.readouterr().out
    for label in ("1 core: nuclear burning", "2 radiative zone", "3 convective zone", "4 surface"):
        assert label in out
    assert "polytropic index" in out and "local n" in out and "degeneracy" in out


def test_star_explanation_is_short_plain_text():
    lines = cli_art.STAR_EXPLANATION.split("\n")
    assert 4 <= len(lines) <= 6
    assert_fits(cli_art.STAR_EXPLANATION)
    text = cli_art.STAR_EXPLANATION
    for driver in ("radiation pressure", "composition gradient", "convection", "nuclear concentration", "degeneracy"):
        assert driver in text


def test_help_star_piped_keeps_explanation_but_drops_diagram(capsys):
    assert main(["help", "star"]) == 0
    out = capsys.readouterr().out
    assert "polytropic index" in out
    assert "'----------'" not in out


def test_help_all_includes_star_topic(tty, capsys):
    assert main(["help", "all"]) == 0
    out = capsys.readouterr().out
    assert "4 surface" in out and "stellar analyze guide" in out


# Anomaly gauge -------------------------------------------------------------

def _caret_column(gauge):
    return gauge.split("\n")[2].index("^")


@pytest.mark.parametrize("value, anomalous", [(0, False), (4.99, False), (5.0, False), (5.01, True), (25, True)])
def test_gauge_message_matches_the_anomaly_rule(value, anomalous):
    gauge = anomaly_gauge(value)
    assert_fits(gauge)
    assert (cli_art.ANOMALY_MESSAGE[0] in gauge) is anomalous
    assert (cli_art.NORMAL_MESSAGE in gauge) is not anomalous
    assert cli_art.CONVECTION_NOTE in gauge
    assert gauge.startswith(f"|delta_global| = {format_number(value)}")


def test_gauge_marks_position_against_the_anomaly_line():
    line_column = anomaly_gauge(0).split("\n")[1].index("|")
    caret = {value: anomaly_gauge(value).split("\n")[2] for value in (0, 4.99, 5.0, 5.01, 25)}
    assert caret[0].index("^") == 3  # first cell, right after "0 ["
    assert caret[4.99].index("^") == line_column - 1
    assert caret[5.0].index("^") == line_column and "you are here = anomaly line (5.0)" in caret[5.0]
    assert caret[5.01].rindex("^") == line_column + 1
    assert caret[25].rindex("^") == anomaly_gauge(0).split("\n")[1].index("]") - 1


def test_gauge_clamps_above_ten_with_a_marker():
    assert ">]" in anomaly_gauge(25)
    assert ">]" not in anomaly_gauge(10)
    assert ">]" not in anomaly_gauge(9.9)
    assert anomaly_gauge(-6.0).startswith("|delta_global| = 6")  # sign is ignored for the size


def test_gauge_uses_given_verdict_and_handles_nan():
    assert cli_art.NORMAL_MESSAGE in anomaly_gauge(7.0, anomalous=False)
    assert "could not be computed" in anomaly_gauge(float("nan"))


# Analyze card --------------------------------------------------------------

def test_analysis_card_snapshot_for_profile_8(profile8):
    card = analysis_card(profile8)
    assert card + "\n" == (SNAPSHOTS / "analysis_card_profile8.txt").read_text(encoding="ascii")
    assert_fits(card, CARD_MAX_LINES)


def test_analysis_card_reuses_the_displayed_numbers(profile8):
    card = analysis_card(profile8)
    assert format_number(profile8["global_fit"]["n_global"]) in card
    assert format_number(profile8["anomaly_score"]) in card
    assert format_number(profile8["input"]["mass"]) in card


def test_analyze_prints_card_and_next_step_on_a_terminal(tty, capsys):
    assert main(["analyze", "mesa", "--profile", "8"]) == 0
    out = capsys.readouterr().out
    assert "| Global n = " in out
    assert "What next? .\\stellar plot local-n --profile 8" in out


def test_analyze_json_has_no_card(tty, capsys):
    assert main(["analyze", "mesa", "--profile", "8", "--json"]) == 0
    out = capsys.readouterr().out
    assert "+-----" not in out and "What next?" not in out


def test_analyze_piped_has_no_card(capsys):
    assert main(["analyze", "mesa", "--profile", "8"]) == 0
    assert "What next?" not in capsys.readouterr().out


# Screening table -----------------------------------------------------------

RECORDS = [
    {"star_profile_id": "profile_2", "mass": 1.0, "age_gyr": 0.5, "teff_k": 5600.0, "n_global": 3.01,
     "delta_global": 0.4, "classification": "Normal"},
    {"star_profile_id": "a_very_long_profile_name_indeed", "mass": 1.0, "age_gyr": 9.0, "teff_k": 5000.0,
     "n_global": 4.5, "delta_global": -7.25, "classification": "Anomaly"},
]


def test_screen_table_marks_anomalies_and_fits():
    table = screen_table(RECORDS)
    assert_fits(table)
    rows = table.split("\n")
    assert rows[1].startswith("   profile_2")
    assert rows[2].startswith("!! a_very_long_prof...")  # only the name is trimmed
    assert "-7.25" in rows[2] and "ANOMALY" in rows[2]


def test_screen_table_never_cuts_numbers_only_the_name():
    record = {"star_profile_id": "x" * 60, "mass": 12.34567, "age_gyr": 4.551e-05, "teff_k": 12345.6,
              "n_global": 3.0, "delta_global": -1.234e-05, "classification": "Normal"}
    table = screen_table([record])
    assert_fits(table)
    for value in ("12.35", "4.551e-05", "1.235e+04", "-1.234e-05"):
        assert value in table
    assert "x" * 60 not in table and "..." in table


def test_screen_tally_counts_and_reassures_when_nothing_found():
    assert screen_tally(RECORDS) == "Checked 2 stars:  1 normal   1 anomaly candidate"
    clean = screen_tally(RECORDS[:1])
    assert clean.startswith("Checked 1 star:  1 normal   0 anomaly candidates")
    assert "No surprises" in clean and "valid result" in clean


def test_screen_window_mode_prints_table_and_falls_back_when_window_fails(tty, capsys, monkeypatch):
    def no_window(_records):
        raise RuntimeError("The desktop anomaly window requires Tkinter.")

    monkeypatch.setattr("stellar_analyzer.visualization.show_screen_window", no_window)
    assert main(["screen", "mesa", "--profile", "8"]) == 0
    out = capsys.readouterr().out
    assert "Star/profile" in out and "profile_8" in out
    assert "Checked 1 star:" in out
    assert "|delta_global| =" in out  # single-star gauge
    assert "could not open" in out


def test_screen_terminal_output_stays_pure_csv(tty, capsys):
    assert main(["screen", "mesa", "--profile", "8", "--terminal", "--format", "csv"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("star_profile_id,")
    assert "Checked" not in out and "Star/profile" not in out and "anomaly line" not in out


# Progress bar --------------------------------------------------------------

class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 0.5
        return self.now


def test_progress_bar_updates_in_place_and_finishes_with_time():
    stream = FakeStream()
    with Progress("Screening stars", 20, stream=stream, environ=CLEAN_ENV, clock=Clock(), width=100) as bar:
        for done in range(1, 21):
            bar.update(done, "star: profile8.data")
    text = stream.getvalue()
    assert "\rScreening stars  [##########..........]  10/20  star: profile8.data" in text
    assert text.endswith("\n") and "20/20  done in" in text
    assert "\n" not in text[:-1]  # one line, redrawn with \r
    assert is_plain_ascii(text.replace("\r", ""))


@pytest.mark.parametrize("stream, environ", [(FakeStream(tty=False), {}), (FakeStream(), {"STELLAR_NO_ART": "1"})])
def test_progress_bar_is_silent_off_tty_or_with_art_disabled(stream, environ):
    with Progress("Screening stars", 3, stream=stream, environ=environ) as bar:
        for done in range(1, 4):
            bar.update(done, "x")
    assert stream.getvalue() == ""


def test_progress_bar_respects_no_art_flag_and_narrow_terminals():
    stream = FakeStream()
    with Progress("Screening stars", 3, args=parse("help", "--no-art"), stream=stream, environ=CLEAN_ENV) as bar:
        bar.update(1)
    assert stream.getvalue() == ""
    narrow = FakeStream()
    with Progress("Screening stars", 3, stream=narrow, environ=CLEAN_ENV, width=30) as bar:
        bar.update(1, "star: " + "x" * 80)
    assert all(len(part) <= 29 for part in narrow.getvalue().replace("\n", "").split("\r"))


def test_progress_bar_without_total_counts_and_leaves_error_line_clean():
    stream = FakeStream()
    with pytest.raises(ValueError):
        with Progress("Preparing PINN data", stream=stream, environ=CLEAN_ENV, min_interval=0) as bar:
            bar.update(4, "model 4")
            raise ValueError("boom")
    assert "4 done  model 4" in stream.getvalue() and stream.getvalue().endswith("\n")


def test_progress_bar_goes_to_stderr_not_stdout(tty, capsys):
    assert main(["screen", "mesa", "--profile", "8", "--terminal"]) == 0
    captured = capsys.readouterr()
    assert captured.out.lstrip().startswith("[")  # stdout is still the JSON array
    assert "Screening stars" in captured.err and "1/1" in captured.err


# Error notices -------------------------------------------------------------

def test_missing_file_notice(capsys, tmp_path):
    missing = tmp_path / "nope.data"
    assert main(["analyze", "profile", str(missing)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("[ ! ] File or folder not found")
    assert str(missing) in err and ".\\stellar profiles" in err
    assert len(err.strip().split("\n")) == 3
    assert "Traceback" not in err


def test_debug_flag_shows_the_real_exception(capsys, tmp_path):
    assert main(["analyze", "profile", str(tmp_path / "nope.data"), "--debug"]) == 2
    err = capsys.readouterr().err
    assert "[ ! ] File or folder not found" in err
    assert "Traceback" in err and "FileNotFoundError" in err


def test_missing_profile_columns_notice_points_to_mist_readme(capsys, tmp_path):
    track = tmp_path / "track.eep"
    track.write_text("# MIST-like evolutionary track\nstar_age star_mass log_L log_Teff\n"
                     "1e7 1.0 -0.1 3.75\n2e7 1.0 -0.1 3.76\n", encoding="utf-8")
    assert main(["analyze", "profile", str(track)]) == 2
    err = capsys.readouterr().err
    assert "[ ! ] No radius, density or pressure columns in track.eep" in err
    assert "MIST track tables are not radial profiles" in err
    assert "data\\raw\\mist_grid\\README.md" in err


@pytest.mark.parametrize("argv_prefix", [["screen", "catalog"], ["batch"]])
def test_catalog_missing_columns_notice_lists_them(capsys, tmp_path, argv_prefix):
    catalog = tmp_path / "stars.csv"
    catalog.write_text("name,mass\nSun,1\n", encoding="utf-8")
    extra = ["--output", str(tmp_path / "out.csv")] if argv_prefix == ["batch"] else ["--terminal"]
    assert main([*argv_prefix, str(catalog), *extra]) == 2
    err = capsys.readouterr().err
    assert "[ ! ] CSV catalog" in err and "missing columns: age" in err and "teff" in err
    assert "name,mass,teff,metallicity,age" in err


@pytest.mark.parametrize("argv, suggestion", [
    (["anlyze"], ".\\stellar analyze"),
    (["plot", "densty"], ".\\stellar plot density"),
    (["help", "stra"], ".\\stellar help star"),
])
def test_unknown_command_suggests_the_closest_one(capsys, argv, suggestion):
    with pytest.raises(SystemExit) as raised:
        main(argv)
    assert raised.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("[ ! ] Unknown")
    assert f"Did you mean:  {suggestion}" in err


def test_plain_notices_with_no_art(capsys, tmp_path):
    assert main(["analyze", "profile", str(tmp_path / "nope.data"), "--no-art"]) == 2
    assert capsys.readouterr().err.startswith("Error: File or folder not found")


# Terminal plot -------------------------------------------------------------

@pytest.mark.parametrize("field", ["density", "pressure", "temperature", "local-n"])
def test_terminal_plot_fits_72x20_and_labels_axes(profile8, field):
    text = terminal_plot_text(profile8, field)
    lines = text.split("\n")
    assert max(len(line) for line in lines) <= 72
    assert len(lines) <= 20
    assert is_plain_ascii(text)
    assert "x: radius (r/R)" in text
    assert lines[2].startswith("y: ")
    assert lines[1].endswith(".")  # caption


def test_terminal_plot_local_n_draws_global_n_reference(profile8):
    text = terminal_plot_text(profile8, "local-n")
    assert "- - - - -" in text
    assert f"global n = {profile8['global_fit']['n_global']:.4g}" in text


def test_terminal_plot_cli_output_respects_width(capsys):
    assert main(["plot", "density", "--profile", "8", "--terminal", "--width", "200", "--height", "50"]) == 0
    out = capsys.readouterr().out
    assert "radius (r/R)" in out and "density, log10(g cm^-3)" in out
    assert max(len(line) for line in out.split("\n")) <= 72
    assert len(out.strip("\n").split("\n")) <= 20

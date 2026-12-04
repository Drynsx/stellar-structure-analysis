"""Beginner-friendly terminal art for the ``stellar`` CLI, and the rules for showing it.

Every piece of art lives here as a plain string constant (or a small function
returning a string), so it is easy to unit-test and to edit in one place.

Rules, enforced by the helpers below:

1. Pure ASCII (characters 32-126) by default. Unicode box-drawing or emoji only
   behind ``--fancy``, and only when stdout's encoding can encode it (Windows
   PowerShell with cp1252 cannot).
2. No art in machine output: ``--output``, ``--json``, ``--format json/csv``,
   ``screen --terminal``, commands whose stdout is always JSON, or stdout that
   is not a TTY.
3. ``--no-art`` or ``STELLAR_NO_ART=1`` turn art off. ``NO_COLOR`` turns colour
   off (see :func:`color_enabled`); it does not hide the art itself.
4. At most :data:`MAX_WIDTH` columns. A narrower terminal gets the one-line
   plain-text version instead.
5. Banners at most :data:`BANNER_MAX_LINES` lines, cards at most
   :data:`CARD_MAX_LINES`. Art should explain the result, not decorate it.

Callers normally use :func:`show` (or :func:`pick` to get the text), passing the
ASCII art and its one-line plain version together.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import time
from typing import Any, Callable, Mapping, TextIO

from stellar_analyzer.core.deviation_drivers import ANOMALY_THRESHOLD
from stellar_analyzer.ui import DRIVER_LABELS, format_number

MAX_WIDTH = 72
BANNER_MAX_LINES = 8
CARD_MAX_LINES = 12

NO_ART_ENV = "STELLAR_NO_ART"
NO_COLOR_ENV = "NO_COLOR"
_TRUTHY = frozenset({"1", "true", "yes", "on"})

MACHINE_FORMATS = frozenset({"json", "csv"})
# Commands whose stdout is always JSON (they print through cli._write_json).
JSON_ONLY_COMMANDS = frozenset({
    "uncertainty", "prepare-pinn", "dataset-info", "train-pinn",
    "predict", "validate-pinn", "validate-external",
})


def _ascii(text: Any) -> str:
    """Make user-supplied text (file names, star names) safe for an ASCII-only terminal."""

    return str(text).encode("ascii", "replace").decode("ascii")


def _fit(text: str, width: int) -> str:
    return text if len(text) <= width else text[: max(width - 3, 0)] + "..."


# --------------------------------------------------------------------------
# Welcome banner (stellar with no arguments, stellar guide)
# --------------------------------------------------------------------------

STAR_LOGO = (
    r"   +       \    |    /       +",
    r"            \   |   /",
    r"   . - - ----+--*--+---- - - .",
    r"            /   |   \ ",
    r"   +       /    |    \       +",
)
_LOGO_TEXT_COLUMN = 34


def welcome_banner(version: str) -> str:
    """Star logo with the program name, version and a one-line idea of what it does."""

    text = ("", "STELLAR STRUCTURE ANALYZER", f"version {version}", "how stars hold themselves up", "")
    return "\n".join((logo.ljust(_LOGO_TEXT_COLUMN) + words).rstrip() for logo, words in zip(STAR_LOGO, text))


def welcome_plain(version: str) -> str:
    return f"STELLAR STRUCTURE ANALYZER {version}"


FIRST_STEPS = (
    ("See example stars", r".\stellar profiles"),
    ("Analyze one star", r".\stellar analyze mesa --profile 8"),
    ("Find unusual stars", r".\stellar screen mesa"),
)
MORE_HELP = r"Stuck? .\stellar guide asks one question at a time; .\stellar --help"


def first_steps(*, more_help: bool = False) -> str:
    """Numbered beginner commands printed under the welcome banner (plain text, not art)."""

    lines = ["First steps"]
    lines += [f"  {number}. {label + ':':<22}{command}" for number, (label, command) in enumerate(FIRST_STEPS, 1)]
    if more_help:
        lines += ["", MORE_HELP]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# stellar help star
# --------------------------------------------------------------------------

STAR_DIAGRAM = "\n".join((rings.ljust(38) + legend).rstrip() for rings, legend in zip((
    r"           .----------.",
    r"       .--'  ~  ~  ~   '--.",
    r"     .'  ~  .--------.  ~  '.",
    r"    /  ~  .'    2     '.  ~  \ ",
    r"   |  ~  |   .------.   |  ~  |",
    r"   | ~ 3 |   |  1   |   |  ~  |<- 4",
    r"   |  ~  |   '------'   |  ~  |",
    r"    \  ~  '.          .'  ~  /",
    r"     '.  ~  '--------'  ~  .'",
    r"       '--.  ~  ~  ~   .--'",
    r"           '----------'",
), (
    "",
    "A star cut in half, inside out:",
    "1 core: nuclear burning (H to He)",
    "2 radiative zone: heat leaks out",
    "  as light; the gas stays put",
    "3 convective zone: hot gas rises,",
    "  cool gas sinks, like boiling",
    "4 surface: light escapes to space",
    "",
    "",
    "",
)))
STAR_DIAGRAM_PLAIN = "A star, inside out: core -> radiative zone -> convective zone -> surface"

STAR_EXPLANATION = "\n".join((
    'n, the polytropic index, says how "squeezable" the gas is: how fast',
    "pressure climbs as density climbs (small n = stiff, large n = soft).",
    "Global n = one best fit for the whole star; local n = a fit per layer.",
    "Five drivers can shift n: radiation pressure (light pushing on gas),",
    "composition gradient (helium ash in core), convection (boiling gas),",
    "nuclear concentration (small hot core), degeneracy (crowded electrons).",
))


# --------------------------------------------------------------------------
# Anomaly gauge (analyze card, single-star screen)
# --------------------------------------------------------------------------

GAUGE_MAX = 10.0
_GAUGE_HALF = 24  # cells on each side of the anomaly line
_GAUGE_LEFT = 3   # columns before the first cell: "0 ["
NORMAL_MESSAGE = "Normal: the physical drivers explain this star's structure."
ANOMALY_MESSAGE = ("Anomaly candidate: something the five drivers don't explain.", "Worth a closer look.")
CONVECTION_NOTE = "Note: big convection or surface spikes alone are NOT anomalies."


def _gauge_cell(size: float, threshold: float) -> tuple[int, bool]:
    """Column (relative to the first cell) of the "you are here" caret, and whether it clamps."""

    half = _GAUGE_HALF
    if size < threshold:
        return min(int(size / threshold * half), half - 1), False
    if size == threshold:
        return half, False
    if size > GAUGE_MAX:
        return 2 * half, True
    return half + 1 + min(int((size - threshold) / (GAUGE_MAX - threshold) * half), half - 1), False


def anomaly_gauge(delta_global: float, *, threshold: float = ANOMALY_THRESHOLD,
                  anomalous: bool | None = None, header: bool = True) -> str:
    """A 0-to-10 bar showing |delta_global| against the anomaly line.

    ``anomalous`` defaults to the pipeline rule ``|delta_global| > threshold``;
    callers with a computed status pass it so the words always match the verdict.
    """

    if not math.isfinite(delta_global):
        return "|delta_global| could not be computed for this star."
    size = abs(delta_global)
    if anomalous is None:
        anomalous = size > threshold
    half = _GAUGE_HALF
    caret, clamped = _gauge_cell(size, threshold)
    cells = ["=" if index < caret else "." for index in range(2 * half + 1)]
    cells[half] = "|"
    if clamped:
        cells[-1] = ">"
    bar = f"0 [{''.join(cells)}] {GAUGE_MAX:g}"

    marks = [" "] * (MAX_WIDTH + 20)

    def put(start: int, text: str) -> None:
        marks[start:start + len(text)] = text

    you, line = _GAUGE_LEFT + caret, _GAUGE_LEFT + half
    line_label = f"anomaly line ({threshold:.1f})"
    if caret == half:
        put(line, f"^ you are here = {line_label}")
    elif caret < half:
        put(line, f"^ {line_label}")
        if you + len("^ you are here") < line:
            put(you, "^ you are here")
        else:
            put(you - len("you are here "), "you are here ^")
    else:
        put(line - len(line_label) - 1, f"{line_label} ^")
        put(you, "^ you are here")

    lines = [f"|delta_global| = {format_number(size)}"] if header else []
    lines += [bar, "".join(marks).rstrip()]
    lines += list(ANOMALY_MESSAGE) if anomalous else [NORMAL_MESSAGE]
    lines.append(CONVECTION_NOTE)
    return "\n".join(lines)


def verdict(status: str | None) -> str:
    return "ANOMALY CANDIDATE" if status == "Anomaly" else "NORMAL"


# --------------------------------------------------------------------------
# Analyze summary card
# --------------------------------------------------------------------------

def n_meaning(n: float) -> str:
    """One plain-English line on where a global n sits between textbook stars."""

    if not isinstance(n, (int, float)) or not math.isfinite(n):
        return "could not be fitted"
    if n < 1.0:
        return "very stiff gas, hard to squeeze"
    if n < 2.0:
        return "close to a fully convective star (n = 1.5)"
    if n < 2.5:
        return "between convective (1.5) and Sun-like (3) values"
    if n <= 3.5:
        return "close to the Sun-like value (n = 3)"
    if n < 5.0:
        return "mass packed toward the center, more than the Sun"
    return "extremely centrally concentrated (n >= 5)"


def _largest_driver_key(factors: Mapping[str, Any]) -> str | None:
    finite = {key: value for key, value in factors.items()
              if isinstance(value, (int, float)) and math.isfinite(value)}
    return max(finite, key=lambda name: abs(finite[name])) if finite else None


def largest_driver(factors: Mapping[str, float]) -> tuple[str, float] | None:
    key = _largest_driver_key(factors)
    return None if key is None else (DRIVER_LABELS.get(key, key), float(factors[key]))


def boxed(lines: list[str], width: int = MAX_WIDTH) -> str:
    """Draw ``lines`` inside a ``+ - |`` box exactly ``width`` columns wide."""

    inner = width - 4
    border = "+" + "-" * (width - 2) + "+"
    body = [f"| {_fit(line, inner):<{inner}} |" for line in lines]
    return "\n".join([border, *body, border])


def analysis_card(result: Mapping[str, Any]) -> str:
    """Boxed summary of one analysis. Every number is formatted exactly as ``show_analysis`` does."""

    star = result["input"]
    fit = result["global_fit"]
    score = result["anomaly_score"]
    status = result.get("status")
    name = _ascii(star.get("name", "Stellar model"))
    facts = (f"{format_number(star['mass'])} solar masses | {format_number(star['age'])} Gyr"
             f" | {format_number(star['teff'])} K")
    lines = [f"{_fit(name, MAX_WIDTH - 7 - len(facts))} | {facts}"]
    lines.append(f"Global n = {format_number(fit['n_global'])}   {n_meaning(fit['n_global'])}")
    driver = largest_driver(result.get("deviation_factors", {}))
    if driver:
        lines.append(f"Largest driver: {driver[0]} (delta n = {format_number(driver[1])})")
    lines.append(f"delta_global = {format_number(score)}   verdict: {verdict(status)}")
    anomalous = None if status is None else status == "Anomaly"
    lines += anomaly_gauge(float(score), anomalous=anomalous, header=False).split("\n")
    return boxed(lines)


def analysis_plain(result: Mapping[str, Any]) -> str:
    return (f"{verdict(result.get('status'))}: delta_global = {format_number(result['anomaly_score'])}"
            f" (anomaly above {ANOMALY_THRESHOLD:g})")


def next_step(command: str, why: str) -> str:
    return f"What next? {command}   ({why})"


# --------------------------------------------------------------------------
# "What does this mean?" after analyze and screen (plain text, not art).
# Shown with or without art; hidden by --quiet; never part of JSON or CSV output.
# --------------------------------------------------------------------------

MEANING_TITLE = "What does this mean?"
MEANING_MAX_LINES = 3  # lines under the title
DRIVER_PLAIN = {
    "delta_n_rad": "radiation pressure (light pushing gas)",
    "delta_n_mu": "composition (helium ash in the core)",
    "delta_n_conv": "convection (boiling gas)",
    "delta_n_nuc": "nuclear concentration (small hot core)",
    "delta_n_deg": "degeneracy (crowded electrons)",
}


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _record_factors(record: Mapping[str, Any]) -> dict[str, Any]:
    return {key: record.get(key) for key in DRIVER_PLAIN}


def _star_meaning(n_global: Any, factors: Mapping[str, Any], delta_global: Any, status: str | None,
                  threshold: float) -> list[str]:
    if _finite(delta_global):
        size = format_number(abs(delta_global))
        anomalous = abs(delta_global) > threshold if status is None else status == "Anomaly"
        delta_line = (f"|delta_global| = {size} is above {threshold:.1f}: the five effects don't explain it."
                      if anomalous else
                      f"|delta_global| = {size} is below {threshold:.1f}: known physics explains this star.")
    else:
        delta_line = "|delta_global| could not be computed for this star."
    key = _largest_driver_key(factors)
    return [
        f"Global n = {format_number(n_global)}: {n_meaning(n_global)}.",
        delta_line,
        f"Biggest effect: {DRIVER_PLAIN.get(key, key)}." if key else "Biggest effect: none could be computed.",
    ]


def analysis_meaning(result: Mapping[str, Any], *, threshold: float = ANOMALY_THRESHOLD) -> str:
    """Three plain-English lines on one analysis: what n says, the verdict, the biggest driver."""

    lines = _star_meaning(result["global_fit"]["n_global"], result.get("deviation_factors", {}),
                          result["anomaly_score"], result.get("status"), threshold)
    return "\n".join([MEANING_TITLE, *(f"  {line}" for line in lines)])


def screen_meaning(records: list[Mapping[str, Any]], *, threshold: float = ANOMALY_THRESHOLD) -> str:
    """Three plain-English lines on a screening run (one star reads like an analysis)."""

    if len(records) == 1:
        record = records[0]
        lines = _star_meaning(record.get("n_global"), _record_factors(record), record.get("delta_global"),
                              record.get("classification"), threshold)
    else:
        total = len(records)
        n_values = [record["n_global"] for record in records if _finite(record.get("n_global"))]
        lines = [f"Global n goes from {format_number(min(n_values))} to {format_number(max(n_values))}"
                 " (1.5 = fully convective, 3 = Sun-like)." if n_values else "Global n could not be fitted."]
        anomalies = sum(record.get("classification") == "Anomaly" for record in records)
        lines.append(f"All {total} have |delta_global| below {threshold:.1f}: known physics explains them."
                     if anomalies == 0 else
                     f"{anomalies} of {total} have |delta_global| above {threshold:.1f}: worth a closer look (!!).")
        keys = [_largest_driver_key(_record_factors(record)) for record in records]
        counted = [key for key in keys if key]
        if counted:
            top = max(DRIVER_PLAIN, key=counted.count)
            lines.append(f"Biggest effect in {counted.count(top)} of {total}: {DRIVER_PLAIN[top]}.")
        else:
            lines.append("Biggest effect: none could be computed.")
    return "\n".join([MEANING_TITLE, *(f"  {_ascii(line)}" for line in lines)])


# --------------------------------------------------------------------------
# Screening results table
# --------------------------------------------------------------------------

_TABLE_COLUMNS = (  # (header, record key); the first column is the only one ever shortened
    ("Star/profile", "star_profile_id"),
    ("Mass", "mass"),
    ("Age Gyr", "age_gyr"),
    ("Teff K", "teff_k"),
    ("Global n", "n_global"),
    ("delta_global", "delta_global"),
    ("Verdict", "classification"),
)
NO_SURPRISES = ("No surprises: every star's structure is explained by known physics.\n"
                "That is a valid result.")


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, (int, float)):
        return format_number(value)
    return _ascii(value)


def screen_table(records: list[Mapping[str, Any]]) -> str:
    """Compact results table; anomaly rows start with ``!!`` so they stand out without colour.

    Numbers are never shortened (a cut "4.55..." would hide an exponent); columns
    size to their content and only the star/profile name is trimmed to fit 72 columns.
    """

    marks, rows = [], []
    for record in records:
        anomalous = record.get("classification") == "Anomaly"
        cells = [_cell(record.get(key)) for _, key in _TABLE_COLUMNS[:-1]]
        rows.append(cells + ["ANOMALY" if anomalous else "normal"])
        marks.append("!!" if anomalous else "  ")
    headers = [header for header, _ in _TABLE_COLUMNS]
    widths = [max([len(headers[index])] + [len(row[index]) for row in rows]) for index in range(len(headers))]
    room = MAX_WIDTH - 3 - sum(widths[1:]) - (len(widths) - 1)
    widths[0] = max(8, min(widths[0], room))

    def line(mark: str, cells: list[str]) -> str:
        cells = [_fit(cells[0], widths[0])] + cells[1:]
        return (mark + " " + " ".join(cell.ljust(width) for cell, width in zip(cells, widths))).rstrip()

    return "\n".join([line("  ", headers)] + [line(mark, cells) for mark, cells in zip(marks, rows)])


def screen_tally(records: list[Mapping[str, Any]]) -> str:
    total = len(records)
    anomalies = sum(record.get("classification") == "Anomaly" for record in records)
    stars = "star" if total == 1 else "stars"
    candidates = "candidate" if anomalies == 1 else "candidates"
    text = f"Checked {total} {stars}:  {total - anomalies} normal   {anomalies} anomaly {candidates}"
    return text + ("\n" + NO_SURPRISES if anomalies == 0 else "")


# --------------------------------------------------------------------------
# Error notices (stderr)
# --------------------------------------------------------------------------

def error_notice(title: str, problem: str, fix: str, *, plain: bool = False) -> str:
    """Three-line notice: what happened, why in plain English, and what to type."""

    head = "Error:" if plain else "[ ! ]"
    pad = " " * (len(head) + 1)
    return f"{head} {_ascii(title)}\n{pad}{_ascii(problem)}\n{pad}{_ascii(fix)}"


# --------------------------------------------------------------------------
# Progress bar (stderr)
# --------------------------------------------------------------------------

class Progress:
    """A ``\\r``-updated ASCII progress bar on stderr, so stdout stays clean.

    Silent (prints nothing) unless stderr is a TTY and art is not disabled.
    Use as a context manager; ``update`` is cheap to call every iteration.
    """

    BAR = 20

    def __init__(self, label: str, total: int | None = None, *, args: Any = None,
                 stream: TextIO | None = None, environ: Mapping[str, str] | None = None,
                 clock: Callable[[], float] = time.monotonic, width: int | None = None,
                 min_interval: float = 0.1):
        self.label = label
        self.total = total
        self.stream = sys.stderr if stream is None else stream
        self.enabled = _is_tty(self.stream) and not art_disabled_by_user(args, environ=environ)
        self.clock = clock
        self.width = width
        self.min_interval = min_interval
        self.done = 0
        self._start = clock()
        self._last_draw: float | None = None
        self._drawn = 0

    def _line(self, item: str, finished: bool = False) -> str:
        if self.total:
            filled = min(self.BAR, int(self.BAR * self.done / self.total))
            parts = [self.label, f"[{'#' * filled}{'.' * (self.BAR - filled)}]", f"{self.done}/{self.total}"]
        else:
            parts = [self.label, f"{self.done} done"]
        parts.append(f"done in {self.clock() - self._start:.1f}s" if finished else _ascii(item))
        width = (terminal_width() if self.width is None else self.width) - 1
        return _fit("  ".join(part for part in parts if part), min(width, MAX_WIDTH))

    def _draw(self, line: str, end: str = "") -> None:
        self.stream.write("\r" + line.ljust(self._drawn) + end)
        self.stream.flush()
        self._drawn = len(line)

    def update(self, done: int, item: str = "", total: int | None = None) -> None:
        if total is not None:
            self.total = total
        self.done = done
        if not self.enabled:
            return
        now = self.clock()
        last = self.total is not None and done >= self.total
        if not last and self._last_draw is not None and now - self._last_draw < self.min_interval:
            return
        self._last_draw = now
        self._draw(self._line(item))

    def callback(self, done: int, total: int | None, item: str = "") -> None:
        """Adapter for core functions that report ``(done, total, item)``."""

        self.update(done, item, total)

    def finish(self) -> None:
        if self.enabled:
            self._draw(self._line("", finished=True), end="\n")
            self.enabled = False

    def __enter__(self) -> "Progress":
        return self

    def __exit__(self, exc_type, *_exc) -> None:
        if exc_type is None:
            self.finish()
        elif self.enabled and self._drawn:
            self.stream.write("\n")  # keep the error message off the bar's line
            self.stream.flush()


# --------------------------------------------------------------------------
# Registry: every multi-line art piece, checked by tests/test_cli_art.py.
# name -> (ascii art, one-line plain version, max lines). Versioned art uses a
# deliberately wide sample version so the width check covers real versions.
# --------------------------------------------------------------------------

_SAMPLE_VERSION = "10.10.10"
ART_PIECES: dict[str, tuple[str, str, int]] = {
    "welcome": (welcome_banner(_SAMPLE_VERSION), welcome_plain(_SAMPLE_VERSION), BANNER_MAX_LINES),
    "star_diagram": (STAR_DIAGRAM, STAR_DIAGRAM_PLAIN, CARD_MAX_LINES),
}


# --------------------------------------------------------------------------
# CLI flags
# --------------------------------------------------------------------------

GLOBAL_FLAGS = (
    ("--no-art", "no_art", f"hide ASCII art (or set {NO_ART_ENV}=1)"),
    ("--fancy", "fancy", "allow Unicode box-drawing in art (needs a UTF-8 terminal)"),
    ("--debug", "debug", "show the full Python error behind a friendly error message"),
)


def add_global_flags(parser: argparse.ArgumentParser) -> None:
    """Add ``--no-art``, ``--fancy`` and ``--debug`` to ``parser`` and every nested subcommand.

    The flags work before or after the subcommand (``stellar --no-art plot ...``
    and ``stellar plot ... --no-art``). Subcommand copies default to SUPPRESS so
    they never reset a flag already given at the top level.
    """

    _add_global_flags(parser, default=False)


def _add_global_flags(parser: argparse.ArgumentParser, default: Any) -> None:
    for flag, dest, help_text in GLOBAL_FLAGS:
        parser.add_argument(flag, dest=dest, action="store_true", default=default, help=help_text)
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for subparser in action.choices.values():
                _add_global_flags(subparser, default=argparse.SUPPRESS)


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------

def _flag(args: Any, name: str) -> bool:
    return bool(getattr(args, name, False))


def _is_tty(stream: Any) -> bool:
    isatty = getattr(stream, "isatty", None)
    if isatty is None:
        return False
    try:
        return bool(isatty())
    except (ValueError, OSError):  # closed or detached stream
        return False


def wants_machine_output(args: Any) -> bool:
    """True when the command writes data for programs, not people (rule 2)."""

    if args is None:
        return False
    if getattr(args, "output", None) or getattr(args, "output_path", None):
        return True
    if _flag(args, "json"):
        return True
    if getattr(args, "format", None) in MACHINE_FORMATS:
        return True
    command = getattr(args, "command", None)
    if command == "screen" and _flag(args, "terminal"):  # screen --terminal prints the JSON/CSV array
        return True
    return command in JSON_ONLY_COMMANDS


def art_suppressed(args: Any, *, stream: TextIO | None = None) -> bool:
    """True when nothing decorative may be printed, not even the plain line (rule 2)."""

    stream = sys.stdout if stream is None else stream
    return wants_machine_output(args) or not _is_tty(stream)


def art_disabled_by_user(args: Any, *, environ: Mapping[str, str] | None = None) -> bool:
    """True for ``--no-art`` or ``STELLAR_NO_ART=1`` (rule 3)."""

    env = os.environ if environ is None else environ
    return _flag(args, "no_art") or env.get(NO_ART_ENV, "").strip().lower() in _TRUTHY


def terminal_width() -> int:
    return shutil.get_terminal_size(fallback=(80, 24)).columns


def art_enabled(
    args: Any,
    *,
    stream: TextIO | None = None,
    environ: Mapping[str, str] | None = None,
    width: int | None = None,
) -> bool:
    """Whether multi-line art may be printed: applies rules 2-4.

    ``args`` is the parsed argparse namespace (``None`` is allowed, e.g. before
    parsing). ``stream``, ``environ`` and ``width`` default to ``sys.stdout``,
    ``os.environ`` and the real terminal width; tests pass their own.
    """

    if art_suppressed(args, stream=stream):
        return False
    if art_disabled_by_user(args, environ=environ):
        return False
    columns = terminal_width() if width is None else width
    return columns >= MAX_WIDTH


def color_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """False when ``NO_COLOR`` is set to any non-empty value (https://no-color.org)."""

    env = os.environ if environ is None else environ
    return not env.get(NO_COLOR_ENV, "")


def can_encode(text: str, stream: TextIO | None = None) -> bool:
    """Whether ``stream`` (default stdout) can write ``text`` without a UnicodeEncodeError."""

    stream = sys.stdout if stream is None else stream
    encoding = getattr(stream, "encoding", None) or "ascii"
    try:
        text.encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return False
    return True


def pick(
    args: Any,
    art: str,
    plain: str,
    *,
    fancy: str | None = None,
    stream: TextIO | None = None,
    environ: Mapping[str, str] | None = None,
    width: int | None = None,
) -> str:
    """Choose what to print: ``""`` (machine output or no TTY), ``plain`` (``--no-art``
    or a narrow terminal), ``fancy`` (``--fancy`` and the stream can encode it), else ``art``."""

    stream = sys.stdout if stream is None else stream
    if art_suppressed(args, stream=stream):
        return ""
    if not art_enabled(args, stream=stream, environ=environ, width=width):
        return plain
    if fancy and _flag(args, "fancy") and can_encode(fancy, stream):
        return fancy
    return art


def show(args: Any, art: str, plain: str, *, fancy: str | None = None,
         stream: TextIO | None = None, environ: Mapping[str, str] | None = None,
         width: int | None = None) -> bool:
    """Print the result of :func:`pick`; return whether anything was printed.

    Uses plain ``print`` rather than the rich console so square brackets in art
    are never read as rich markup.
    """

    stream = sys.stdout if stream is None else stream
    text = pick(args, art, plain, fancy=fancy, stream=stream, environ=environ, width=width)
    if text:
        print(text, file=stream)
    return bool(text)


# --------------------------------------------------------------------------
# Validators (used by the tests; handy when adding new art)
# --------------------------------------------------------------------------

def is_plain_ascii(text: str) -> bool:
    """True when every character is printable ASCII (32-126) or a newline."""

    return all(char == "\n" or 32 <= ord(char) <= 126 for char in text)


def art_problems(art: str, max_lines: int, *, plain: str | None = None) -> list[str]:
    """List every rule a piece of ASCII art breaks; empty means it is fine."""

    problems = []
    lines = art.split("\n")
    if not is_plain_ascii(art):
        problems.append("contains characters outside printable ASCII 32-126")
    if len(lines) > max_lines:
        problems.append(f"{len(lines)} lines, limit is {max_lines}")
    for number, line in enumerate(lines, start=1):
        if len(line) > MAX_WIDTH:
            problems.append(f"line {number} is {len(line)} columns, limit is {MAX_WIDTH}")
    if plain is not None:
        if "\n" in plain or not plain.strip():
            problems.append("plain version must be exactly one non-empty line")
        if not is_plain_ascii(plain):
            problems.append("plain version contains characters outside printable ASCII")
    return problems

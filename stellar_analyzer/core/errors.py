"""Input errors the CLI can explain to beginners.

Both subclass ValueError, so existing ``except ValueError`` handlers and exit
codes are unchanged; they only carry enough detail for a friendlier message.
"""

from __future__ import annotations

from pathlib import Path


class MissingProfileColumnsError(ValueError):
    """A file was read as a radial profile but has no radius/density/pressure columns."""

    def __init__(self, message: str, path: str | Path):
        super().__init__(message)
        self.path = str(path)


class MissingColumnsError(ValueError):
    """A CSV catalog lacks required columns."""

    def __init__(self, message: str, missing: list[str] | set[str], path: str | Path | None = None,
                 required: list[str] | None = None):
        super().__init__(message)
        self.missing = sorted(missing)
        self.path = None if path is None else str(path)
        self.required = list(required) if required is not None else None

"""Preprocess stellar profiles into a validated 500-point CGS grid."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:  # SciPy is preferred, but the package can still run smoke checks without it.
    from scipy.interpolate import CubicSpline, interp1d
except Exception:  # pragma: no cover - exercised only in minimal/broken environments.
    CubicSpline = None
    interp1d = None

from stellar_analyzer.core.constants import G_CGS, M_SUN_CGS, R_SUN_CGS
from stellar_analyzer.core.data_loader import StellarModel


HYDROSTATIC_MEDIAN_TOLERANCE = 0.05
HYDROSTATIC_P95_TOLERANCE = 0.25


@dataclass
class PreprocessResult:
    """Resampled profile plus hydrostatic checks.

    ``hydrostatic_*`` describe the input model on its own (native) radial grid.
    ``regrid_hydrostatic_*`` apply the same test to the resampled grid, so a
    failure there means the resampling, not the stellar model, broke balance.
    """

    profile: dict[str, np.ndarray]
    hydrostatic_ok: bool
    hydrostatic_max_relative_error: float
    issues: list[str] = field(default_factory=list)
    hydrostatic_median_relative_error: float = float("nan")
    regrid_hydrostatic_ok: bool | None = None
    regrid_hydrostatic_median_relative_error: float = float("nan")
    regrid_hydrostatic_max_relative_error: float = float("nan")


def _as_profile_dict(model_or_profile: StellarModel | dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if isinstance(model_or_profile, StellarModel):
        return dict(model_or_profile.arrays), dict(model_or_profile.metadata)
    arrays = {key: np.asarray(value, dtype=float) for key, value in model_or_profile.items() if np.ndim(value) > 0}
    metadata = {key: value for key, value in model_or_profile.items() if np.ndim(value) == 0}
    return arrays, metadata


def _radius_scale(metadata: dict[str, Any]) -> float:
    for key in ("radius_cm", "stellar_radius_cm", "r_star_cm"):
        if key in metadata and float(metadata[key]) > 0:
            return float(metadata[key])
    for key in ("radius_rsun", "stellar_radius_rsun", "r_star_rsun"):
        if key in metadata and float(metadata[key]) > 0:
            return float(metadata[key]) * R_SUN_CGS
    return R_SUN_CGS


def _mass_scale(metadata: dict[str, Any]) -> float:
    for key in ("mass_g", "mass_cgs", "stellar_mass_g"):
        if key in metadata and float(metadata[key]) > 0:
            return float(metadata[key])
    for key in ("mass_msun", "stellar_mass_msun", "mass"):
        if key in metadata and float(metadata[key]) > 0 and float(metadata[key]) < 300:
            return float(metadata[key]) * M_SUN_CGS
    return M_SUN_CGS


def convert_to_cgs(profile: dict[str, np.ndarray], metadata: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    """Convert common profile fields to CGS units using conservative heuristics."""

    metadata = metadata or {}
    converted = {key: np.asarray(value, dtype=float).copy() for key, value in profile.items()}

    radius = converted.get("radius")
    radius_fraction = converted.get("radius_fraction")
    scale = _radius_scale(metadata)

    if radius is None and radius_fraction is not None:
        radius = radius_fraction * scale
    elif radius is not None:
        max_radius = float(np.nanmax(np.abs(radius)))
        if str(metadata.get("radius_unit", "")).lower() in {"rsun", "r_sun", "solar"}:
            radius = radius * R_SUN_CGS
        elif max_radius <= 2.5:
            radius_fraction = radius / max(max_radius, 1e-30)
            radius = radius_fraction * scale
        elif max_radius < 1e6:
            radius = radius * R_SUN_CGS
    else:
        raise ValueError("Profile must contain radius or radius_fraction")

    converted["radius"] = radius
    converted["radius_fraction"] = radius / max(float(np.nanmax(radius)), 1e-30)

    mass = converted.get("mass_enclosed")
    if mass is not None:
        max_mass = float(np.nanmax(np.abs(mass)))
        if str(metadata.get("mass_enclosed_unit", "")).lower() in {"msun", "m_sun", "solar"}:
            converted["mass_enclosed"] = mass * M_SUN_CGS
        elif max_mass <= 2.5:
            converted["mass_enclosed"] = mass * _mass_scale(metadata)
        elif max_mass < 1e10:
            converted["mass_enclosed"] = mass * M_SUN_CGS

    return converted


def _sort_and_deduplicate(profile: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    radius = np.asarray(profile["radius"], dtype=float)
    mask = np.isfinite(radius)
    for value in profile.values():
        if len(value) == len(radius):
            mask &= np.isfinite(value)

    order = np.argsort(radius[mask])
    unique_radius, unique_idx = np.unique(radius[mask][order], return_index=True)
    sorted_indices = np.flatnonzero(mask)[order][unique_idx]

    cleaned: dict[str, np.ndarray] = {}
    for key, value in profile.items():
        arr = np.asarray(value, dtype=float)
        if len(arr) == len(radius):
            cleaned[key] = arr[sorted_indices]
        else:
            cleaned[key] = arr
    cleaned["radius"] = unique_radius
    return cleaned


def _resample_array(x_old: np.ndarray, y_old: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    if CubicSpline is not None and len(x_old) >= 4:
        try:
            return CubicSpline(x_old, y_old, extrapolate=True)(x_new)
        except Exception:
            pass
    if interp1d is not None:
        return interp1d(x_old, y_old, kind="linear", fill_value="extrapolate", bounds_error=False)(x_new)
    return np.interp(x_new, x_old, y_old)


def _integrate_mass(radius: np.ndarray, rho: np.ndarray) -> np.ndarray:
    shell_integrand = 4.0 * np.pi * radius**2 * rho
    mass = np.zeros_like(radius)
    dr = np.diff(radius)
    mass[1:] = np.cumsum(0.5 * (shell_integrand[1:] + shell_integrand[:-1]) * dr)
    return np.maximum.accumulate(mass)


def hydrostatic_pressure_residual(profile: dict[str, np.ndarray], max_radius_fraction: float = 0.98) -> dict[str, float]:
    """Relative error of the pressure implied by hydrostatic equilibrium.

    Integrates dP/dr = -G m rho / r^2 inward from the outermost point
    (trapezoid rule on the profile's own grid) and compares the result with
    the tabulated pressure, |P_int - P| / P, for r/R <= ``max_radius_fraction``.
    The integral form is used instead of a pointwise finite-difference dP/dr
    because pointwise differences are dominated by discretisation noise at
    sharp composition and convective boundaries, and by the offset between
    MESA's cell-centre (P, rho) and cell-face (m, r) quantities.
    """

    radius = np.asarray(profile["radius"], dtype=float)
    pressure = np.asarray(profile["pressure"], dtype=float)
    rho = np.asarray(profile["rho"], dtype=float)
    mass = np.asarray(profile.get("mass_enclosed", _integrate_mass(radius, rho)), dtype=float)
    if radius.size < 5:
        return {"median": float("inf"), "p95": float("inf"), "max": float("inf"), "central": float("inf")}

    gravity = G_CGS * mass * rho / np.maximum(radius**2, 1e-30)
    segment = 0.5 * (gravity[1:] + gravity[:-1]) * np.diff(radius)
    integrated = pressure[-1] + np.concatenate([np.cumsum(segment[::-1])[::-1], [0.0]])
    relative = np.abs(integrated - pressure) / np.maximum(np.abs(pressure), 1e-300)
    fraction = radius / max(float(np.nanmax(radius)), 1e-30)
    mask = (fraction <= max_radius_fraction) & np.isfinite(relative)
    if not mask.any():
        return {"median": float("inf"), "p95": float("inf"), "max": float("inf"), "central": float("inf")}
    values = relative[mask]
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95.0)),
        "max": float(np.max(values)),
        "central": float(relative[0]),
    }


def check_hydrostatic_equilibrium(profile: dict[str, np.ndarray]) -> tuple[bool, float]:
    """Pass if the integrated-pressure residual is small in bulk and nowhere large.

    Returns ``(ok, max_relative_error)``; ok requires median <= 5% and
    95th percentile <= 25% of |P_int - P| / P (see :func:`hydrostatic_pressure_residual`).
    """

    residual = hydrostatic_pressure_residual(profile)
    ok = residual["median"] <= HYDROSTATIC_MEDIAN_TOLERANCE and residual["p95"] <= HYDROSTATIC_P95_TOLERANCE
    return bool(ok), residual["max"]


def preprocess_profile(model_or_profile: StellarModel | dict[str, Any], n_points: int = 500) -> PreprocessResult:
    """Convert, validate, and resample a profile to exactly ``n_points`` samples."""

    issues: list[str] = []
    arrays, metadata = _as_profile_dict(model_or_profile)
    profile = convert_to_cgs(arrays, metadata)
    profile = _sort_and_deduplicate(profile)

    radius = profile["radius"]
    if len(radius) < 5:
        raise ValueError("At least five radial samples are required for preprocessing")
    if np.any(np.diff(radius) <= 0):
        raise ValueError("Radius grid must be strictly increasing after cleanup")

    for name in ("rho", "pressure", "temperature"):
        if name in profile and np.any(np.asarray(profile[name]) <= 0):
            raise ValueError(f"{name} must be strictly positive")

    radius_new = np.linspace(radius[0], radius[-1], n_points)
    resampled: dict[str, np.ndarray] = {"radius": radius_new}
    for key, value in profile.items():
        arr = np.asarray(value, dtype=float)
        if len(arr) == len(radius):
            resampled[key] = _resample_array(radius, arr, radius_new)

    resampled["radius_fraction"] = radius_new / max(radius_new[-1], 1e-30)

    for name in ("rho", "pressure", "temperature"):
        if name in resampled:
            floor = 1e-99 if name != "temperature" else 1.0
            resampled[name] = np.clip(resampled[name], floor, None)

    if "mass_enclosed" not in resampled and "rho" in resampled:
        resampled["mass_enclosed"] = _integrate_mass(resampled["radius"], resampled["rho"])

    hydrostatic_ok = False
    native = {"median": float("inf"), "max": float("inf")}
    regrid = {"median": float("nan"), "max": float("nan")}
    regrid_ok = None
    if {"rho", "pressure"}.issubset(profile):
        # Judge the input model on its own grid; the resampled grid is checked
        # separately so regridding damage is not mistaken for model physics.
        native = hydrostatic_pressure_residual(profile)
        hydrostatic_ok = (native["median"] <= HYDROSTATIC_MEDIAN_TOLERANCE
                          and native["p95"] <= HYDROSTATIC_P95_TOLERANCE)
        if not hydrostatic_ok:
            issues.append("Hydrostatic-equilibrium residual is elevated across the stellar interior")
        regrid = hydrostatic_pressure_residual(resampled)
        regrid_ok = bool(regrid["median"] <= HYDROSTATIC_MEDIAN_TOLERANCE
                         and regrid["p95"] <= HYDROSTATIC_P95_TOLERANCE)
        if hydrostatic_ok and not regrid_ok:
            issues.append(
                f"The {n_points}-point uniform radial grid does not preserve hydrostatic balance "
                "(steep core gradients are under-resolved)"
            )

    return PreprocessResult(
        profile=resampled,
        hydrostatic_ok=bool(hydrostatic_ok),
        hydrostatic_max_relative_error=float(native["max"]),
        issues=issues,
        hydrostatic_median_relative_error=float(native["median"]),
        regrid_hydrostatic_ok=regrid_ok,
        regrid_hydrostatic_median_relative_error=float(regrid["median"]),
        regrid_hydrostatic_max_relative_error=float(regrid["max"]),
    )

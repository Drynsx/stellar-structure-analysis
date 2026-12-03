"""Piecewise zonal polytropic fits."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    from scipy.optimize import minimize
except Exception:  # pragma: no cover - minimal/broken local environments.
    minimize = None
try:
    from scipy.stats import f as f_distribution
except Exception:  # pragma: no cover - minimal/broken local environments.
    f_distribution = None


@dataclass
class PiecewiseFitResult:
    n_core: float
    n_rad: float
    n_conv: float
    chi2_piecewise: float
    continuity_errors: dict[str, float] = field(default_factory=dict)
    beats_global: bool | None = None
    success: bool = True
    message: str = ""
    # Like-for-like comparison on the same ln P - ln rho residuals and weights:
    # a single polytrope P = K rho^gamma (2 free parameters) against the
    # continuous three-zone fit (6 parameters - 2 continuity constraints = 4).
    # The models are nested, so an F-test applies.
    chi2_single_polytrope: float = float("nan")
    n_single_polytrope: float = float("nan")
    f_statistic: float = float("nan")
    f_test_p_value: float = float("nan")

    def __iter__(self):
        yield self.n_core
        yield self.n_rad
        yield self.n_conv
        yield self.chi2_piecewise


def _labels(radius_fraction: np.ndarray, grad_ad: np.ndarray, grad_rad: np.ndarray) -> np.ndarray:
    """Assign the Chapter 3 radial zones, confirming convection in the envelope."""
    labels = np.full(radius_fraction.shape, 1, dtype=int)
    labels[radius_fraction < 0.25] = 0
    labels[radius_fraction >= 0.70] = 2
    labels[(radius_fraction >= 0.70) & (grad_rad > grad_ad)] = 2
    return labels


def _n_from_gamma(gamma: float) -> float:
    if abs(gamma - 1.0) < 1e-10:
        return float("inf")
    return float(1.0 / (gamma - 1.0))


def fit_piecewise(
    r_array: np.ndarray,
    rho_array: np.ndarray,
    P_array: np.ndarray,
    grad_ad: np.ndarray,
    grad_rad: np.ndarray,
    global_chi2: float | None = None,
) -> PiecewiseFitResult:
    """Fit zonal polytropes subject to exact pressure-continuity constraints."""

    radius = np.asarray(r_array, dtype=float)
    rho = np.clip(np.asarray(rho_array, dtype=float), 1e-300, None)
    pressure = np.clip(np.asarray(P_array, dtype=float), 1e-300, None)
    grad_ad = np.asarray(grad_ad, dtype=float)
    grad_rad = np.asarray(grad_rad, dtype=float)

    if not (len(radius) == len(rho) == len(pressure) == len(grad_ad) == len(grad_rad)):
        raise ValueError("All piecewise-fit arrays must have the same length")
    if len(radius) < 12:
        raise ValueError("Piecewise fitting requires at least 12 radial samples")

    order = np.argsort(radius)
    radius = radius[order]
    rho = rho[order]
    pressure = pressure[order]
    grad_ad = grad_ad[order]
    grad_rad = grad_rad[order]
    rfrac = radius / max(float(np.nanmax(radius)), 1e-30)

    labels = _labels(rfrac, grad_ad, grad_rad)
    log_rho = np.log(rho)
    log_p = np.log(pressure)
    sigma = np.maximum(0.03 * np.abs(log_p), 1e-3)

    zone_masks = [labels == idx for idx in range(3)]
    for idx, mask in enumerate(zone_masks):
        if mask.sum() < 3:
            raise ValueError(f"Piecewise zone {idx} requires at least three samples")

    def residual(params: np.ndarray) -> np.ndarray:
        gammas = params[:3]
        log_ks = params[3:]
        pieces: list[np.ndarray] = []
        for idx, mask in enumerate(zone_masks):
            if mask.sum() == 0:
                pieces.append(np.array([0.0]))
                continue
            pred = log_ks[idx] + gammas[idx] * log_rho[mask]
            pieces.append((log_p[mask] - pred) / sigma[mask])

        return np.concatenate(pieces)

    def continuity(params: np.ndarray) -> np.ndarray:
        values = []
        for boundary, pair in ((0.25, (0, 1)), (0.70, (1, 2))):
            boundary_log_rho = float(np.interp(boundary, rfrac, log_rho))
            left = params[3 + pair[0]] + params[pair[0]] * boundary_log_rho
            right = params[3 + pair[1]] + params[pair[1]] * boundary_log_rho
            values.append(left - right)
        return np.asarray(values)

    initial_gamma = np.array([5.0 / 3.0, 4.0 / 3.0, 5.0 / 3.0])
    initial_log_k = np.array([
        float(np.nanmedian(log_p[mask] - initial_gamma[idx] * log_rho[mask])) if mask.any() else 0.0
        for idx, mask in enumerate(zone_masks)
    ])
    for boundary, left, right in ((0.25, 0, 1), (0.70, 1, 2)):
        boundary_log_rho = float(np.interp(boundary, rfrac, log_rho))
        initial_log_k[right] = initial_log_k[left] + (initial_gamma[left] - initial_gamma[right]) * boundary_log_rho
    x0 = np.concatenate([initial_gamma, initial_log_k])
    if minimize is None:
        raise ImportError("SciPy is required for equality-constrained piecewise fitting")
    result = minimize(
        lambda params: float(np.sum(residual(params) ** 2)),
        x0,
        method="SLSQP",
        constraints={"type": "eq", "fun": continuity},
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    x_fit = np.asarray(result.x)
    constraint_error = float(np.max(np.abs(continuity(x_fit))))
    # SLSQP status 9 = iteration limit. With ftol=1e-12 some late-evolution
    # profiles stop there while the continuity constraint is already met; keep
    # that fit but report success=False so callers can flag it.
    iteration_limit_only = getattr(result, "status", None) == 9 and np.all(np.isfinite(x_fit))
    if (not result.success and not iteration_limit_only) or constraint_error > 1e-8:
        raise RuntimeError(f"Piecewise constrained fit failed: {result.message}; continuity error={constraint_error:.3e}")

    gammas = x_fit[:3]
    chi2 = float(np.sum(residual(x_fit) ** 2) / max(len(radius) - 6, 1))

    weights = 1.0 / sigma
    design = np.column_stack([np.ones_like(log_rho), log_rho]) * weights[:, None]
    single, *_ = np.linalg.lstsq(design, log_p * weights, rcond=None)
    rss_single = float(np.sum(((log_p - single[0] - single[1] * log_rho) / sigma) ** 2))
    rss_piecewise = float(np.sum(residual(x_fit) ** 2))
    n_samples = len(radius)
    p_single, p_piecewise = 2, 4
    dof = max(n_samples - p_piecewise, 1)
    if rss_piecewise > 0:
        f_stat = ((rss_single - rss_piecewise) / (p_piecewise - p_single)) / (rss_piecewise / dof)
    else:
        f_stat = float("inf")
    p_value = float(f_distribution.sf(f_stat, p_piecewise - p_single, dof)) if f_distribution is not None else float("nan")
    errors = {}
    for boundary, name, pair in ((0.25, "core_rad", (0, 1)), (0.70, "rad_conv", (1, 2))):
        boundary_log_rho = float(np.interp(boundary, rfrac, log_rho))
        left = x_fit[3 + pair[0]] + x_fit[pair[0]] * boundary_log_rho
        right = x_fit[3 + pair[1]] + x_fit[pair[1]] * boundary_log_rho
        scale = max(abs(float(np.exp(left))), abs(float(np.exp(right))), 1e-300)
        errors[name] = float(abs(np.exp(left) - np.exp(right)) / scale)

    return PiecewiseFitResult(
        n_core=_n_from_gamma(float(gammas[0])),
        n_rad=_n_from_gamma(float(gammas[1])),
        n_conv=_n_from_gamma(float(gammas[2])),
        chi2_piecewise=chi2,
        continuity_errors=errors,
        beats_global=None if global_chi2 is None else bool(chi2 < global_chi2),
        success=bool(result.success),
        message=str(result.message),
        chi2_single_polytrope=rss_single / max(n_samples - p_single, 1),
        n_single_polytrope=_n_from_gamma(float(single[1])),
        f_statistic=float(f_stat),
        f_test_p_value=p_value,
    )

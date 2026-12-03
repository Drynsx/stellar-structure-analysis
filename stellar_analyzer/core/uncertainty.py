"""Bootstrap and propagated uncertainty calculations."""

from __future__ import annotations

from typing import Callable

import numpy as np

from stellar_analyzer.core.deviation_drivers import (
    calculate_delta_n_conv,
    calculate_delta_n_deg,
    calculate_delta_n_nuc,
    calculate_delta_n_rad,
)
from stellar_analyzer.core.global_fit import fit_global_polytrope
from stellar_analyzer.core.local_fit import calculate_local_n_with_diagnostics


def bootstrap_global_n(
    r_array: np.ndarray,
    rho_array: np.ndarray,
    Teff: float,
    n_bootstrap: int = 1000,
    random_state: int | None = None,
    progress=None,
) -> dict[str, np.ndarray | float | int]:
    """Bootstrap ``n_global`` by resampling radial-density pairs.

    ``progress``, if given, is called as ``progress(done, total, item)`` after each resample.
    """

    radius = np.asarray(r_array, dtype=float)
    rho = np.asarray(rho_array, dtype=float)
    if len(radius) != len(rho):
        raise ValueError("r_array and rho_array must have the same length")
    if len(radius) < 8:
        raise ValueError("Bootstrap requires at least eight radial-density pairs")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")

    rng = np.random.default_rng(random_state)
    samples: list[float] = []
    for done in range(1, n_bootstrap + 1):
        idx = rng.integers(0, len(radius), len(radius))
        order = np.argsort(radius[idx])
        try:
            fit = fit_global_polytrope(radius[idx][order], rho[idx][order], Teff)
            if np.isfinite(fit.n_global):
                samples.append(float(fit.n_global))
        except Exception:
            pass
        if progress is not None:
            progress(done, n_bootstrap, f"{len(samples)} good fits")

    sample_arr = np.asarray(samples, dtype=float)
    if sample_arr.size == 0:
        return {
            "requested_resamples": n_bootstrap, "n_success": 0, "success_rate": 0.0,
            "valid": False, "seed": random_state, "sigma_n": float("nan"),
            "mean_n": float("nan"), "confidence_interval_95": [float("nan"), float("nan")],
            "samples": sample_arr,
        }
    success_rate = float(sample_arr.size / n_bootstrap)
    return {
        "requested_resamples": n_bootstrap,
        "sigma_n": float(np.nanstd(sample_arr, ddof=1)) if sample_arr.size > 1 else 0.0,
        "mean_n": float(np.nanmean(sample_arr)),
        "n_success": int(sample_arr.size),
        "success_rate": success_rate,
        "valid": bool(success_rate >= 0.90),
        "seed": random_state,
        "confidence_interval_95": np.nanpercentile(sample_arr, [2.5, 97.5]).tolist(),
        "samples": sample_arr,
    }


def propagate_delta_n_rad_error(
    beta: float,
    T: float,
    rho: float,
    sigma_beta: float,
    sigma_T: float,
    sigma_rho: float,
) -> dict[str, float]:
    """Propagate beta, temperature, and density errors with finite derivatives."""

    base = float(calculate_delta_n_rad(beta, T, rho))
    steps = {
        "beta": max(abs(beta) * 1e-5, 1e-8),
        "T": max(abs(T) * 1e-5, 1e-2),
        "rho": max(abs(rho) * 1e-5, 1e-12),
    }

    finite_beta = (
        float(calculate_delta_n_rad(beta + steps["beta"], T, rho))
        - float(calculate_delta_n_rad(beta - steps["beta"], T, rho))
    ) / (2.0 * steps["beta"])
    finite_T = (
        float(calculate_delta_n_rad(beta, T + steps["T"], rho))
        - float(calculate_delta_n_rad(beta, T - steps["T"], rho))
    ) / (2.0 * steps["T"])
    finite_rho = (
        float(calculate_delta_n_rad(beta, T, rho + steps["rho"]))
        - float(calculate_delta_n_rad(beta, T, rho - steps["rho"]))
    ) / (2.0 * steps["rho"])

    beta_safe = float(np.clip(beta, 1e-6, 1.0))
    T_safe = float(max(T, 1.0))
    rho_safe = float(max(rho, 1e-99))
    correction = 1.0 + 0.1 * np.log1p(T_safe / 1e6) - 0.05 * np.log1p(rho_safe / 1e3)
    ratio = (1.0 - beta_safe) / beta_safe
    d_beta = -1.5 * correction / beta_safe**2
    d_T = 1.5 * ratio * 0.1 / (T_safe + 1e6)
    d_rho = 1.5 * ratio * -0.05 / (rho_safe + 1e3)
    sigma = np.sqrt((d_beta * sigma_beta) ** 2 + (d_T * sigma_T) ** 2 + (d_rho * sigma_rho) ** 2)
    return {
        "delta_n_rad": base,
        "sigma_delta_n_rad": float(sigma),
        "partial_beta": float(d_beta),
        "partial_T": float(d_T),
        "partial_rho": float(d_rho),
        "finite_difference_partial_beta": float(finite_beta),
        "finite_difference_partial_T": float(finite_T),
        "finite_difference_partial_rho": float(finite_rho),
        "derivative_max_relative_error": float(max(
            abs(d_beta - finite_beta) / max(abs(d_beta), 1e-30),
            abs(d_T - finite_T) / max(abs(d_T), 1e-30),
            abs(d_rho - finite_rho) / max(abs(d_rho), 1e-30),
        )),
    }


def propagate_error_finite_difference(
    fn: Callable[..., float],
    nominal_kwargs: dict[str, float],
    sigma_kwargs: dict[str, float],
    step_floors: dict[str, float] | None = None,
) -> dict[str, float]:
    """Propagate scalar-input errors through ``fn`` via central finite differences.

    ``fn`` must accept the keys of ``nominal_kwargs`` as keyword arguments and
    return a scalar. Reusable across any of the five deviation drivers.
    """

    floors = step_floors or {}
    base = float(fn(**nominal_kwargs))
    partials: dict[str, float] = {}
    for key, value in nominal_kwargs.items():
        step = max(abs(value) * 1e-5, floors.get(key, 1e-8))
        plus = dict(nominal_kwargs)
        minus = dict(nominal_kwargs)
        plus[key] = value + step
        minus[key] = value - step
        partials[key] = (float(fn(**plus)) - float(fn(**minus))) / (2.0 * step)

    variance = sum(
        (partials[key] * sigma_kwargs.get(key, 0.0)) ** 2 for key in nominal_kwargs
    )
    result: dict[str, float] = {"base": base, "sigma": float(np.sqrt(variance))}
    for key, partial in partials.items():
        result[f"finite_difference_partial_{key}"] = float(partial)
    return result


def propagate_delta_n_mu_error(
    dlnmu_dlnr: float,
    H_rho: float,
    sigma_dlnmu_dlnr: float,
    sigma_H_rho: float,
) -> dict[str, float]:
    """Propagate mean-molecular-weight-gradient driver error via finite differences.

    Operates on the already-differentiated ``d ln(mu)/d ln(r)`` and pressure
    scale height, matching ``calculate_delta_n_mu``'s formula
    ``0.8 * |dlnmu_dlnr| * H_rho`` directly rather than perturbing the raw
    arrays (the driver's own gradient is not meaningfully perturbed pointwise).
    """

    def fn(dlnmu_dlnr: float, H_rho: float) -> float:
        return 0.8 * abs(dlnmu_dlnr) * H_rho

    return propagate_error_finite_difference(
        fn,
        {"dlnmu_dlnr": dlnmu_dlnr, "H_rho": H_rho},
        {"dlnmu_dlnr": sigma_dlnmu_dlnr, "H_rho": sigma_H_rho},
        step_floors={"dlnmu_dlnr": 1e-8, "H_rho": 1e-6},
    )


def propagate_delta_n_conv_error(
    grad: float,
    grad_ad: float,
    tau_conv: float,
    tau_dyn: float,
    sigma_grad: float,
    sigma_grad_ad: float,
    sigma_tau_conv: float,
    sigma_tau_dyn: float,
) -> dict[str, float]:
    """Propagate convection driver error via finite differences."""

    def fn(grad: float, grad_ad: float, tau_conv: float, tau_dyn: float) -> float:
        return float(calculate_delta_n_conv(grad, grad_ad, tau_conv, tau_dyn))

    return propagate_error_finite_difference(
        fn,
        {"grad": grad, "grad_ad": grad_ad, "tau_conv": tau_conv, "tau_dyn": tau_dyn},
        {
            "grad": sigma_grad,
            "grad_ad": sigma_grad_ad,
            "tau_conv": sigma_tau_conv,
            "tau_dyn": sigma_tau_dyn,
        },
        step_floors={"grad": 1e-8, "grad_ad": 1e-8, "tau_conv": 1e-6, "tau_dyn": 1e-6},
    )


def propagate_delta_n_deg_error(
    T: float,
    rho: float,
    X_fraction: float,
    sigma_T: float,
    sigma_rho: float,
    sigma_X_fraction: float,
) -> dict[str, float]:
    """Propagate degeneracy driver error via finite differences."""

    def fn(T: float, rho: float, X_fraction: float) -> float:
        return float(calculate_delta_n_deg(T, rho, X_fraction))

    return propagate_error_finite_difference(
        fn,
        {"T": T, "rho": rho, "X_fraction": X_fraction},
        {"T": sigma_T, "rho": sigma_rho, "X_fraction": sigma_X_fraction},
        step_floors={"T": 1e-2, "rho": 1e-12, "X_fraction": 1e-8},
    )


def propagate_delta_n_nuc_error(
    epsilon_array: np.ndarray,
    rho_array: np.ndarray,
    r_array: np.ndarray,
    sigma_epsilon: float,
    sigma_rho: float,
    sigma_r: float,
) -> dict[str, float]:
    """Propagate nuclear-concentration driver error by perturbing each input array."""

    epsilon = np.asarray(epsilon_array, dtype=float)
    rho = np.asarray(rho_array, dtype=float)
    radius = np.asarray(r_array, dtype=float)
    base = float(calculate_delta_n_nuc(epsilon, rho, radius))

    def relative_step(arr: np.ndarray, floor: float) -> float:
        scale = float(np.nanmax(np.abs(arr))) if arr.size else 0.0
        return max(scale * 1e-5, floor)

    steps = {
        "epsilon": relative_step(epsilon, 1e-30),
        "rho": relative_step(rho, 1e-12),
        "r": relative_step(radius, 1e-6),
    }
    finite_epsilon = (
        calculate_delta_n_nuc(epsilon + steps["epsilon"], rho, radius)
        - calculate_delta_n_nuc(epsilon - steps["epsilon"], rho, radius)
    ) / (2.0 * steps["epsilon"])
    finite_rho = (
        calculate_delta_n_nuc(epsilon, rho + steps["rho"], radius)
        - calculate_delta_n_nuc(epsilon, rho - steps["rho"], radius)
    ) / (2.0 * steps["rho"])
    finite_r = (
        calculate_delta_n_nuc(epsilon, rho, radius + steps["r"])
        - calculate_delta_n_nuc(epsilon, rho, radius - steps["r"])
    ) / (2.0 * steps["r"])

    variance = (
        (finite_epsilon * sigma_epsilon) ** 2
        + (finite_rho * sigma_rho) ** 2
        + (finite_r * sigma_r) ** 2
    )
    return {
        "base": base,
        "sigma": float(np.sqrt(variance)),
        "finite_difference_partial_epsilon": float(finite_epsilon),
        "finite_difference_partial_rho": float(finite_rho),
        "finite_difference_partial_r": float(finite_r),
    }


def propagate_delta_n_nuc_error_relative(
    epsilon_array: np.ndarray,
    rho_array: np.ndarray,
    r_array: np.ndarray,
    relative_uncertainty: float = 0.01,
    draws: int = 500,
    seed: int = 0,
) -> dict[str, float]:
    """Propagate a relative input uncertainty through the nuclear-concentration driver.

    delta_n_nuc is half the fraction of the nuclear luminosity produced inside
    0.1 R, i.e. a ratio of two integrals of epsilon * rho * 4 pi r^2. So:

    * a fully correlated relative error (every zone scaled by the same factor,
      in epsilon, rho or a uniform rescaling of r) cancels exactly, and
    * independent per-zone relative errors are estimated here by Monte Carlo:
      each draw multiplies epsilon and rho in every zone by independent
      Gaussian factors 1 + relative_uncertainty * N(0, 1), and the standard
      deviation of the recomputed driver is reported.

    Radius is not perturbed per zone, because per-zone radius noise would break
    the monotonic grid; its uniform rescaling cancels as above.
    """

    epsilon = np.asarray(epsilon_array, dtype=float)
    rho = np.asarray(rho_array, dtype=float)
    radius = np.asarray(r_array, dtype=float)
    base = float(calculate_delta_n_nuc(epsilon, rho, radius))
    rng = np.random.default_rng(seed)
    samples = np.empty(draws, dtype=float)
    for index in range(draws):
        eps_factor = 1.0 + relative_uncertainty * rng.standard_normal(epsilon.shape)
        rho_factor = 1.0 + relative_uncertainty * rng.standard_normal(rho.shape)
        samples[index] = calculate_delta_n_nuc(epsilon * eps_factor, rho * rho_factor, radius)
    scaled = float(calculate_delta_n_nuc(epsilon * (1.0 + relative_uncertainty), rho * (1.0 + relative_uncertainty), radius))
    return {
        "base": base,
        "sigma": float(np.std(samples, ddof=1)),
        "sigma_correlated": abs(scaled - base),
        "draws": int(draws),
        "relative_uncertainty": float(relative_uncertainty),
    }


def propagate_weighted_driver_error(
    driver_fn: Callable[..., np.ndarray],
    inputs: dict[str, np.ndarray | float],
    weights: np.ndarray,
    relative_uncertainty: float = 0.01,
    draws: int = 500,
    seed: int = 0,
) -> dict[str, float]:
    """Propagate relative input errors through a mass-weighted radial driver.

    The radial drivers (radiation, composition, convection, degeneracy) enter
    the anomaly score as the mass-weighted average ``<delta_n_i>`` over every
    zone, so their uncertainty is propagated over the whole profile rather than
    at one layer. ``driver_fn`` is called with ``inputs`` as keyword arguments
    and must return the radial driver array; the reported value is
    ``np.average(driver, weights=|weights|)``.

    Two Monte Carlo error models are run with the same number of draws:

    * ``sigma`` - independent per-zone errors: every zone of every input is
      multiplied by its own factor ``1 + relative_uncertainty * N(0, 1)``
      (scalar inputs get one factor per draw);
    * ``sigma_correlated`` - zone-correlated errors: each input gets one factor
      per draw, shared by every zone (a calibration-type error).

    Drivers built on a radial derivative (the composition term) amplify
    independent per-zone noise by roughly ``1 / d ln r`` and are unaffected by a
    zone-correlated scaling of that input, so the two models bracket the error.
    """

    weight = np.abs(np.asarray(weights, dtype=float))
    arrays = {name: np.asarray(value, dtype=float) for name, value in inputs.items()}

    def _mean(values: dict[str, np.ndarray]) -> float:
        return float(np.average(np.asarray(driver_fn(**values), dtype=float), weights=weight))

    base = _mean(arrays)
    rng = np.random.default_rng(seed)
    independent = np.empty(draws, dtype=float)
    correlated = np.empty(draws, dtype=float)
    for index in range(draws):
        independent[index] = _mean({
            name: value * (1.0 + relative_uncertainty * rng.standard_normal(value.shape))
            for name, value in arrays.items()
        })
        correlated[index] = _mean({
            name: value * (1.0 + relative_uncertainty * rng.standard_normal())
            for name, value in arrays.items()
        })
    return {
        "base": base,
        "sigma": float(np.std(independent, ddof=1)),
        "sigma_correlated": float(np.std(correlated, ddof=1)),
        "draws": int(draws),
        "relative_uncertainty": float(relative_uncertainty),
    }


def propagate_local_n_error(
    pressure: np.ndarray,
    rho: np.ndarray,
    radius: np.ndarray,
    sigma_pressure: np.ndarray,
    sigma_rho: np.ndarray,
) -> np.ndarray:
    """Propagate pressure/density errors to local n(r) via pointwise finite differences.

    Perturbs the full pressure (then density) array by a relative step at
    each radial index in turn, refits ``n(r)``, and combines the two
    per-point partials in quadrature. Returns a sigma array matching the
    shape of ``n_local``.
    """

    pressure = np.asarray(pressure, dtype=float)
    rho = np.asarray(rho, dtype=float)
    radius = np.asarray(radius, dtype=float)
    sigma_pressure = np.broadcast_to(np.asarray(sigma_pressure, dtype=float), pressure.shape)
    sigma_rho = np.broadcast_to(np.asarray(sigma_rho, dtype=float), rho.shape)

    n_local_base, _ = calculate_local_n_with_diagnostics(pressure, rho, radius)
    sigma_n = np.zeros_like(n_local_base)

    for i in range(len(radius)):
        step_p = max(abs(pressure[i]) * 1e-4, 1e-6)
        step_rho = max(abs(rho[i]) * 1e-4, 1e-6)

        p_plus, p_minus = pressure.copy(), pressure.copy()
        p_plus[i] += step_p
        p_minus[i] -= step_p
        n_p_plus, _ = calculate_local_n_with_diagnostics(p_plus, rho, radius)
        n_p_minus, _ = calculate_local_n_with_diagnostics(p_minus, rho, radius)
        partial_p = (n_p_plus[i] - n_p_minus[i]) / (2.0 * step_p)

        rho_plus, rho_minus = rho.copy(), rho.copy()
        rho_plus[i] += step_rho
        rho_minus[i] -= step_rho
        n_rho_plus, _ = calculate_local_n_with_diagnostics(pressure, rho_plus, radius)
        n_rho_minus, _ = calculate_local_n_with_diagnostics(pressure, rho_minus, radius)
        partial_rho = (n_rho_plus[i] - n_rho_minus[i]) / (2.0 * step_rho)

        sigma_n[i] = np.sqrt(
            (partial_p * sigma_pressure[i]) ** 2 + (partial_rho * sigma_rho[i]) ** 2
        )

    return sigma_n

import numpy as np
import pytest

from stellar_analyzer.core.constants import G_CGS
from stellar_analyzer.core.global_fit import N_GLOBAL_MAX, fit_global_polytrope
from stellar_analyzer.core.piecewise_fit import fit_piecewise
from stellar_analyzer.core.preprocess import check_hydrostatic_equilibrium, hydrostatic_pressure_residual


def _n1_polytrope(points=800, rho_c=150.0, a=2.2e10):
    """Exact n = 1 polytrope: rho = rho_c sin(x)/x, P = K rho^2, K = 2 pi G a^2."""

    x = np.linspace(1e-4, np.pi * 0.995, points)
    r = a * x
    rho = rho_c * np.sin(x) / x
    pressure = 2.0 * np.pi * G_CGS * a**2 * rho**2
    mass = 4.0 * np.pi * a**3 * rho_c * (np.sin(x) - x * np.cos(x))
    return {"radius": r, "rho": rho, "pressure": pressure, "mass_enclosed": mass}


def test_integral_hydrostatic_check_passes_exact_polytrope():
    profile = _n1_polytrope()
    residual = hydrostatic_pressure_residual(profile)
    assert residual["median"] < 1e-3
    ok, worst = check_hydrostatic_equilibrium(profile)
    assert ok and worst < 0.02


def test_integral_hydrostatic_check_fails_unbalanced_profile():
    profile = _n1_polytrope()
    profile["pressure"] = profile["pressure"] * (1.0 + 0.5 * np.linspace(0, 1, profile["radius"].size))
    ok, _ = check_hydrostatic_equilibrium(profile)
    assert not ok


def test_piecewise_f_test_finds_no_gain_on_a_single_polytrope():
    profile = _n1_polytrope(points=500)
    fit = fit_piecewise(profile["radius"], profile["rho"], profile["pressure"],
                        np.full(500, 0.4), np.full(500, 0.3))
    assert fit.n_single_polytrope == pytest.approx(1.0, abs=1e-3)
    assert np.isfinite(fit.f_statistic)
    assert fit.f_test_p_value > 0.05


def test_global_fit_flags_bound_only_at_the_limit():
    profile = _n1_polytrope(points=300)
    fit = fit_global_polytrope(profile["radius"], profile["rho"], 5800.0)
    assert fit.at_bound is False
    assert fit.n_global < N_GLOBAL_MAX


def test_nuclear_driver_relative_error_cancels_when_correlated_and_is_small_per_zone():
    from stellar_analyzer.core.uncertainty import propagate_delta_n_nuc_error_relative

    radius = np.linspace(1.0e8, 7.0e10, 400)
    rho = 150.0 * np.exp(-6.0 * radius / radius.max())
    epsilon = 20.0 * np.exp(-((radius / (0.08 * radius.max())) ** 2))
    result = propagate_delta_n_nuc_error_relative(epsilon, rho, radius, 0.01, draws=200, seed=1)
    assert result["sigma_correlated"] < 1e-12
    assert 0.0 < result["sigma"] < 0.01 * result["base"]

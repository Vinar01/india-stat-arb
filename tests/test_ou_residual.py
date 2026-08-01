"""Validate the OU estimator against paths with known ground-truth parameters."""
from __future__ import annotations

import numpy as np
import pytest

from src.signals.ou_residual import OUParams, fit_ou, s_score, simulate_ou

DT = 1.0 / 252.0


def test_recovers_known_parameters():
    """Estimates converge on the truth for a long path."""
    true_kappa, true_mu, true_sigma = 12.0, 0.05, 0.30
    path = simulate_ou(true_kappa, true_mu, true_sigma, x0=true_mu,
                       n_steps=20_000, dt=DT, seed=7)

    fitted = fit_ou(path, dt=DT)

    assert fitted.is_mean_reverting
    assert fitted.kappa == pytest.approx(true_kappa, rel=0.10)
    assert fitted.mu == pytest.approx(true_mu, abs=0.02)
    assert fitted.sigma == pytest.approx(true_sigma, rel=0.10)


def test_half_life_matches_analytical_formula():
    """half_life must equal ln(2)/kappa expressed in trading days."""
    path = simulate_ou(kappa=8.0, mu=0.0, sigma=0.25, x0=0.0,
                       n_steps=10_000, dt=DT, seed=11)
    fitted = fit_ou(path, dt=DT)

    assert fitted.half_life == pytest.approx(np.log(2.0) / fitted.kappa * 252.0, rel=1e-9)


def test_equilibrium_sd_matches_realised_spread():
    """sigma_eq = sigma/sqrt(2 kappa) should match the path's own dispersion."""
    path = simulate_ou(kappa=10.0, mu=1.0, sigma=0.40, x0=1.0,
                       n_steps=40_000, dt=DT, seed=3)
    fitted = fit_ou(path, dt=DT)

    assert fitted.sigma_eq == pytest.approx(path.std(ddof=1), rel=0.12)


@pytest.mark.parametrize("seed", [42, 101, 2024, 7777])
def test_random_walk_is_rejected(seed):
    """A driftless random walk must never be treated as mean-reverting.

    In finite samples a random walk fits AR(1) with b just below 1, so kappa comes
    out positive and the naive check passes. Only the unit-root test rejects it.
    """
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.standard_normal(3_000)) * 0.01

    fitted = fit_ou(walk, dt=DT)

    assert not fitted.is_mean_reverting
    assert np.isnan(s_score(walk[-1], fitted))


def test_random_walk_still_yields_spurious_positive_kappa():
    """Documents *why* the unit-root gate exists.

    This is the trap: the point estimate of kappa is positive and the AR(1) fit has
    a near-perfect R-squared, yet the series is a pure random walk.
    """
    rng = np.random.default_rng(42)
    walk = np.cumsum(rng.standard_normal(3_000)) * 0.01

    fitted = fit_ou(walk, dt=DT)

    assert fitted.kappa > 0.0            # spurious
    assert fitted.r_squared > 0.99       # and looks like a great fit
    assert not fitted.rejects_unit_root  # but the test is not fooled


def test_unit_root_rejected_for_true_ou():
    """A genuine OU process must clear the unit-root test."""
    path = simulate_ou(kappa=15.0, mu=0.0, sigma=0.30, x0=0.0,
                       n_steps=2_000, dt=DT, seed=19)

    fitted = fit_ou(path, dt=DT)

    assert fitted.rejects_unit_root
    assert fitted.df_stat < fitted.df_critical


def test_faster_reversion_gives_shorter_half_life():
    """Half-life must be monotonically decreasing in kappa."""
    half_lives = []
    for kappa in (4.0, 12.0, 40.0):
        path = simulate_ou(kappa, mu=0.0, sigma=0.30, x0=0.0,
                           n_steps=20_000, dt=DT, seed=5)
        half_lives.append(fit_ou(path, dt=DT).half_life)

    assert half_lives[0] > half_lives[1] > half_lives[2]


def test_s_score_sign_and_scale():
    """s-score is signed distance from mu, measured in equilibrium sigmas."""
    params = OUParams(kappa=10.0, mu=2.0, sigma=0.5, half_life=17.0,
                      sigma_eq=0.25, r_squared=0.5, n_obs=500,
                      df_stat=-5.0, df_critical=-2.86)

    assert s_score(2.0, params) == pytest.approx(0.0)
    assert s_score(2.5, params) == pytest.approx(2.0)
    assert s_score(1.5, params) == pytest.approx(-2.0)


def test_short_series_returns_degenerate():
    """Too few observations must fail closed, not produce a confident estimate."""
    assert not fit_ou(np.arange(10, dtype=float), dt=DT).is_mean_reverting

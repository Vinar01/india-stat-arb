"""Validate the Kalman hedge-ratio filter against synthetic data with known beta."""
from __future__ import annotations

import numpy as np
import pytest

from src.signals.kalman_filter import (
    calibrate_q,
    kalman_filter_beta,
    ols_initialisation,
)


def _simulate(n, q, r, beta0=1.0, seed=0):
    """Generate (x, y, true_beta) from the exact state-space model."""
    rng = np.random.default_rng(seed)
    beta = beta0 + np.cumsum(rng.standard_normal(n) * np.sqrt(q))
    x = 100.0 + np.cumsum(rng.standard_normal(n))
    y = beta * x + rng.standard_normal(n) * np.sqrt(r)
    return x, y, beta


def test_recovers_constant_beta():
    """With a static relationship the filter converges to the true ratio."""
    rng = np.random.default_rng(1)
    x = 100.0 + np.cumsum(rng.standard_normal(1_000))
    true_beta = 1.7
    y = true_beta * x + rng.standard_normal(1_000) * 0.5

    b0, p0, r = ols_initialisation(x[:100], y[:100])
    result = kalman_filter_beta(x, y, q=1e-8, r=r, beta0=b0, p0=p0)

    assert result.beta[-1] == pytest.approx(true_beta, rel=0.02)


def test_tracks_drifting_beta_better_than_static_ols():
    """The whole point of the filter: it must beat a frozen formation-window beta.

    If this fails, the Kalman layer is not earning its complexity.
    """
    x, y, true_beta = _simulate(n=1_500, q=1e-5, r=0.25, seed=4)

    b0, p0, r = ols_initialisation(x[:250], y[:250])
    result = kalman_filter_beta(x, y, q=1e-5, r=r, beta0=b0, p0=p0)

    kalman_error = np.abs(result.beta[250:] - true_beta[250:]).mean()
    static_error = np.abs(b0 - true_beta[250:]).mean()

    assert kalman_error < static_error


def test_standardised_innovation_is_unit_variance():
    """Under a correctly specified model, e_t/sqrt(F_t) must be roughly N(0,1).

    This is what makes the innovation threshold interpretable as a sigma level and
    directly comparable with the OU s-score.
    """
    q, r = 1e-6, 0.5
    x, y, _ = _simulate(n=4_000, q=q, r=r, seed=9)

    b0, p0, _ = ols_initialisation(x[:250], y[:250])
    result = kalman_filter_beta(x, y, q=q, r=r, beta0=b0, p0=p0)

    z = result.standardised_innovation[250:]
    z = z[np.isfinite(z)]

    assert z.mean() == pytest.approx(0.0, abs=0.10)
    assert z.std() == pytest.approx(1.0, rel=0.15)


def test_q_calibration_recovers_true_magnitude():
    """MLE over the Q grid should land within an order of magnitude of the truth."""
    true_q, r = 1e-5, 0.25
    x, y, _ = _simulate(n=2_000, q=true_q, r=r, seed=11)

    b0, p0, r_hat = ols_initialisation(x[:250], y[:250])
    best_q, best_ll = calibrate_q(x, y, r=r_hat, beta0=b0, p0=p0)

    assert np.isfinite(best_ll)
    assert 0.1 * true_q <= best_q <= 10.0 * true_q


def test_likelihood_is_maximised_at_calibrated_q():
    """The returned Q must actually be the argmax, not just a feasible value."""
    x, y, _ = _simulate(n=1_500, q=1e-5, r=0.25, seed=13)
    b0, p0, r_hat = ols_initialisation(x[:250], y[:250])

    best_q, best_ll = calibrate_q(x, y, r=r_hat, beta0=b0, p0=p0)

    for q in (best_q * 100.0, best_q / 100.0):
        other = kalman_filter_beta(x, y, q=q, r=r_hat, beta0=b0, p0=p0)
        assert other.log_likelihood <= best_ll


def test_filter_is_causal():
    """Truncating the future must not change past filtered states.

    A lookahead bug anywhere in the recursion would break this.
    """
    x, y, _ = _simulate(n=800, q=1e-5, r=0.25, seed=17)
    b0, p0, r = ols_initialisation(x[:200], y[:200])

    full = kalman_filter_beta(x, y, q=1e-5, r=r, beta0=b0, p0=p0)
    truncated = kalman_filter_beta(x[:500], y[:500], q=1e-5, r=r, beta0=b0, p0=p0)

    np.testing.assert_allclose(full.beta[:500], truncated.beta, rtol=1e-12)

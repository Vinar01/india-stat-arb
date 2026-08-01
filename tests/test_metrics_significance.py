"""Validate performance metrics and significance machinery against known cases."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.metrics import (
    annualised_return,
    annualised_volatility,
    conditional_var,
    max_drawdown,
    sharpe_ratio,
    value_at_risk,
)
from src.backtest.significance import (
    bootstrap_difference_test,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    stationary_bootstrap_indices,
)


def test_annualised_return_is_geometric():
    """A constant 1% daily gain must compound, not sum."""
    returns = pd.Series([0.01] * 252)
    assert annualised_return(returns) == pytest.approx(1.01 ** 252 - 1.0, rel=1e-9)


def test_annualised_vol_scales_with_sqrt_time():
    rng = np.random.default_rng(0)
    daily_sd = 0.01
    returns = pd.Series(rng.standard_normal(100_000) * daily_sd)

    assert annualised_volatility(returns) == pytest.approx(daily_sd * np.sqrt(252), rel=0.02)


def test_sharpe_of_known_process():
    """Sharpe recovers mean/sd * sqrt(252) on average across samples.

    Averaged over seeds rather than asserted on one draw: the estimator is noisy
    enough at any finite sample size that a single-seed tolerance would be
    testing the random number generator, not the metric.
    """
    expected = 0.0005 / 0.01 * np.sqrt(252)
    estimates = [
        sharpe_ratio(pd.Series(np.random.default_rng(s).standard_normal(20_000) * 0.01 + 0.0005))
        for s in range(20)
    ]

    assert np.mean(estimates) == pytest.approx(expected, rel=0.05)


def test_max_drawdown_matches_hand_computation():
    """+10%, -50%, +10%: peak 1.10 falls to 0.55, a 50% drawdown."""
    returns = pd.Series([0.10, -0.50, 0.10])
    assert max_drawdown(returns) == pytest.approx(-0.50, rel=1e-9)


def test_cvar_is_at_least_as_severe_as_var():
    """Expected shortfall must be <= VaR by construction."""
    rng = np.random.default_rng(3)
    returns = pd.Series(rng.standard_normal(10_000) * 0.02)

    assert conditional_var(returns, 0.05) <= value_at_risk(returns, 0.05)


def test_psr_high_for_strong_track_record():
    rng = np.random.default_rng(5)
    returns = pd.Series(rng.standard_normal(2_000) * 0.01 + 0.001)  # Sharpe ~1.6

    assert probabilistic_sharpe_ratio(returns, benchmark_sharpe=0.0) > 0.95


def test_psr_is_calibrated_under_the_null():
    """With no edge, PSR must average 0.5 across repeated samples.

    A single zero-edge sample can produce any PSR in [0,1] — that is precisely
    what a well-calibrated probability *should* do. The testable claim is about
    the distribution: mean 0.5, and roughly uniform, so it neither systematically
    flatters nor understates a strategy with no skill.
    """
    psr_values = [
        probabilistic_sharpe_ratio(
            pd.Series(np.random.default_rng(seed).standard_normal(2_000) * 0.01)
        )
        for seed in range(200)
    ]

    assert np.mean(psr_values) == pytest.approx(0.5, abs=0.06)
    # Under the null a well-calibrated p-value-like quantity exceeds 0.95 about
    # 5% of the time; a badly calibrated one would almost never or always do so.
    assert 0.01 < np.mean(np.array(psr_values) > 0.95) < 0.15


def test_expected_max_sharpe_grows_with_trials():
    """More trials means a higher bar from luck alone."""
    variance = 1.0 / 252
    values = [expected_max_sharpe(n, variance) for n in (10, 100, 1_000, 10_000)]

    assert values == sorted(values)
    assert expected_max_sharpe(1, variance) == 0.0


def test_dsr_is_stricter_than_psr():
    """Deflation must penalise a result obtained after many trials."""
    rng = np.random.default_rng(11)
    returns = pd.Series(rng.standard_normal(1_500) * 0.01 + 0.0007)

    psr = probabilistic_sharpe_ratio(returns, benchmark_sharpe=0.0)
    dsr = deflated_sharpe_ratio(returns, n_trials=5_000)

    assert dsr < psr


def test_bootstrap_indices_are_in_range_and_blocky():
    """Resampled indices stay valid and mostly continue the previous block."""
    rng = np.random.default_rng(13)
    idx = stationary_bootstrap_indices(1_000, block_size=21, rng=rng)

    assert idx.min() >= 0 and idx.max() < 1_000
    consecutive = (np.diff(idx) == 1).mean()
    assert consecutive > 0.7   # mean block length 21 => ~95% continuation


def test_bootstrap_detects_real_difference():
    """A clearly better strategy must show a significant positive difference."""
    rng = np.random.default_rng(17)
    common = rng.standard_normal(1_500) * 0.01
    good = pd.Series(common + 0.0015)
    poor = pd.Series(common)

    result = bootstrap_difference_test(good, poor, sharpe_ratio, n_iterations=400)

    assert result["difference"] > 0
    assert result["p_value"] < 0.05


def test_bootstrap_finds_no_difference_between_identical_strategies():
    """Guards against a test that always reports significance."""
    rng = np.random.default_rng(19)
    returns = pd.Series(rng.standard_normal(1_500) * 0.01 + 0.0005)

    result = bootstrap_difference_test(returns, returns.copy(), sharpe_ratio, n_iterations=400)

    assert result["difference"] == pytest.approx(0.0, abs=1e-12)
    assert result["p_value"] > 0.05

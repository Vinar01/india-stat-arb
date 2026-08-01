"""Validate backtest timing, cost accounting, and absence of lookahead.

The lookahead tests are the most important in the suite: a backtest that can see
the future produces spectacular results that mean nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.costs import CostParams
from src.backtest.engine import equal_weight_benchmark, run_backtest

FREE = CostParams(
    stt_delivery_buy_bps=0.0, stt_delivery_sell_bps=0.0, stt_futures_sell_bps=0.0,
    exchange_txn_charge_bps=0.0, stamp_duty_buy_bps=0.0, gst_on_charges_pct=0.0,
    brokerage_bps=0.0, slippage_bps=0.0, impact_coefficient=0.0,
    futures_roll_cost_bps=0.0,
)
COSTLY = CostParams(
    stt_delivery_buy_bps=10.0, stt_delivery_sell_bps=10.0, stt_futures_sell_bps=2.0,
    exchange_txn_charge_bps=0.325, stamp_duty_buy_bps=1.5, gst_on_charges_pct=18.0,
    brokerage_bps=3.0, slippage_bps=5.0, impact_coefficient=0.10,
    futures_roll_cost_bps=5.0,
)


def _calendar(n=60):
    return pd.bdate_range("2022-01-03", periods=n)


def test_weights_are_applied_with_the_documented_lag():
    """Signal at t, execute at t+1, first P&L at t+2."""
    dates = _calendar(10)
    returns = pd.DataFrame(0.0, index=dates, columns=["A"])
    returns.iloc[4, 0] = 0.10        # a 10% move on day index 4

    weights = pd.DataFrame(0.0, index=dates, columns=["A"])
    weights.iloc[2, 0] = 1.0         # signal generated on day index 2

    result = run_backtest(weights, returns, FREE, capital=1e7, execution_lag=1)

    # Position is live from index 4 onward, so it captures the day-4 return.
    assert result.gross_returns.iloc[4] == pytest.approx(0.10)
    assert result.gross_returns.iloc[3] == pytest.approx(0.0)


def test_future_returns_cannot_leak_into_past_pnl():
    """Changing a future return must not alter any earlier day's P&L.

    This is the definitive lookahead test: if the engine peeked ahead anywhere,
    perturbing day 40 would move P&L before day 40.
    """
    dates = _calendar(60)
    rng = np.random.default_rng(0)
    returns = pd.DataFrame(rng.standard_normal((60, 3)) * 0.01,
                           index=dates, columns=["A", "B", "C"])
    weights = pd.DataFrame(rng.standard_normal((60, 3)) * 0.10,
                           index=dates, columns=["A", "B", "C"])

    baseline = run_backtest(weights, returns, FREE, capital=1e7)

    shocked = returns.copy()
    shocked.iloc[40] += 0.25
    perturbed = run_backtest(weights, shocked, FREE, capital=1e7)

    pd.testing.assert_series_equal(baseline.returns.iloc[:40], perturbed.returns.iloc[:40])
    assert baseline.returns.iloc[40] != perturbed.returns.iloc[40]


def test_truncating_the_future_does_not_change_the_past():
    """Running on a shorter window must reproduce the same early P&L."""
    dates = _calendar(60)
    rng = np.random.default_rng(1)
    returns = pd.DataFrame(rng.standard_normal((60, 2)) * 0.01, index=dates, columns=["A", "B"])
    weights = pd.DataFrame(rng.standard_normal((60, 2)) * 0.10, index=dates, columns=["A", "B"])

    full = run_backtest(weights, returns, FREE, capital=1e7)
    short = run_backtest(weights.iloc[:30], returns.iloc[:30], FREE, capital=1e7)

    pd.testing.assert_series_equal(
        full.returns.iloc[:30], short.returns, check_exact=False, rtol=1e-12,
    )


def test_costs_reduce_returns_and_scale_with_turnover():
    dates = _calendar(40)
    returns = pd.DataFrame(0.0, index=dates, columns=["A"])

    steady = pd.DataFrame(0.5, index=dates, columns=["A"])
    churning = pd.DataFrame(
        [[0.5] if i % 2 == 0 else [-0.5] for i in range(40)], index=dates, columns=["A"]
    )

    steady_result = run_backtest(steady, returns, COSTLY, capital=1e7)
    churn_result = run_backtest(churning, returns, COSTLY, capital=1e7)

    assert churn_result.costs.sum() > steady_result.costs.sum()
    assert (churn_result.returns <= churn_result.gross_returns + 1e-12).all()


def test_zero_weights_produce_zero_pnl():
    dates = _calendar(20)
    rng = np.random.default_rng(2)
    returns = pd.DataFrame(rng.standard_normal((20, 3)) * 0.02,
                           index=dates, columns=["A", "B", "C"])
    weights = pd.DataFrame(0.0, index=dates, columns=["A", "B", "C"])

    result = run_backtest(weights, returns, COSTLY, capital=1e7)

    assert result.returns.abs().sum() == pytest.approx(0.0, abs=1e-12)


def test_pnl_matches_hand_computed_two_asset_case():
    """A fully worked example, checked by hand."""
    dates = _calendar(6)
    returns = pd.DataFrame({"A": [0, 0, 0, 0.02, 0, 0],
                            "B": [0, 0, 0, -0.01, 0, 0]}, index=dates)
    weights = pd.DataFrame({"A": [0, 0.6, 0.6, 0.6, 0.6, 0.6],
                            "B": [0, -0.4, -0.4, -0.4, -0.4, -0.4]}, index=dates)

    result = run_backtest(weights, returns, FREE, capital=1e7)

    # Weights set on index 1 are live from index 3: 0.6*0.02 + (-0.4)*(-0.01).
    assert result.gross_returns.iloc[3] == pytest.approx(0.6 * 0.02 + (-0.4) * (-0.01))


def test_equal_weight_benchmark_respects_eligibility():
    dates = _calendar(5)
    returns = pd.DataFrame({"A": [0.02] * 5, "B": [0.10] * 5}, index=dates)
    eligible = pd.DataFrame({"A": [True] * 5, "B": [False] * 5}, index=dates)

    benchmark = equal_weight_benchmark(returns, eligible)

    assert benchmark.tolist() == pytest.approx([0.02] * 5)

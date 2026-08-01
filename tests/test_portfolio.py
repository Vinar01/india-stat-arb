"""Validate portfolio construction constraints, lot rounding, and vol targeting."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.costs import CostParams, compute_trade_costs, round_to_lots
from src.portfolio.optimizer import build_covariance, optimise_weights
from src.portfolio.vol_target import (
    apply_vol_target,
    ewma_volatility,
    leverage_from_volatility,
)

COSTS = CostParams(
    stt_delivery_buy_bps=10.0, stt_delivery_sell_bps=10.0, stt_futures_sell_bps=2.0,
    exchange_txn_charge_bps=0.325, stamp_duty_buy_bps=1.5, gst_on_charges_pct=18.0,
    brokerage_bps=3.0, slippage_bps=5.0, impact_coefficient=0.10,
    futures_roll_cost_bps=5.0,
)


def _toy_problem(n=12, seed=0):
    rng = np.random.default_rng(seed)
    tickers = [f"S{i}" for i in range(n)]
    returns = pd.DataFrame(rng.standard_normal((300, n)) * 0.015, columns=tickers)
    alpha = pd.Series(rng.standard_normal(n) * 0.01, index=tickers)
    sectors = pd.Series([f"SEC{i % 3}" for i in range(n)], index=tickers)
    shortable = pd.Series(True, index=tickers)
    return alpha, build_covariance(returns), sectors, shortable


def test_optimiser_respects_all_constraints():
    alpha, cov, sectors, shortable = _toy_problem()

    result = optimise_weights(alpha, cov, sectors, shortable,
                              max_position=0.05, max_sector_net=0.10,
                              max_net_exposure=0.05)

    assert result.succeeded
    w = result.weights
    assert abs(w.sum()) <= 0.05 + 1e-6                    # dollar neutral
    assert w.abs().max() <= 0.05 + 1e-6                   # concentration cap
    assert w.abs().sum() <= 1.0 + 1e-6                    # gross budget
    for sector in sectors.unique():
        assert abs(w[sectors == sector].sum()) <= 0.10 + 1e-6   # sector neutral


def test_optimiser_never_shorts_unshortable_names():
    """India prohibits the short without a futures contract — must be enforced."""
    alpha, cov, sectors, shortable = _toy_problem()
    shortable[:] = False
    alpha[:] = -1.0    # optimiser would short everything if allowed

    result = optimise_weights(alpha, cov, sectors, shortable,
                              max_position=0.05, max_sector_net=0.10,
                              max_net_exposure=0.05)

    assert result.succeeded
    assert (result.weights >= -1e-6).all()


def test_optimiser_tilts_toward_stronger_alpha():
    """Sanity: the name with the best signal should get a positive weight."""
    alpha, cov, sectors, shortable = _toy_problem()
    alpha[:] = 0.0
    alpha["S0"] = 0.05

    result = optimise_weights(alpha, cov, sectors, shortable,
                              max_position=0.05, max_sector_net=0.10,
                              max_net_exposure=0.05)

    assert result.weights["S0"] > 0


def test_shrinkage_makes_covariance_well_conditioned():
    """More names than observations gives a singular sample covariance."""
    rng = np.random.default_rng(3)
    returns = pd.DataFrame(rng.standard_normal((40, 60)) * 0.01)

    raw_rank = np.linalg.matrix_rank(returns.cov().to_numpy())
    shrunk = build_covariance(returns, shrinkage=0.10).to_numpy()

    assert raw_rank < 60
    assert np.linalg.eigvalsh(shrunk).min() > 0    # positive definite


def test_short_leg_is_cheaper_than_long_leg():
    """Futures STT (0.02%, sell only) must beat delivery STT (0.10% both ways)."""
    prev = pd.Series({"A": 0.0, "B": 0.0})
    capital = 1e8
    adv = pd.Series({"A": 1e12, "B": 1e12})     # huge, so impact is negligible
    vol = pd.Series({"A": 0.0, "B": 0.0})

    long_cost, _ = compute_trade_costs(prev, pd.Series({"A": 0.10, "B": 0.0}),
                                       capital, adv, vol, COSTS)
    short_cost, _ = compute_trade_costs(prev, pd.Series({"A": -0.10, "B": 0.0}),
                                        capital, adv, vol, COSTS)

    assert short_cost < long_cost


def test_market_impact_grows_with_size():
    """Square-root impact: a bigger order must cost proportionally more per rupee."""
    prev = pd.Series({"A": 0.0})
    adv = pd.Series({"A": 1e8})
    vol = pd.Series({"A": 0.02})

    small, _ = compute_trade_costs(prev, pd.Series({"A": 0.01}), 1e8, adv, vol, COSTS)
    large, _ = compute_trade_costs(prev, pd.Series({"A": 0.50}), 1e8, adv, vol, COSTS)

    assert large / 50.0 > small     # superlinear in notional


def test_lot_rounding_produces_whole_lots():
    weights = pd.Series({"A": -0.037, "B": 0.052})
    prices = pd.Series({"A": 250.0, "B": 1000.0})
    lots = pd.Series({"A": 100.0, "B": 50.0})
    capital = 1e7

    rounded = round_to_lots(weights, capital, prices, lots)

    n_lots = abs(rounded["A"]) * capital / (lots["A"] * prices["A"])
    assert n_lots == pytest.approx(round(n_lots), abs=1e-9)
    assert rounded["B"] == weights["B"]   # long leg untouched


def test_unshortable_name_is_dropped_by_lot_rounding():
    """No futures contract means no lot size, so the short cannot be held."""
    rounded = round_to_lots(pd.Series({"A": -0.05}), 1e7,
                            pd.Series({"A": 100.0}), pd.Series({"A": np.nan}))

    assert rounded["A"] == 0.0


def test_ewma_volatility_has_no_lookahead():
    """The forecast for day t must not move when day t's return changes."""
    rng = np.random.default_rng(5)
    returns = pd.Series(rng.standard_normal(500) * 0.01)

    baseline = ewma_volatility(returns)
    shocked = returns.copy()
    shocked.iloc[300] = 0.50           # enormous shock on day 300
    perturbed = ewma_volatility(shocked)

    assert perturbed.iloc[300] == pytest.approx(baseline.iloc[300], rel=1e-12)
    assert perturbed.iloc[301] > baseline.iloc[301] * 2   # felt from day 301 on


def test_leverage_is_capped_and_inverse_to_vol():
    forecast = pd.Series([0.05, 0.10, 0.20, 0.40])

    leverage = leverage_from_volatility(forecast, target_vol=0.10,
                                        max_leverage=2.0, vol_floor=0.02)

    assert leverage.iloc[0] == 2.0                       # capped
    assert leverage.iloc[1] == pytest.approx(1.0)
    assert leverage.is_monotonic_decreasing


def test_vol_targeting_stabilises_realised_volatility():
    """The point of the scale layer: realised vol should track the target better."""
    rng = np.random.default_rng(7)
    calm = rng.standard_normal(500) * 0.005
    wild = rng.standard_normal(500) * 0.030
    returns = pd.Series(np.concatenate([calm, wild, calm]))

    scaled, _ = apply_vol_target(returns, target_vol=0.10,
                                 max_leverage=3.0, vol_floor=0.02)

    def realised(series):
        return series.dropna().std() * np.sqrt(252)

    raw_spread = abs(realised(returns[:500]) - realised(returns[500:1000]))
    scaled_spread = abs(realised(scaled[:500]) - realised(scaled[500:1000]))

    assert scaled_spread < raw_spread


def test_turnover_penalty_reduces_trading():
    """The penalty must actually damp weight changes toward the prior book.

    Without it the optimiser rewrites positions in response to covariance noise
    even when alpha has not changed, which is turnover that conveys no view.
    """
    alpha, cov, sectors, shortable = _toy_problem(seed=7)
    prior = pd.Series(0.0, index=alpha.index)
    prior.iloc[0] = 0.05
    prior.iloc[1] = -0.05

    free = optimise_weights(alpha, cov, sectors, shortable, 0.05, 0.10, 0.05,
                            previous_weights=prior, turnover_penalty=0.0)
    damped = optimise_weights(alpha, cov, sectors, shortable, 0.05, 0.10, 0.05,
                              previous_weights=prior, turnover_penalty=0.5)

    assert free.succeeded and damped.succeeded
    assert (damped.weights - prior).abs().sum() < (free.weights - prior).abs().sum()


def test_large_turnover_penalty_pins_the_book():
    """A dominant penalty should hold the existing portfolio nearly unchanged."""
    alpha, cov, sectors, shortable = _toy_problem(seed=9)
    prior = pd.Series(0.0, index=alpha.index)
    prior.iloc[0] = 0.04
    prior.iloc[3] = -0.04

    result = optimise_weights(alpha, cov, sectors, shortable, 0.05, 0.10, 0.05,
                              previous_weights=prior, turnover_penalty=100.0)

    assert result.succeeded
    assert (result.weights - prior).abs().sum() < 0.02


def test_turnover_penalty_still_respects_constraints():
    alpha, cov, sectors, shortable = _toy_problem(seed=11)
    prior = pd.Series(0.10, index=alpha.index)   # violates every constraint

    result = optimise_weights(alpha, cov, sectors, shortable, 0.05, 0.10, 0.05,
                              previous_weights=prior, turnover_penalty=1.0)

    assert result.succeeded
    assert result.weights.abs().max() <= 0.05 + 1e-6
    assert abs(result.weights.sum()) <= 0.05 + 1e-6

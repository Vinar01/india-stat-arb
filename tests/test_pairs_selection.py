"""Validate pair pre-screening, cointegration testing, and FDR correction."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.kalman_pairs import (
    benjamini_hochberg,
    engle_granger_pvalue,
    prescreen_pairs,
    select_pairs,
)


def test_bh_rejects_nothing_when_all_null():
    """Uniform p-values carry no signal, so almost nothing should be selected."""
    rng = np.random.default_rng(0)
    pvalues = rng.uniform(size=1_000)

    selected = benjamini_hochberg(pvalues, alpha=0.05)

    assert selected.sum() <= 5  # at most ~alpha*m by construction


def test_bh_selects_clear_signals():
    """Strongly significant p-values must survive correction."""
    pvalues = np.concatenate([np.full(10, 1e-8), np.random.default_rng(1).uniform(size=990)])

    selected = benjamini_hochberg(pvalues, alpha=0.05)

    assert selected[:10].all()


def test_bh_is_stricter_than_uncorrected_alpha():
    """The whole point: correction must reduce the number of discoveries."""
    rng = np.random.default_rng(3)
    pvalues = rng.uniform(size=5_000)

    uncorrected = (pvalues < 0.05).sum()
    corrected = benjamini_hochberg(pvalues, alpha=0.05).sum()

    assert corrected < uncorrected


def test_engle_granger_detects_cointegration():
    """Two series sharing a stochastic trend plus a stationary spread cointegrate."""
    rng = np.random.default_rng(5)
    common_trend = np.cumsum(rng.standard_normal(1_000))
    x = 100.0 + common_trend
    y = 2.0 * x + rng.standard_normal(1_000) * 0.5   # stationary deviation

    assert engle_granger_pvalue(y, x) < 0.05


def test_engle_granger_rejects_independent_walks():
    """Two unrelated random walks must not look cointegrated."""
    rng = np.random.default_rng(7)
    x = 100.0 + np.cumsum(rng.standard_normal(1_000))
    y = 100.0 + np.cumsum(rng.standard_normal(1_000))

    assert engle_granger_pvalue(y, x) > 0.05


def test_prescreen_ranks_closest_paths_first():
    """Distance screen must rank level-tracking pairs above drifting ones."""
    rng = np.random.default_rng(11)
    n = 500
    trend = np.cumsum(rng.standard_normal(n)) * 0.01

    prices = pd.DataFrame({
        "A": np.exp(4.0 + trend),
        "B": np.exp(3.0 + trend + rng.standard_normal(n) * 0.002),  # tracks A closely
        "C": np.exp(4.0 + np.cumsum(rng.standard_normal(n)) * 0.01),  # own trend
        "D": np.exp(4.0 + np.cumsum(rng.standard_normal(n)) * 0.01),  # own trend
    })

    results = prescreen_pairs(prices, top_n=10)
    distances = [d for _, _, d in results]

    assert distances == sorted(distances)
    assert {"A", "B"} == set(results[0][:2])


def test_prescreen_prefers_cointegration_over_return_correlation():
    """The methodological point: correlated returns need not mean tracking levels.

    `wanderer` has returns almost perfectly correlated with `anchor` but a drift
    that pulls its level away without bound. A correlation screen would rank it
    top; the distance screen correctly prefers the genuinely cointegrated leg.
    """
    rng = np.random.default_rng(23)
    n = 500
    shocks = rng.standard_normal(n) * 0.01

    anchor_log = 4.0 + np.cumsum(shocks)
    prices = pd.DataFrame({
        "ANCHOR": np.exp(anchor_log),
        # Same shocks plus a steady drift: correlation ~1, levels diverge.
        "WANDERER": np.exp(3.0 + np.cumsum(shocks + 0.004)),
        # Same level path plus small noise: correlation lower, levels track.
        "TRACKER": np.exp(4.0 + np.cumsum(shocks) + rng.standard_normal(n) * 0.01),
    })

    returns = np.log(prices / prices.shift(1)).dropna()
    assert returns.corr()["ANCHOR"]["WANDERER"] > returns.corr()["ANCHOR"]["TRACKER"]

    ranking = [frozenset((a, b)) for a, b, _ in prescreen_pairs(prices, top_n=10)]
    assert ranking.index(frozenset({"ANCHOR", "TRACKER"})) < \
           ranking.index(frozenset({"ANCHOR", "WANDERER"}))


def test_select_pairs_finds_planted_pair():
    """End-to-end: a genuinely cointegrated pair should survive the full pipeline."""
    rng = np.random.default_rng(13)
    n = 750
    trend = np.cumsum(rng.standard_normal(n)) * 0.01

    prices = pd.DataFrame({
        "COINT_A": np.exp(4.0 + trend + rng.standard_normal(n) * 0.004),
        "COINT_B": np.exp(3.0 + trend + rng.standard_normal(n) * 0.004),
        "NOISE_C": np.exp(4.0 + np.cumsum(rng.standard_normal(n)) * 0.01),
    }, index=pd.bdate_range("2020-01-01", periods=n))

    sectors = pd.Series({"COINT_A": "Tech", "COINT_B": "Tech", "NOISE_C": "Energy"})

    pairs = select_pairs(
        formation_prices=prices, sectors=sectors,
        prescreen_top_n=10, alpha=0.05, q_points=8,
    )

    found = {frozenset((p.y_ticker, p.x_ticker)) for p in pairs}
    assert frozenset({"COINT_A", "COINT_B"}) in found

    planted = next(p for p in pairs if {p.y_ticker, p.x_ticker} == {"COINT_A", "COINT_B"})
    assert planted.same_sector
    assert planted.q > 0

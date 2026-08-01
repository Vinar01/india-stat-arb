"""Cointegrated pair selection and Kalman-filtered pair trading signals.

Pipeline
--------
1. Cheap O(n^2) pre-screen over all pairs (correlation of returns) to shortlist
   candidates. This is the computational bottleneck the C++ engine accelerates.
2. Engle-Granger cointegration test on the shortlist only.
3. Benjamini-Hochberg FDR correction across the shortlist.
4. Kalman-filtered hedge ratio on survivors, giving the trading signal.

Why FDR correction at the *selection* stage
-------------------------------------------
Testing ~125,000 pairs at alpha=0.05 yields ~6,000 false "cointegrated" pairs by
chance alone even if no pair is truly cointegrated. Reporting a good backtest
built on such a selection would be measuring luck. Benjamini-Hochberg controls
the expected fraction of false discoveries among those selected, which is exactly
the quantity that matters here — the alternative, Bonferroni, controls the
probability of *any* false positive and is far too strict for a screening step.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from src.signals.kalman_filter import calibrate_q, kalman_filter_beta, ols_initialisation


@dataclass(frozen=True)
class Pair:
    """A cointegrated pair and the parameters governing its filter."""

    y_ticker: str          # dependent leg
    x_ticker: str          # independent leg
    beta0: float
    p0: float
    r: float
    q: float
    eg_pvalue: float
    distance: float        # normalised price distance from the pre-screen
    same_sector: bool


def prescreen_pairs(
    prices: pd.DataFrame,
    top_n: int,
) -> list[tuple[str, str, float]]:
    """Rank all pairs by normalised price distance and keep the closest.

    Uses the Gatev, Goetzmann & Rouwenhorst (2006) distance method: normalise each
    log price path to start at zero, then score pairs by the sum of squared
    deviations between the two paths. Small distance means the two prices have
    tracked each other *in levels*.

    Why not return correlation
    --------------------------
    Correlated returns and cointegrated levels are different properties, and
    screening on the wrong one selects the wrong pairs. Empirically on this
    universe, the highest return-correlation pair (two cement producers, r=0.84)
    has an Engle-Granger p-value of 0.80 — the two names move together day to day
    while their price levels drift apart without bound. Distance targets exactly
    the level co-movement that cointegration formalises.

    Returns (ticker_a, ticker_b, distance), sorted by distance ascending.
    """
    clean = prices.dropna(axis=1, how="any")
    if clean.shape[1] < 2:
        return []

    log_prices = np.log(clean.to_numpy(dtype=float))
    # Normalise each path to start at zero so the comparison is about relative
    # trajectory, not the absolute price level of the two stocks.
    normalised = log_prices - log_prices[0, :]

    # SSD(i,j) = ||p_i||^2 + ||p_j||^2 - 2 <p_i, p_j>, computed as one Gram matrix.
    gram = normalised.T @ normalised
    square_norms = np.diag(gram)
    distances = square_norms[:, None] + square_norms[None, :] - 2.0 * gram
    np.fill_diagonal(distances, np.inf)

    tickers = list(clean.columns)
    iu = np.triu_indices(len(tickers), k=1)
    values = distances[iu]

    finite = np.isfinite(values)
    rows, cols, values = iu[0][finite], iu[1][finite], values[finite]

    order = np.argsort(values)[:top_n]
    return [(tickers[rows[i]], tickers[cols[i]], float(values[i])) for i in order]


def engle_granger_pvalue(y: np.ndarray, x: np.ndarray) -> float:
    """Engle-Granger two-step test: ADF on the residual of the level regression.

    Note the p-value is only asymptotically valid because the residual is itself
    estimated; this is a well-known conservatism of the two-step approach and is
    acceptable for screening, where relative ranking matters more than exact size.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    design = np.column_stack([np.ones(len(x)), x])
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ coefficients

    if not np.isfinite(residual).all() or residual.std() == 0:
        return 1.0

    try:
        # No lag augmentation beyond what AIC selects; regression="c" because the
        # residual of a level regression has no deterministic trend by construction.
        return float(adfuller(residual, autolag="AIC", regression="c")[1])
    except Exception:
        return 1.0


def benjamini_hochberg(pvalues: np.ndarray, alpha: float) -> np.ndarray:
    """Return a boolean mask of hypotheses rejected at FDR level alpha.

    Sort p-values ascending; find the largest k with p_(k) <= alpha*k/m; reject
    all hypotheses up to that rank.
    """
    pvalues = np.asarray(pvalues, dtype=float)
    m = len(pvalues)
    if m == 0:
        return np.zeros(0, dtype=bool)

    order = np.argsort(pvalues)
    ranked = pvalues[order]
    thresholds = alpha * np.arange(1, m + 1) / m

    passing = np.where(ranked <= thresholds)[0]
    mask = np.zeros(m, dtype=bool)
    if len(passing) > 0:
        mask[order[: passing[-1] + 1]] = True
    return mask


def select_pairs(
    formation_prices: pd.DataFrame,
    sectors: pd.Series,
    prescreen_top_n: int,
    alpha: float,
    calibrate_q_range: tuple[float, float] = (-9.0, -3.0),
    q_points: int = 25,
) -> list[Pair]:
    """Full selection pipeline over one formation window.

    Uses log prices throughout: a stable ratio between two stocks is a linear
    relationship in logs, which also keeps the regression scale-free across very
    different price levels.
    """
    candidates = prescreen_pairs(formation_prices, prescreen_top_n)
    if not candidates:
        return []

    log_prices = np.log(formation_prices)

    tested = []
    for ticker_a, ticker_b, distance in candidates:
        y = log_prices[ticker_a].to_numpy()
        x = log_prices[ticker_b].to_numpy()
        if not (np.isfinite(y).all() and np.isfinite(x).all()):
            continue
        tested.append((ticker_a, ticker_b, distance, engle_granger_pvalue(y, x)))

    if not tested:
        return []

    pvalues = np.array([t[3] for t in tested])
    selected = benjamini_hochberg(pvalues, alpha)

    pairs = []
    for (ticker_a, ticker_b, distance, pvalue), is_selected in zip(tested, selected):
        if not is_selected:
            continue

        y = log_prices[ticker_a].to_numpy()
        x = log_prices[ticker_b].to_numpy()

        beta0, p0, r = ols_initialisation(x, y)
        q, _ = calibrate_q(x, y, r=r, beta0=beta0, p0=p0,
                           log10_range=calibrate_q_range, n_points=q_points)

        pairs.append(Pair(
            y_ticker=ticker_a, x_ticker=ticker_b,
            beta0=beta0, p0=p0, r=r, q=q,
            eg_pvalue=float(pvalue), distance=float(distance),
            same_sector=bool(sectors.get(ticker_a) == sectors.get(ticker_b)),
        ))

    return pairs


def compute_pair_signals(
    pairs: list[Pair],
    prices: pd.DataFrame,
    as_of: pd.Timestamp,
    lookback: int,
) -> pd.DataFrame:
    """Evaluate each pair's standardised innovation as of a decision date.

    The filter is re-run over the trailing window ending at `as_of`, using only
    data available on that date. The signal is the final standardised innovation.
    """
    history = prices.loc[:as_of].tail(lookback)
    log_prices = np.log(history)

    records = []
    for pair in pairs:
        if pair.y_ticker not in log_prices.columns or pair.x_ticker not in log_prices.columns:
            continue

        y = log_prices[pair.y_ticker].to_numpy()
        x = log_prices[pair.x_ticker].to_numpy()
        if not (np.isfinite(y).all() and np.isfinite(x).all()) or len(y) < 30:
            continue

        result = kalman_filter_beta(x, y, q=pair.q, r=pair.r, beta0=pair.beta0, p0=pair.p0)
        z = result.standardised_innovation[-1]
        if not np.isfinite(z):
            continue

        records.append({
            "pair": f"{pair.y_ticker}|{pair.x_ticker}",
            "y_ticker": pair.y_ticker,
            "x_ticker": pair.x_ticker,
            "z_score": float(z),
            "beta": float(result.beta[-1]),
            "beta_drift": float(abs(result.beta[-1] - pair.beta0)),
            "eg_pvalue": pair.eg_pvalue,
            "distance": pair.distance,
            "same_sector": pair.same_sector,
        })

    return pd.DataFrame(records).set_index("pair") if records else pd.DataFrame(
        columns=["y_ticker", "x_ticker", "z_score", "beta", "beta_drift",
                 "eg_pvalue", "distance", "same_sector"]
    )

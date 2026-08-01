"""Signal generation across the walk-forward path.

Produces, for every rebalance date, one row per candidate trade from either
signal family, carrying:

  * the signal's direction and strength,
  * the features the meta-model needs,
  * enough information to compute the trade's realised P&L path for labelling.

Everything here is computed from a trailing window ending on the decision date,
so a row dated t could have been produced on the evening of day t.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.clean import Panel
from src.factors.pca import fit_factor_model, select_n_components
from src.signals.kalman_filter import kalman_filter_beta
from src.signals.kalman_pairs import Pair, select_pairs
from src.signals.ou_residual import compute_ou_signals


@dataclass
class SignalInstance:
    """One candidate trade at one point in time."""

    date: pd.Timestamp
    family: str            # "ou" or "pair"
    key: str               # ticker, or "y|x" for a pair
    direction: int         # +1 long the spread, -1 short it
    strength: float        # |signal| in sigma units
    features: dict


def rebalance_dates(index: pd.DatetimeIndex, start: str, end: str,
                    frequency_days: int) -> pd.DatetimeIndex:
    """Trading days on which the book is rebalanced."""
    window = index[(index >= start) & (index <= end)]
    return window[::frequency_days]


def eligible_tickers(panel: Panel, as_of: pd.Timestamp, lookback: int) -> pd.Index:
    """Names with complete, tradeable data over the trailing window."""
    window_eligible = panel.eligible.loc[:as_of].tail(lookback)
    window_returns = panel.returns.loc[:as_of].tail(lookback)
    window_close = panel.close.loc[:as_of].tail(lookback)

    if len(window_eligible) < lookback:
        return pd.Index([])

    mask = (window_eligible.all(axis=0)
            & window_returns.notna().all(axis=0)
            & window_close.notna().all(axis=0))
    return mask[mask].index


def generate_ou_signals(
    panel: Panel,
    as_of: pd.Timestamp,
    lookback: int,
    n_component_candidates: list[int],
    min_half_life: float,
    max_half_life: float,
    entry_threshold: float,
    df_alpha: float = 0.05,
) -> tuple[list[SignalInstance], pd.DataFrame]:
    """Family A signals as of one date, plus the factor betas used.

    The betas are returned so the caller can compute the *residual* forward
    return — the actual P&L of a factor-hedged mean-reversion trade — rather than
    the raw stock return, which would conflate the trade with market direction.
    """
    tickers = eligible_tickers(panel, as_of, lookback)
    if len(tickers) < 20:
        return [], pd.DataFrame()

    window = panel.returns.loc[:as_of].tail(lookback)[tickers]

    n_components = select_n_components(window, n_component_candidates)
    model = fit_factor_model(window, n_components)

    signals = compute_ou_signals(model.residuals, min_half_life, max_half_life)
    if signals.empty:
        return [], model.betas

    instances = []
    for ticker, row in signals.iterrows():
        s = float(row["s_score"])
        if abs(s) < entry_threshold:
            continue

        instances.append(SignalInstance(
            date=as_of, family="ou", key=ticker,
            direction=-int(np.sign(s)),   # rich residual -> short it
            strength=abs(s),
            features={
                "abs_signal": abs(s),
                "half_life": float(row["half_life"]),
                "kappa": float(row["kappa"]),
                "sigma_eq": float(row["sigma_eq"]),
                "fit_r_squared": float(row["ou_r_squared"]),
                "factor_r_squared": float(model.r_squared.get(ticker, np.nan)),
                "is_pair": 0.0,
                "same_sector": 0.0,
                "beta_drift": 0.0,
            },
        ))

    return instances, model.betas


def generate_pair_signals(
    panel: Panel,
    as_of: pd.Timestamp,
    pairs: list[Pair],
    lookback: int,
    entry_threshold: float,
) -> list[SignalInstance]:
    """Family B signals as of one date, using a standing list of selected pairs."""
    history = panel.close.loc[:as_of].tail(lookback)
    log_prices = np.log(history)

    instances = []
    for pair in pairs:
        if pair.y_ticker not in log_prices.columns or pair.x_ticker not in log_prices.columns:
            continue

        y = log_prices[pair.y_ticker].to_numpy()
        x = log_prices[pair.x_ticker].to_numpy()
        if not (np.isfinite(y).all() and np.isfinite(x).all()) or len(y) < 30:
            continue

        result = kalman_filter_beta(x, y, q=pair.q, r=pair.r, beta0=pair.beta0, p0=pair.p0)
        z = float(result.standardised_innovation[-1])
        beta = float(result.beta[-1])

        if not np.isfinite(z) or abs(z) < entry_threshold:
            continue

        instances.append(SignalInstance(
            date=as_of, family="pair", key=f"{pair.y_ticker}|{pair.x_ticker}",
            direction=-int(np.sign(z)),   # spread above prediction -> short it
            strength=abs(z),
            features={
                "abs_signal": abs(z),
                "half_life": np.nan,
                "kappa": np.nan,
                "sigma_eq": float(np.sqrt(result.innovation_variance[-1])),
                "fit_r_squared": np.nan,
                "factor_r_squared": np.nan,
                "is_pair": 1.0,
                "same_sector": float(pair.same_sector),
                "beta_drift": abs(beta - pair.beta0),
                "eg_pvalue": pair.eg_pvalue,
                "kalman_beta": beta,
            },
        ))

    return instances


def refresh_pairs(
    panel: Panel,
    as_of: pd.Timestamp,
    lookback: int,
    prescreen_top_n: int,
    alpha: float,
    q_points: int = 25,
    q_log10_range: tuple[float, float] = (-9.0, -3.0),
) -> list[Pair]:
    """Re-run pair selection on the trailing formation window."""
    tickers = eligible_tickers(panel, as_of, lookback)
    if len(tickers) < 20:
        return []

    prices = panel.close.loc[:as_of].tail(lookback)[tickers]
    return select_pairs(
        formation_prices=prices, sectors=panel.sectors,
        prescreen_top_n=prescreen_top_n, alpha=alpha,
        calibrate_q_range=q_log10_range, q_points=q_points,
    )


def ou_trade_pnl_path(
    panel: Panel,
    ticker: str,
    betas: pd.DataFrame,
    factor_returns_forward: pd.DataFrame,
    start: pd.Timestamp,
    horizon: int,
) -> pd.Series:
    """Forward residual return path of a factor-hedged single-stock trade.

    Betas are frozen at their formation values, which is what a real hedge does
    between rebalances — re-estimating them with future data would be lookahead.
    """
    forward_returns = panel.returns.loc[start:, ticker].iloc[: horizon + 1]
    if ticker not in betas.index or forward_returns.empty:
        return pd.Series(dtype=float)

    beta_row = betas.loc[ticker]
    factors = factor_returns_forward.reindex(forward_returns.index).fillna(0.0)
    hedge = factors.to_numpy() @ beta_row.to_numpy()

    return (forward_returns - pd.Series(hedge, index=forward_returns.index)).cumsum()


def pair_trade_pnl_path(
    panel: Panel,
    y_ticker: str,
    x_ticker: str,
    beta: float,
    start: pd.Timestamp,
    horizon: int,
) -> pd.Series:
    """Forward path of the pair spread, log(P_y) - beta*log(P_x)."""
    prices = panel.close.loc[start:, [y_ticker, x_ticker]].iloc[: horizon + 1]
    if prices.empty or prices.isna().any().any():
        return pd.Series(dtype=float)

    log_prices = np.log(prices)
    spread = log_prices[y_ticker] - beta * log_prices[x_ticker]
    return spread - spread.iloc[0]


def instances_to_frame(instances: list[SignalInstance]) -> pd.DataFrame:
    """Flatten signal instances into a feature table."""
    if not instances:
        return pd.DataFrame()

    rows = []
    for instance in instances:
        row = {
            "date": instance.date,
            "family": instance.family,
            "key": instance.key,
            "direction": instance.direction,
            "strength": instance.strength,
        }
        row.update(instance.features)
        rows.append(row)

    return pd.DataFrame(rows)


META_FEATURES = [
    "abs_signal", "half_life", "kappa", "sigma_eq", "fit_r_squared",
    "factor_r_squared", "is_pair", "same_sector", "beta_drift",
]

"""Volatility targeting: the *scale* decision, kept separate from portfolio shape.

A fixed-notional long/short book has volatility that swings with the market. In a
calm regime it under-uses risk capital; in a crisis it takes far more risk than
intended, which is exactly when losses compound. Scaling gross exposure by
forecast volatility keeps realised risk near a chosen target.

    L_t = target_vol / sigma_hat_t,   capped at max_leverage

The forecast uses an EWMA of squared returns (RiskMetrics, lambda = 0.94 for
daily data). The estimate is deliberately lagged one day: leverage applied on
day t may only use information through t-1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def ewma_volatility(returns: pd.Series, lam: float = 0.94,
                    annualise: bool = True) -> pd.Series:
    """Exponentially weighted volatility forecast.

        sigma^2_t = lambda * sigma^2_{t-1} + (1 - lambda) * r^2_{t-1}

    Note the r^2_{t-1}: the forecast *for* day t uses returns only up to t-1, so
    the series can be used directly for sizing without introducing lookahead.
    """
    returns = returns.astype(float)
    squared = returns.pow(2).shift(1)

    variance = squared.ewm(alpha=1.0 - lam, adjust=False).mean()
    volatility = np.sqrt(variance)

    return volatility * np.sqrt(TRADING_DAYS) if annualise else volatility


def leverage_from_volatility(
    forecast_vol: pd.Series,
    target_vol: float,
    max_leverage: float,
    vol_floor: float,
) -> pd.Series:
    """Convert a volatility forecast into a gross-exposure multiplier.

    `vol_floor` prevents an unrealistically calm forecast from producing enormous
    leverage; `max_leverage` is the hard cap that actually binds in quiet regimes.
    """
    safe_vol = forecast_vol.clip(lower=vol_floor)
    leverage = target_vol / safe_vol

    return leverage.clip(upper=max_leverage).fillna(0.0)


def apply_vol_target(
    strategy_returns: pd.Series,
    target_vol: float,
    max_leverage: float,
    vol_floor: float,
    lam: float = 0.94,
) -> tuple[pd.Series, pd.Series]:
    """Rescale a return stream to a constant volatility target.

    Returns (scaled_returns, leverage_applied).
    """
    forecast = ewma_volatility(strategy_returns, lam=lam)
    leverage = leverage_from_volatility(forecast, target_vol, max_leverage, vol_floor)

    return strategy_returns * leverage, leverage

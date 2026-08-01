"""Portfolio performance and risk metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def annualised_return(returns: pd.Series) -> float:
    """Geometric annualised return, so compounding is handled correctly."""
    returns = returns.dropna()
    if len(returns) == 0:
        return np.nan
    total_growth = float((1.0 + returns).prod())
    if total_growth <= 0:
        return -1.0
    return total_growth ** (TRADING_DAYS / len(returns)) - 1.0


def annualised_volatility(returns: pd.Series) -> float:
    return float(returns.dropna().std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, risk_free_annual: float = 0.0) -> float:
    """Annualised Sharpe ratio.

    Pass `risk_free_annual = 0` for a dollar-neutral long/short book. Its return
    series is already a spread: the cash collateral earns the risk-free rate
    separately, so subtracting the risk-free rate again double-counts it. In
    India, where the risk-free rate is ~6%, doing so turns a flat market-neutral
    strategy into an apparent -6%/vol Sharpe, which is an artefact rather than a
    result. The rate should only be subtracted from a directional, fully-invested
    series such as the long-only benchmark.
    """
    returns = returns.dropna()
    if len(returns) < 2:
        return np.nan
    excess = returns - risk_free_annual / TRADING_DAYS
    sd = excess.std(ddof=1)
    if sd == 0:
        return np.nan
    return float(excess.mean() / sd * np.sqrt(TRADING_DAYS))


def sortino_ratio(returns: pd.Series, risk_free_annual: float = 0.0) -> float:
    """Like Sharpe but penalising only downside deviation."""
    returns = returns.dropna()
    if len(returns) < 2:
        return np.nan
    excess = returns - risk_free_annual / TRADING_DAYS
    downside = excess[excess < 0]
    if len(downside) < 2:
        return np.nan
    downside_sd = np.sqrt((downside ** 2).mean())
    if downside_sd == 0:
        return np.nan
    return float(excess.mean() / downside_sd * np.sqrt(TRADING_DAYS))


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough decline of the compounded equity curve."""
    returns = returns.dropna()
    if len(returns) == 0:
        return np.nan
    equity = (1.0 + returns).cumprod()
    return float((equity / equity.cummax() - 1.0).min())


def calmar_ratio(returns: pd.Series) -> float:
    drawdown = max_drawdown(returns)
    if not np.isfinite(drawdown) or drawdown == 0:
        return np.nan
    return float(annualised_return(returns) / abs(drawdown))


def value_at_risk(returns: pd.Series, alpha: float = 0.05) -> float:
    """Historical VaR: the loss not exceeded with probability 1-alpha."""
    returns = returns.dropna()
    if len(returns) == 0:
        return np.nan
    return float(np.quantile(returns, alpha))


def conditional_var(returns: pd.Series, alpha: float = 0.05) -> float:
    """Expected shortfall: mean loss conditional on breaching VaR.

    More informative than VaR for a strategy exposed to crowded-unwind risk,
    because it describes how bad the tail actually is rather than only where it
    starts.
    """
    returns = returns.dropna()
    if len(returns) == 0:
        return np.nan
    threshold = np.quantile(returns, alpha)
    tail = returns[returns <= threshold]
    return float(tail.mean()) if len(tail) else np.nan


def hit_rate(returns: pd.Series) -> float:
    returns = returns.dropna()
    return float((returns > 0).mean()) if len(returns) else np.nan


def turnover_annualised(weights: pd.DataFrame) -> float:
    """Average annual one-way turnover implied by the weight path."""
    if len(weights) < 2:
        return np.nan
    daily = weights.diff().abs().sum(axis=1).mean()
    return float(daily * TRADING_DAYS)


def summarise(returns: pd.Series, risk_free_annual: float = 0.0,
              name: str = "strategy") -> pd.Series:
    """One-row performance summary."""
    return pd.Series(
        {
            "ann_return": annualised_return(returns),
            "ann_vol": annualised_volatility(returns),
            "sharpe": sharpe_ratio(returns, risk_free_annual),
            "sortino": sortino_ratio(returns, risk_free_annual),
            "max_drawdown": max_drawdown(returns),
            "calmar": calmar_ratio(returns),
            "var_5pct": value_at_risk(returns, 0.05),
            "cvar_5pct": conditional_var(returns, 0.05),
            "hit_rate": hit_rate(returns),
            "n_days": int(returns.dropna().shape[0]),
        },
        name=name,
    )

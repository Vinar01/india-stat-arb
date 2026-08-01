"""Walk-forward backtest engine.

Timing convention
-----------------
Getting this wrong is the most common way a backtest invents profit, so it is
stated explicitly and enforced by a test.

    signal date t   -> all information through the close of day t
    execution       -> at the close of day t + execution_lag  (default 1 day)
    first P&L       -> the return of day t + execution_lag + 1

So weights computed on day t are shifted forward by (execution_lag + 1) before
being multiplied by returns. With the default lag this means a signal computed
from Monday's close is executed at Tuesday's close and first earns Wednesday's
return — a full day of implementation slack.

Between rebalances the weight vector is held constant (forward-filled), which is
what actually happens in a book that only trades on rebalance dates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.backtest.costs import CostParams, compute_trade_costs, futures_roll_cost


@dataclass
class BacktestResult:
    """Everything needed to evaluate and audit one strategy run."""

    returns: pd.Series               # net daily portfolio returns
    gross_returns: pd.Series         # before costs
    weights: pd.DataFrame            # target weights by signal date
    costs: pd.Series                 # cost drag by date, in return units
    leverage: pd.Series = field(default_factory=pd.Series)
    diagnostics: dict = field(default_factory=dict)

    @property
    def equity_curve(self) -> pd.Series:
        return (1.0 + self.returns.fillna(0.0)).cumprod()


def run_backtest(
    target_weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    cost_params: CostParams,
    capital: float,
    adv: pd.DataFrame | None = None,
    volatility: pd.DataFrame | None = None,
    execution_lag: int = 1,
    roll_frequency_days: int = 21,
) -> BacktestResult:
    """Turn a path of target weights into a realised net return series.

    `target_weights` is indexed by signal date and need only contain rows on
    rebalance dates; it is forward-filled onto the full return calendar.
    """
    calendar = asset_returns.index
    tickers = asset_returns.columns

    weights = target_weights.reindex(columns=tickers).fillna(0.0)
    held = weights.reindex(calendar).ffill().fillna(0.0)

    # The one line that enforces the timing convention above.
    effective = held.shift(execution_lag + 1).fillna(0.0)

    gross_returns = (effective * asset_returns.fillna(0.0)).sum(axis=1)

    cost_series = _compute_cost_series(
        held=held,
        calendar=calendar,
        capital=capital,
        adv=adv,
        volatility=volatility,
        cost_params=cost_params,
        execution_lag=execution_lag,
        roll_frequency_days=roll_frequency_days,
    )

    net_returns = gross_returns - cost_series

    return BacktestResult(
        returns=net_returns,
        gross_returns=gross_returns,
        weights=weights,
        costs=cost_series,
        diagnostics={
            "total_cost_drag": float(cost_series.sum()),
            "mean_gross_exposure": float(effective.abs().sum(axis=1).mean()),
            "mean_net_exposure": float(effective.sum(axis=1).mean()),
            "mean_n_positions": float((effective != 0).sum(axis=1).mean()),
        },
    )


def _compute_cost_series(
    held: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    capital: float,
    adv: pd.DataFrame | None,
    volatility: pd.DataFrame | None,
    cost_params: CostParams,
    execution_lag: int,
    roll_frequency_days: int,
) -> pd.Series:
    """Trading costs and futures roll costs, expressed as a drag on returns.

    Costs are charged on the day the trade actually executes, not the day the
    signal was generated.
    """
    costs = pd.Series(0.0, index=calendar)
    changes = held.diff().abs().sum(axis=1)
    trade_dates = changes[changes > 1e-9].index

    previous = pd.Series(0.0, index=held.columns)

    for date in trade_dates:
        target = held.loc[date]

        adv_row = (adv.loc[date] if adv is not None and date in adv.index
                   else pd.Series(np.inf, index=held.columns))
        vol_row = (volatility.loc[date] if volatility is not None and date in volatility.index
                   else pd.Series(0.0, index=held.columns))

        total_cost, _ = compute_trade_costs(
            previous_weights=previous, target_weights=target,
            capital=capital, adv=adv_row, volatility=vol_row, params=cost_params,
        )

        position = calendar.get_loc(date)
        execution_position = min(position + execution_lag, len(calendar) - 1)
        costs.iloc[execution_position] += total_cost / capital

        previous = target

    # Single-stock futures expire monthly, so a standing short must be rolled.
    roll_dates = calendar[::roll_frequency_days]
    for date in roll_dates:
        short_weights = held.loc[date]
        roll = futures_roll_cost(short_weights, capital, cost_params)
        if roll > 0:
            costs.loc[date] += roll / capital

    return costs


def equal_weight_benchmark(asset_returns: pd.DataFrame,
                           eligible: pd.DataFrame | None = None) -> pd.Series:
    """Equal-weighted long-only benchmark, rebalanced daily.

    The honest reference point: any long/short strategy has to justify itself
    against simply owning the universe.
    """
    if eligible is not None:
        masked = asset_returns.where(eligible.reindex_like(asset_returns).fillna(False))
    else:
        masked = asset_returns

    return masked.mean(axis=1, skipna=True).fillna(0.0)

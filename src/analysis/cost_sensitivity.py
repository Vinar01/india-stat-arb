"""Cost sensitivity and break-even analysis.

"The strategy lost money" and "the strategy has an edge too small to survive
costs" are different findings with different implications, and the difference is
measurable. This module answers: at what cost level does each signal break even,
and how far is that from what execution actually costs?

Institutionally this is the capacity question. A signal with a 70 bps/year gross
edge and a 74 bps/year cost bill is not worthless — it is a signal that needs
either lower turnover, cheaper execution, or a larger book to amortise fixed
costs. A signal with a negative gross edge cannot be fixed by any of those.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def breakeven_cost_bps(
    gross_annual_return: float,
    turnover_per_rebalance: float,
    rebalances_per_year: float,
) -> float:
    """Round-trip cost, in basis points, at which the strategy nets zero.

    Annual cost = turnover_per_rebalance * rebalances_per_year * cost_bps,
    so break-even is where that equals the gross return.
    """
    annual_turnover = turnover_per_rebalance * rebalances_per_year
    if annual_turnover <= 0:
        return np.nan
    return float(gross_annual_return / annual_turnover * 1e4)


def cost_sweep(
    gross_returns: pd.Series,
    turnover_per_rebalance: float,
    rebalances_per_year: float,
    cost_levels_bps: list[float],
) -> pd.DataFrame:
    """Net performance across a range of assumed round-trip costs.

    Shows how conclusions depend on the cost assumption, which is the single
    least certain input in the whole backtest — statutory rates are exact but
    slippage and impact are estimates.
    """
    gross_annual = float(gross_returns.mean() * 252)
    gross_vol = float(gross_returns.std(ddof=1) * np.sqrt(252))
    annual_turnover = turnover_per_rebalance * rebalances_per_year

    rows = []
    for cost_bps in cost_levels_bps:
        annual_cost = annual_turnover * cost_bps * 1e-4
        net = gross_annual - annual_cost
        rows.append({
            "cost_bps": cost_bps,
            "annual_cost": annual_cost,
            "net_return": net,
            "net_sharpe": net / gross_vol if gross_vol > 0 else np.nan,
        })

    return pd.DataFrame(rows)


def summarise_capacity(
    results: dict[str, dict],
    rebalances_per_year: float = 52.0,
) -> pd.DataFrame:
    """Break-even cost per strategy variant, against the modelled cost level.

    `results` maps variant name to a dict with `gross_ann_return`,
    `turnover_per_rebalance`, and `realised_cost_bps`.
    """
    rows = []
    for name, data in results.items():
        gross = data.get("gross_ann_return", np.nan)
        turnover = data.get("turnover_per_rebalance", np.nan)
        breakeven = breakeven_cost_bps(gross, turnover, rebalances_per_year)
        realised = data.get("realised_cost_bps", np.nan)

        rows.append({
            "variant": name,
            "gross_ann_return_pct": gross * 100,
            "annual_turnover": turnover * rebalances_per_year,
            "breakeven_cost_bps": breakeven,
            "modelled_cost_bps": realised,
            # >1 means the edge survives modelled costs with room to spare.
            "cost_coverage_ratio": breakeven / realised
            if realised and np.isfinite(realised) and realised > 0 else np.nan,
        })

    return pd.DataFrame(rows).set_index("variant")

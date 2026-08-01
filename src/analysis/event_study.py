"""Event studies around known Indian market stress episodes.

A single aggregate Sharpe ratio hides the question that actually matters for a
mean-reversion book: what happened when the market broke? Convergence strategies
characteristically make small steady gains and then give them back at once, so
behaviour during specific crises is more informative than the average.

The dates below are chosen because each stresses the strategy differently:

  demonetisation  — a domestic liquidity shock with no global analogue
  ilfs            — a credit event that repriced an entire sector (NBFCs)
  covid_crash     — a correlated collapse in which nearly everything fell together
  adani_hindenburg— a single-group shock, the case where a pair leg can break
                    permanently rather than converge
  election_2024   — a one-day repricing on an unexpected election result

The Adani episode is the sharpest test: a short-seller report permanently
repriced one group of names, so any pair with an Adani leg had its cointegrating
relationship broken rather than stretched. That is exactly the failure mode the
meta-labelling layer is supposed to reduce.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EVENTS = {
    "demonetisation": "2016-11-09",
    "ilfs_credit_crisis": "2018-09-21",
    "covid_crash": "2020-03-23",
    "adani_hindenburg": "2023-01-27",
    "election_2024": "2024-06-04",
}


def event_window_performance(
    returns: pd.Series,
    event_date: str,
    days_before: int = 10,
    days_after: int = 20,
) -> dict[str, float]:
    """Cumulative performance in a window bracketing one event."""
    returns = returns.dropna()
    if returns.empty:
        return {}

    index = returns.index
    position = index.get_indexer([pd.Timestamp(event_date)], method="nearest")[0]

    start = max(position - days_before, 0)
    end = min(position + days_after + 1, len(returns))
    window = returns.iloc[start:end]
    if window.empty:
        return {}

    before = returns.iloc[start:position]
    after = returns.iloc[position:end]
    equity = (1.0 + window).cumprod()

    return {
        "event_date": str(index[position].date()),
        "return_before": float((1.0 + before).prod() - 1.0) if len(before) else np.nan,
        "return_after": float((1.0 + after).prod() - 1.0) if len(after) else np.nan,
        "return_window": float(equity.iloc[-1] - 1.0),
        "max_drawdown_window": float((equity / equity.cummax() - 1.0).min()),
        "worst_day": float(window.min()),
        "vol_window_ann": float(window.std(ddof=1) * np.sqrt(252)),
    }


def run_event_studies(
    strategy_returns: dict[str, pd.Series],
    days_before: int = 10,
    days_after: int = 20,
) -> pd.DataFrame:
    """Event-window performance for every strategy variant, tidied for reporting."""
    rows = []
    for event_name, event_date in EVENTS.items():
        for strategy_name, returns in strategy_returns.items():
            stats = event_window_performance(returns, event_date, days_before, days_after)
            if stats:
                rows.append({"event": event_name, "strategy": strategy_name, **stats})

    return pd.DataFrame(rows)


def regime_conditional_performance(
    returns: pd.Series,
    regime_probabilities: pd.DataFrame,
    turbulent_threshold: float = 0.5,
) -> pd.DataFrame:
    """Split performance by the regime the model believed it was in.

    Uses the filtered (causal) probabilities, so this describes what the strategy
    did when it *thought* conditions were turbulent — not what it did during
    periods labelled turbulent with hindsight.
    """
    turbulent_column = regime_probabilities.columns[-1]
    aligned = pd.concat(
        [returns.rename("ret"), regime_probabilities[turbulent_column].rename("p_turbulent")],
        axis=1, join="inner",
    ).dropna()

    if aligned.empty:
        return pd.DataFrame()

    is_turbulent = aligned["p_turbulent"] >= turbulent_threshold

    rows = []
    for label, mask in (("calm", ~is_turbulent), ("turbulent", is_turbulent)):
        subset = aligned.loc[mask, "ret"]
        if len(subset) < 5:
            continue
        rows.append({
            "regime": label,
            "n_days": int(len(subset)),
            "share_of_days": float(mask.mean()),
            "ann_return": float(subset.mean() * 252),
            "ann_vol": float(subset.std(ddof=1) * np.sqrt(252)),
            "sharpe": float(subset.mean() / subset.std(ddof=1) * np.sqrt(252))
            if subset.std(ddof=1) > 0 else np.nan,
            "hit_rate": float((subset > 0).mean()),
        })

    return pd.DataFrame(rows)

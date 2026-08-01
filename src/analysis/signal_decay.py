"""Signal predictive-power diagnostics.

Backtest P&L conflates the signal with portfolio construction, costs, and
constraints. When a strategy loses money, this module answers the prior
question: does the raw signal carry information about forward returns at all?

For a mean-reversion signal the sign is the whole claim. A high s-score means
the residual is rich and should fall, so the correlation between the s-score and
the forward return must be **negative**. A correlation near zero means no edge;
a positive one means the residual continued in its direction — momentum — and the
strategy is systematically on the wrong side.

Reporting this separately per sub-period matters because an edge that exists in
one regime and vanishes in another is a different finding from one that never
existed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def information_coefficient(
    signal: pd.Series,
    forward_return: pd.Series,
    method: str = "spearman",
) -> dict[str, float]:
    """Correlation between a signal and subsequent returns, with a p-value.

    Spearman by default: it is rank-based and therefore robust to the fat tails
    of equity returns, which can let a handful of observations dominate a
    Pearson correlation.
    """
    aligned = pd.concat([signal.rename("signal"),
                         forward_return.rename("forward")], axis=1).dropna()
    if len(aligned) < 30:
        return {"ic": np.nan, "p_value": np.nan, "n": len(aligned)}

    if method == "spearman":
        correlation, p_value = stats.spearmanr(aligned["signal"], aligned["forward"])
    else:
        correlation, p_value = stats.pearsonr(aligned["signal"], aligned["forward"])

    return {"ic": float(correlation), "p_value": float(p_value), "n": int(len(aligned))}


def quantile_forward_returns(
    signal: pd.Series,
    forward_return: pd.Series,
    n_buckets: int = 5,
) -> pd.DataFrame:
    """Mean forward return by signal quantile.

    A working mean-reversion signal produces a monotonically *decreasing*
    profile: the cheapest residuals earn the most. A monotonically increasing
    profile is momentum.
    """
    aligned = pd.concat([signal.rename("signal"),
                         forward_return.rename("forward")], axis=1).dropna()
    if len(aligned) < n_buckets * 10:
        return pd.DataFrame()

    aligned["bucket"] = pd.qcut(aligned["signal"], n_buckets,
                                labels=range(n_buckets), duplicates="drop")

    summary = aligned.groupby("bucket", observed=True)["forward"].agg(
        ["mean", "std", "count"]
    )
    summary["t_stat"] = summary["mean"] / (summary["std"] / np.sqrt(summary["count"]))
    return summary


def trade_pnl_statistics(direction: pd.Series, forward_return: pd.Series) -> dict[str, float]:
    """Per-trade P&L of acting on the signal, with a significance test.

    `direction` is +1/-1 as the strategy would trade. The t-test asks whether the
    mean per-trade P&L differs from zero; treating each trade as independent
    overstates significance somewhat, so a large p-value here is conclusive
    evidence of no edge while a small one should be read cautiously.
    """
    aligned = pd.concat([direction.rename("direction"),
                         forward_return.rename("forward")], axis=1).dropna()
    if len(aligned) < 30:
        return {}

    pnl = aligned["direction"] * aligned["forward"]
    t_stat, p_value = stats.ttest_1samp(pnl, 0.0)

    return {
        "n_trades": int(len(pnl)),
        "mean_pnl_bps": float(pnl.mean() * 1e4),
        "median_pnl_bps": float(pnl.median() * 1e4),
        "hit_rate": float((pnl > 0).mean()),
        "t_stat": float(t_stat),
        "p_value": float(p_value),
    }


def summarise_signal_quality(
    signal: pd.Series,
    direction: pd.Series,
    forward_return: pd.Series,
    label: str,
) -> pd.Series:
    """One-row verdict on whether a signal has exploitable information."""
    ic = information_coefficient(signal, forward_return)
    pnl = trade_pnl_statistics(direction, forward_return)

    return pd.Series(
        {
            "n": ic.get("n", 0),
            "ic_spearman": ic.get("ic", np.nan),
            "ic_p_value": ic.get("p_value", np.nan),
            "mean_pnl_bps": pnl.get("mean_pnl_bps", np.nan),
            "pnl_t_stat": pnl.get("t_stat", np.nan),
            "pnl_p_value": pnl.get("p_value", np.nan),
            "hit_rate": pnl.get("hit_rate", np.nan),
        },
        name=label,
    )

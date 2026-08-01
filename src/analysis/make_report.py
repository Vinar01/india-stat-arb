"""Generate report tables and figures from a completed backtest run.

Reads `results/daily_returns.csv` and produces the tables the write-up needs:
performance summary, event studies, regime-conditional performance, and the
equity-curve and drawdown figures.
"""
from __future__ import annotations

import warnings

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.analysis.cost_sensitivity import summarise_capacity  # noqa: E402
from src.analysis.event_study import (  # noqa: E402
    regime_conditional_performance,
    run_event_studies,
)
from src.backtest.metrics import sharpe_ratio, summarise  # noqa: E402
from src.backtest.significance import (  # noqa: E402
    bootstrap_difference_test,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
)
from src.config import load_config  # noqa: E402

warnings.filterwarnings("ignore")


def load_returns(results_dir) -> pd.DataFrame:
    frame = pd.read_csv(results_dir / "daily_returns.csv", index_col=0, parse_dates=True)
    return frame.dropna(how="all")


def plot_equity_curves(returns: pd.DataFrame, path) -> None:
    fig, (ax_equity, ax_drawdown) = plt.subplots(
        2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    for column in returns.columns:
        equity = (1.0 + returns[column].fillna(0.0)).cumprod()
        style = "-" if column == "full" else "--"
        width = 2.0 if column == "full" else 1.1
        ax_equity.plot(equity.index, equity.to_numpy(), style, linewidth=width, label=column)
        drawdown = equity / equity.cummax() - 1.0
        ax_drawdown.plot(drawdown.index, drawdown.to_numpy(), style, linewidth=width)

    ax_equity.set_ylabel("Growth of 1")
    ax_equity.set_title("Out-of-sample equity curves, net of costs")
    ax_equity.legend(loc="upper left", fontsize=9)
    ax_equity.grid(alpha=0.3)

    ax_drawdown.set_ylabel("Drawdown")
    ax_drawdown.set_xlabel("Date")
    ax_drawdown.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    config = load_config()
    results_dir = config.path("results")
    risk_free = config["backtest"]["risk_free_rate_annual"]

    returns = load_returns(results_dir)
    print(f"Loaded {returns.shape[1]} strategies over {returns.shape[0]} days")

    # The risk-free rate is subtracted only from the fully-invested directional
    # benchmark. A dollar-neutral book's return is already a spread; subtracting
    # it again would double-count the cash yield.
    summary = pd.DataFrame({
        name: summarise(
            returns[name],
            risk_free if name.startswith("benchmark") else 0.0,
            name,
        )
        for name in returns.columns
    }).T
    summary["psr"] = [probabilistic_sharpe_ratio(returns[c]) for c in returns.columns]
    summary["dsr"] = [deflated_sharpe_ratio(returns[c], n_trials=1000) for c in returns.columns]
    summary.to_csv(results_dir / "report_performance.csv")

    if "full" in returns.columns:
        comparisons = {
            name: bootstrap_difference_test(
                returns["full"], returns[name], sharpe_ratio,
                n_iterations=config["backtest"]["bootstrap_iterations"],
                block_size=config["backtest"]["bootstrap_block_size"],
            )
            for name in returns.columns if name != "full"
        }
        pd.DataFrame(comparisons).T.to_csv(results_dir / "report_significance.csv")

    events = run_event_studies({c: returns[c] for c in returns.columns})
    events.to_csv(results_dir / "report_event_studies.csv", index=False)

    # Capacity view: how large a round-trip cost each variant could bear before
    # its gross edge is fully consumed.
    performance_path = results_dir / "performance_summary.csv"
    if performance_path.exists():
        raw = pd.read_csv(performance_path, index_col=0)
        rebalances = 252.0 / config["portfolio"]["rebalance_frequency_days"]
        capacity = {}
        for name in raw.index:
            row = raw.loc[name]
            turnover = row.get("turnover_per_rebalance", float("nan"))
            gross = row.get("gross_ann_return", float("nan"))
            cost = row.get("cost_ann_return", float("nan"))
            if not (pd.notna(turnover) and pd.notna(gross)):
                continue
            annual_turnover = turnover * rebalances
            capacity[name] = {
                "gross_ann_return": gross,
                "turnover_per_rebalance": turnover,
                "realised_cost_bps": (cost / annual_turnover * 1e4
                                      if annual_turnover > 0 and pd.notna(cost) else float("nan")),
            }
        if capacity:
            summarise_capacity(capacity, rebalances).to_csv(
                results_dir / "report_capacity.csv"
            )

    regime_path = results_dir / "regime_probabilities.csv"
    if regime_path.exists() and "full" in returns.columns:
        probabilities = pd.read_csv(regime_path, index_col=0, parse_dates=True)
        regime_conditional_performance(returns["full"], probabilities).to_csv(
            results_dir / "report_regime_performance.csv", index=False
        )

    plot_equity_curves(returns, results_dir / "equity_curves.png")

    print("\n" + summary[["ann_return", "ann_vol", "sharpe", "max_drawdown",
                          "cvar_5pct", "psr", "dsr"]].round(3).to_string())
    print(f"\nWritten to {results_dir}")


if __name__ == "__main__":
    main()

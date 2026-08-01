"""Main entry point: run the full walk-forward research pipeline.

Stages
------
1. Prepare data.
2. Fit the regime model on training data only.
3. Walk forward over train+validation generating labelled signal instances,
   and train the meta-model on them.
4. Walk forward over the test period generating signals, scoring them with the
   meta-model, and constructing portfolios.
5. Backtest every variant, compute metrics and significance, write results.

The ablation variants exist so each component has to justify itself with a
number rather than an argument.
"""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.backtest.costs import CostParams
from src.backtest.engine import equal_weight_benchmark, run_backtest
from src.backtest.metrics import sharpe_ratio, summarise
from src.backtest.significance import (
    bootstrap_difference_test,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
)
from src.config import Config, load_config
from src.data.clean import Panel
from src.data.pipeline import prepare_data
from src.meta_label.hmm_regime import filtered_state_probabilities, fit_regime_model
from src.meta_label.labeling import triple_barrier_label
from src.meta_label.model import confidence_to_alpha, train_meta_model
from src.portfolio.optimizer import build_covariance, optimise_weights
from src.portfolio.positions import PositionBook
from src.portfolio.vol_target import apply_vol_target
from src.strategy import (
    META_FEATURES,
    generate_ou_signals,
    generate_pair_signals,
    instances_to_frame,
    ou_trade_pnl_path,
    pair_trade_pnl_path,
    rebalance_dates,
    refresh_pairs,
)

warnings.filterwarnings("ignore")


@dataclass
class StrategyVariant:
    """One configuration of the strategy, for the ablation table."""

    name: str
    use_ou: bool = True
    use_pairs: bool = True
    use_meta_label: bool = True
    use_vol_target: bool = True
    use_hysteresis: bool = True


VARIANTS = [
    StrategyVariant("full"),
    StrategyVariant("no_hysteresis", use_hysteresis=False),
    StrategyVariant("no_meta_label", use_meta_label=False),
    StrategyVariant("no_vol_target", use_vol_target=False),
    StrategyVariant("ou_only", use_pairs=False),
    StrategyVariant("pairs_only", use_ou=False),
]


def collect_signals(
    panel: Panel,
    config: Config,
    start: str,
    end: str,
    regime_probabilities: pd.DataFrame | None,
    with_labels: bool,
    quickstart: bool = False,
) -> pd.DataFrame:
    """Walk forward over a date range, emitting one row per candidate trade."""
    ou_config = config["ou_signal"]
    pair_config = config["pairs_signal"]
    factor_config = config["factors"]
    label_config = config["meta_label"]

    lookback = factor_config["lookback_days"]
    dates = rebalance_dates(panel.dates, start, end,
                            config["portfolio"]["rebalance_frequency_days"])

    pairs: list = []
    last_refresh: pd.Timestamp | None = None
    rows: list[pd.DataFrame] = []

    q_points = 6 if quickstart else pair_config["kalman"]["q_search_points"]
    prescreen_n = 200 if quickstart else pair_config["prescreen_top_n"]

    for as_of in dates:
        instances, betas = generate_ou_signals(
            panel, as_of, lookback,
            factor_config["n_component_candidates"],
            ou_config["min_half_life_days"], ou_config["max_half_life_days"],
            ou_config["entry_threshold"], ou_config.get("df_alpha", 0.05),
        )

        needs_refresh = (
            last_refresh is None
            or (as_of - last_refresh).days >= pair_config["reselection_frequency_days"]
        )
        if needs_refresh:
            pairs = refresh_pairs(
                panel, as_of, lookback, prescreen_n,
                pair_config["engle_granger_alpha"], q_points,
                tuple(pair_config["kalman"]["q_search_log10_range"]),
            )
            last_refresh = as_of

        instances += generate_pair_signals(panel, as_of, pairs, lookback,
                                           pair_config["entry_threshold"])

        frame = instances_to_frame(instances)
        if frame.empty:
            continue

        if regime_probabilities is not None:
            regime_row = regime_probabilities.reindex([as_of]).ffill()
            for column in regime_probabilities.columns:
                frame[column] = (float(regime_row[column].iloc[0])
                                 if not regime_row.empty else np.nan)

        if with_labels:
            frame = _attach_labels(frame, panel, betas, as_of, ou_config, label_config)

        rows.append(frame)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _attach_labels(frame: pd.DataFrame, panel: Panel, betas: pd.DataFrame,
                   as_of: pd.Timestamp, ou_config: dict,
                   label_config: dict) -> pd.DataFrame:
    """Label each instance by the triple-barrier outcome of its own P&L path."""
    horizon = ou_config["max_holding_days"]

    # Factor returns forward, needed to hedge the single-stock trades.
    forward_index = panel.returns.loc[as_of:].iloc[: horizon + 1].index
    factor_returns = pd.DataFrame(0.0, index=forward_index, columns=betas.columns) \
        if not betas.empty else pd.DataFrame()

    if not betas.empty:
        common = [t for t in betas.index if t in panel.returns.columns]
        forward_returns = panel.returns.loc[forward_index, common].fillna(0.0)
        # Approximate factor returns by the cross-sectional projection of the
        # realised returns onto the formation betas (least squares, per day).
        beta_matrix = betas.loc[common].to_numpy()
        try:
            pseudo_inverse = np.linalg.pinv(beta_matrix)
            factor_returns = pd.DataFrame(
                forward_returns.to_numpy() @ pseudo_inverse.T,
                index=forward_index, columns=betas.columns,
            )
        except np.linalg.LinAlgError:
            pass

    outcomes = []
    for _, row in frame.iterrows():
        if row["family"] == "ou":
            path = ou_trade_pnl_path(panel, row["key"], betas, factor_returns,
                                     as_of, horizon)
        else:
            y_ticker, x_ticker = row["key"].split("|")
            path = pair_trade_pnl_path(panel, y_ticker, x_ticker,
                                       row.get("kalman_beta", 1.0), as_of, horizon)

        sigma = row.get("sigma_eq", np.nan)
        if len(path) < 3 or not np.isfinite(sigma) or sigma <= 0:
            outcomes.append({"label": np.nan, "entry_date": as_of, "exit_date": as_of})
            continue

        label = triple_barrier_label(
            path, 0, int(row["direction"]), float(sigma),
            label_config["profit_take_sigma"], label_config["stop_loss_sigma"],
            horizon,
        )
        if label is None:
            outcomes.append({"label": np.nan, "entry_date": as_of, "exit_date": as_of})
        else:
            outcomes.append({"label": label.was_profitable,
                             "entry_date": label.entry_date,
                             "exit_date": label.exit_date})

    return pd.concat([frame.reset_index(drop=True),
                      pd.DataFrame(outcomes)], axis=1)


def build_weights(
    signals: pd.DataFrame,
    panel: Panel,
    config: Config,
    variant: StrategyVariant,
    confidence: pd.Series | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn scored signal instances into a path of target portfolio weights.

    Positions are carried across rebalances by a `PositionBook`, which applies
    entry/exit hysteresis. Without it the portfolio is rebuilt from scratch every
    week and turnover — hence cost — is roughly an order of magnitude higher for
    no informational gain.

    Returns (weights, exit_log).
    """
    portfolio_config = config["portfolio"]
    lookback = config["factors"]["lookback_days"]
    min_confidence = config["meta_label"]["min_confidence"]

    book = PositionBook(
        entry_threshold=config["ou_signal"]["entry_threshold"],
        exit_threshold=config["ou_signal"]["exit_threshold"],
        stop_threshold=config["ou_signal"]["stop_threshold"],
        max_holding_days=config["ou_signal"]["max_holding_days"],
    ) if variant.use_hysteresis else None

    weight_rows: dict[pd.Timestamp, pd.Series] = {}
    exit_rows: list[dict] = []
    rebalance_days = portfolio_config["rebalance_frequency_days"]
    previous_date: pd.Timestamp | None = None
    last_weights: pd.Series | None = None

    for as_of, group in signals.groupby("date"):
        group = group.copy()
        if not variant.use_ou:
            group = group[group["family"] != "ou"]
        if not variant.use_pairs:
            group = group[group["family"] != "pair"]
        if group.empty:
            continue

        if book is not None:
            indexed = group.set_index("key")
            indexed = indexed[~indexed.index.duplicated(keep="first")]

            book_confidence = None
            if variant.use_meta_label and confidence is not None:
                book_confidence = pd.Series(
                    confidence.reindex(group.index).to_numpy(), index=group["key"],
                )
                book_confidence = book_confidence[~book_confidence.index.duplicated()]

            elapsed = (rebalance_days if previous_date is None
                       else max(int((as_of - previous_date).days * 5 / 7), 1))
            exits = book.update(as_of, indexed, book_confidence,
                                min_confidence if variant.use_meta_label else 0.0,
                                elapsed)
            exit_rows.extend({"date": as_of, "key": e.key, "reason": e.reason}
                             for e in exits)
            previous_date = as_of

            alpha = _alpha_from_book(book, indexed, min_confidence,
                                     variant.use_meta_label)
        else:
            alpha = _alpha_from_signals(group, confidence, variant, config)

        if alpha.empty or alpha.abs().sum() == 0:
            continue

        window = panel.returns.loc[:as_of].tail(lookback)
        names = [t for t in alpha.index if t in window.columns]
        window = window[names].dropna(axis=1, how="any")
        alpha = alpha.reindex(window.columns).fillna(0.0)
        if len(alpha) < 2:
            continue

        covariance = build_covariance(window)
        shortable = panel.lot_sizes.reindex(alpha.index).notna()

        result = optimise_weights(
            alpha=alpha, covariance=covariance,
            sectors=panel.sectors, shortable=shortable,
            max_position=portfolio_config["max_position_weight"],
            max_sector_net=portfolio_config["max_sector_net_exposure"],
            max_net_exposure=portfolio_config["max_net_exposure"],
            previous_weights=last_weights,
            turnover_penalty=(portfolio_config["turnover_penalty"]
                              if variant.use_hysteresis else 0.0),
        )
        if result.succeeded and result.weights.abs().sum() > 0:
            weight_rows[as_of] = result.weights
            last_weights = result.weights

    if not weight_rows:
        return pd.DataFrame(), pd.DataFrame(exit_rows)

    weights = pd.DataFrame(weight_rows).T.fillna(0.0).sort_index()
    return weights, pd.DataFrame(exit_rows)


def _alpha_from_book(book: PositionBook, signals: pd.DataFrame,
                     min_confidence: float, use_conviction: bool) -> pd.Series:
    """Map the open position book onto per-ticker alpha.

    Mirrors `_alpha_from_signals`, but reads sizing from the book's entry state
    rather than from today's signal, so an open position is not re-sized by every
    small move in its signal.
    """
    trade_alpha = book.to_alpha(min_confidence, use_conviction)
    if trade_alpha.empty:
        return pd.Series(dtype=float)

    contributions: dict[str, float] = {}
    for key, value in trade_alpha.items():
        if not np.isfinite(value) or value == 0.0:
            continue

        position = book.positions[key]
        if position.family == "ou":
            contributions[key] = contributions.get(key, 0.0) + value
        else:
            y_ticker, x_ticker = key.split("|")
            hedge = position.metadata.get("kalman_beta", 1.0)
            hedge = float(hedge) if np.isfinite(hedge) else 1.0
            hedge = float(np.clip(hedge, -3.0, 3.0))
            contributions[y_ticker] = contributions.get(y_ticker, 0.0) + value
            contributions[x_ticker] = contributions.get(x_ticker, 0.0) - value * hedge

    series = pd.Series(contributions, dtype=float)
    maximum = series.abs().max()
    return series / maximum if maximum and np.isfinite(maximum) else series


def _alpha_from_signals(group: pd.DataFrame, confidence: pd.Series | None,
                        variant: StrategyVariant, config: Config) -> pd.Series:
    """Aggregate signal instances into a per-ticker alpha vector.

    A pair trade contributes opposite-signed alpha to its two legs, scaled by the
    hedge ratio, so the optimiser sees the relative bet rather than two unrelated
    directional views.
    """
    contributions: dict[str, float] = {}

    strength = group["strength"] * group["direction"]
    if variant.use_meta_label and confidence is not None:
        scaled = confidence_to_alpha(
            strength, confidence.reindex(group.index),
            config["meta_label"]["min_confidence"],
        )
    else:
        scaled = strength

    for position, (_, row) in enumerate(group.iterrows()):
        value = float(scaled.iloc[position])
        if not np.isfinite(value) or value == 0.0:
            continue

        if row["family"] == "ou":
            contributions[row["key"]] = contributions.get(row["key"], 0.0) + value
        else:
            y_ticker, x_ticker = row["key"].split("|")
            hedge = float(row.get("kalman_beta", 1.0))
            hedge = np.clip(hedge if np.isfinite(hedge) else 1.0, -3.0, 3.0)
            contributions[y_ticker] = contributions.get(y_ticker, 0.0) + value
            contributions[x_ticker] = contributions.get(x_ticker, 0.0) - value * hedge

    series = pd.Series(contributions, dtype=float)
    # Normalise so alpha scale is comparable across dates; the optimiser's risk
    # term is otherwise fighting a moving target.
    maximum = series.abs().max()
    return series / maximum if maximum and np.isfinite(maximum) else series


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the stat-arb research pipeline.")
    parser.add_argument("--quickstart", action="store_true")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config) if args.config else load_config()
    results_dir = config.path("results")

    print("[1/5] Preparing data ...")
    panel, market = prepare_data(config, quickstart=args.quickstart)
    print(f"      {panel.close.shape[0]} dates x {panel.close.shape[1]} tickers")

    periods = config["periods"]
    train_start = periods["train"]["start"] if not args.quickstart else "2018-06-01"
    validation_end = periods["validation"]["end"]
    test_start, test_end = periods["test"]["start"], periods["test"]["end"]
    if args.quickstart:
        validation_end, test_start, test_end = "2021-12-31", "2022-01-01", "2022-12-31"

    print("[2/5] Fitting regime model on training data ...")
    observations = market[["market_return", "india_vix"]].dropna()
    regime = fit_regime_model(
        observations.loc[:validation_end],
        config["regime_hmm"]["candidate_states"],
        config["regime_hmm"]["covariance_type"],
        config["regime_hmm"]["n_iter"],
        config["regime_hmm"]["random_state"],
    )
    regime_probabilities = filtered_state_probabilities(regime, observations)
    print(f"      selected {regime.n_states} states (BIC {regime.bic:.1f})")

    print("[3/5] Generating labelled training signals ...")
    training_signals = collect_signals(panel, config, train_start, validation_end,
                                       regime_probabilities, with_labels=True,
                                       quickstart=args.quickstart)
    training_signals = training_signals.dropna(subset=["label"])
    print(f"      {len(training_signals)} labelled instances, "
          f"{training_signals['label'].mean() * 100:.1f}% profitable")

    feature_columns = META_FEATURES + list(regime_probabilities.columns)
    meta_model = train_meta_model(
        features=training_signals.reindex(columns=feature_columns).fillna(0.0),
        labels=training_signals["label"].astype(int),
        entry_dates=training_signals["entry_date"],
        exit_dates=training_signals["exit_date"],
        params=config["meta_label"]["params"],
        n_splits=config["meta_label"]["n_cv_splits"],
        purge_days=config["meta_label"]["purge_days"],
        embargo_days=config["meta_label"]["embargo_days"],
    )
    print(f"      meta-model purged CV AUC: {meta_model.cv_auc:.4f}")

    print("[4/5] Generating out-of-sample signals ...")
    test_signals = collect_signals(panel, config, test_start, test_end,
                                   regime_probabilities, with_labels=False,
                                   quickstart=args.quickstart)
    print(f"      {len(test_signals)} candidate trades over the test period")

    confidence = meta_model.predict_confidence(
        test_signals.reindex(columns=feature_columns).fillna(0.0)
    )

    print("[5/5] Backtesting variants ...")
    cost_params = CostParams.from_config(config["costs"])
    test_returns = panel.returns.loc[test_start:test_end]
    capital = config["backtest"]["initial_capital_inr"]
    risk_free = config["backtest"]["risk_free_rate_annual"]

    adv = (panel.turnover.rolling(21, min_periods=5).mean()
           .loc[test_start:test_end])
    volatility = (panel.returns.rolling(21, min_periods=5).std()
                  .loc[test_start:test_end])

    summaries, series, turnovers = {}, {}, {}
    for variant in VARIANTS:
        weights, exit_log = build_weights(test_signals, panel, config, variant, confidence)
        if weights.empty:
            print(f"      {variant.name}: no positions generated")
            continue

        turnovers[variant.name] = float(weights.diff().abs().sum(axis=1).mean())
        if not exit_log.empty:
            exit_log.to_csv(results_dir / f"exits_{variant.name}.csv", index=False)

        result = run_backtest(weights, test_returns, cost_params, capital,
                              adv=adv, volatility=volatility)

        # Pre-leverage figures, so gross and net are comparable like with like.
        # Volatility targeting scales the net series, so quoting a levered net
        # against an unlevered gross can make net appear to exceed gross.
        pre_leverage_net = float(result.returns.mean() * 252)
        pre_leverage_gross = float(result.gross_returns.mean() * 252)

        returns = result.returns
        leverage = pd.Series(1.0, index=returns.index)
        if variant.use_vol_target:
            returns, leverage = apply_vol_target(
                returns, config["portfolio"]["target_annual_vol"],
                config["portfolio"]["max_gross_leverage"],
                config["portfolio"]["vol_floor"], config["portfolio"]["ewma_lambda"],
            )

        series[variant.name] = returns
        # Market-neutral: the series is already a spread return, so no risk-free
        # subtraction (see `sharpe_ratio`). The long-only benchmark below does
        # get the subtraction, because it is a fully-invested directional series.
        summary = summarise(returns, 0.0, variant.name)
        summary["psr"] = probabilistic_sharpe_ratio(returns)
        summary["dsr"] = deflated_sharpe_ratio(returns, n_trials=max(len(test_signals), 2))
        summary["cost_drag"] = result.diagnostics["total_cost_drag"]
        summary["mean_gross_exposure"] = result.diagnostics["mean_gross_exposure"]
        summary["turnover_per_rebalance"] = turnovers[variant.name]
        # Gross-of-cost return, so a signal with an edge that costs destroy is
        # distinguishable from a signal with no edge at all.
        summary["gross_ann_return"] = pre_leverage_gross
        summary["net_ann_return_pre_leverage"] = pre_leverage_net
        summary["cost_ann_return"] = pre_leverage_gross - pre_leverage_net
        summary["mean_leverage"] = float(leverage.mean())
        summaries[variant.name] = summary
        print(f"      {variant.name:15s} Sharpe {summary['sharpe']:6.2f}  "
              f"gross {pre_leverage_gross * 100:6.2f}%  "
              f"net {pre_leverage_net * 100:6.2f}%  "
              f"(cost {(pre_leverage_gross - pre_leverage_net) * 100:5.2f}%)  "
              f"turnover {turnovers[variant.name]:.3f}")

    benchmark = equal_weight_benchmark(test_returns, panel.eligible.loc[test_start:test_end])
    series["benchmark_equal_weight"] = benchmark
    summaries["benchmark_equal_weight"] = summarise(benchmark, risk_free, "benchmark")

    table = pd.DataFrame(summaries).T
    table.to_csv(results_dir / "performance_summary.csv")
    pd.DataFrame(series).to_csv(results_dir / "daily_returns.csv")
    meta_model.feature_importance.to_csv(results_dir / "meta_feature_importance.csv")

    if "full" in series:
        comparisons = {
            name: bootstrap_difference_test(
                series["full"], other, sharpe_ratio,
                n_iterations=config["backtest"]["bootstrap_iterations"],
                block_size=config["backtest"]["bootstrap_block_size"],
            )
            for name, other in series.items() if name != "full"
        }
        pd.DataFrame(comparisons).T.to_csv(results_dir / "significance_vs_full.csv")

    (results_dir / "run_metadata.json").write_text(json.dumps({
        "n_regime_states": regime.n_states,
        "regime_bic": regime.bic,
        "meta_cv_auc": meta_model.cv_auc,
        "n_training_instances": int(len(training_signals)),
        "n_test_instances": int(len(test_signals)),
        "test_period": [test_start, test_end],
    }, indent=2))

    print()
    print(table[["ann_return", "ann_vol", "sharpe", "max_drawdown", "dsr"]].round(3).to_string())
    print(f"\nResults written to {results_dir}")


if __name__ == "__main__":
    main()

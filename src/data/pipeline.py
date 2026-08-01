"""End-to-end data preparation: universe -> download -> clean panel."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.data.clean import Panel, build_panel, summarise_panel
from src.data.download import (
    MARKET_INDEX_TICKER,
    VIX_TICKER,
    download_prices,
    download_series,
)
from src.data.universe import build_universe


def prepare_data(config: Config, quickstart: bool = False,
                 force_refresh: bool = False) -> tuple[Panel, pd.DataFrame]:
    """Build the analysis panel plus the market-level series (index return, VIX).

    In quickstart mode only a small slice of the universe and history is used, so
    the whole pipeline can be smoke-tested in a couple of minutes.
    """
    raw_dir = config.path("raw_data")
    processed_dir = config.path("processed_data")

    universe = build_universe(raw_dir)
    start = config["periods"]["train"]["start"]
    end = config["periods"]["test"]["end"]
    suffix = "quick" if quickstart else "full"

    if quickstart:
        # Deterministic subset: most liquid names are unknown before download, so
        # take F&O-eligible names alphabetically to keep the choice reproducible.
        universe = universe[universe["fo_eligible"]].head(25).reset_index(drop=True)
        start = "2018-01-01"

    market = download_series(MARKET_INDEX_TICKER, start, end,
                             raw_dir / f"market_index_{suffix}.parquet", force_refresh)
    vix = download_series(VIX_TICKER, start, end,
                          raw_dir / f"india_vix_{suffix}.parquet", force_refresh)

    prices = download_prices(
        tickers=universe["yahoo_ticker"].tolist(),
        start=start,
        end=end,
        cache_path=raw_dir / f"prices_{suffix}.parquet",
        force_refresh=force_refresh,
    )

    calendar = pd.DatetimeIndex(pd.to_datetime(market["date"])).sort_values()

    panel = build_panel(
        prices=prices,
        universe=universe,
        trading_calendar=calendar,
        min_history_days=100 if quickstart else config["universe"]["min_history_days"],
        min_median_turnover_inr=config["universe"]["min_median_turnover_inr"],
    )

    market_data = _build_market_frame(market, vix, calendar)

    panel.close.to_parquet(processed_dir / f"close_{suffix}.parquet")
    panel.returns.to_parquet(processed_dir / f"returns_{suffix}.parquet")
    panel.eligible.to_parquet(processed_dir / f"eligible_{suffix}.parquet")
    market_data.to_parquet(processed_dir / f"market_{suffix}.parquet")
    summarise_panel(panel).to_csv(processed_dir / f"summary_{suffix}.csv")

    return panel, market_data


def _build_market_frame(market: pd.DataFrame, vix: pd.DataFrame,
                        calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Market return and VIX level on the shared calendar — the HMM's observations."""
    market = market.copy()
    market["date"] = pd.to_datetime(market["date"])
    vix = vix.copy()
    vix["date"] = pd.to_datetime(vix["date"])

    frame = pd.DataFrame(index=calendar)
    frame["market_close"] = market.set_index("date")["close"].reindex(calendar)
    frame["india_vix"] = vix.set_index("date")["close"].reindex(calendar).ffill(limit=3)
    frame["market_return"] = np.log(frame["market_close"] / frame["market_close"].shift(1))
    return frame.dropna(subset=["market_close"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the analysis data panel.")
    parser.add_argument("--quickstart", action="store_true",
                        help="Small universe and short history, for smoke tests.")
    parser.add_argument("--force-refresh", action="store_true",
                        help="Ignore caches and re-download.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config) if args.config else load_config()
    panel, market = prepare_data(config, args.quickstart, args.force_refresh)

    print(f"Panel: {panel.close.shape[0]} dates x {panel.close.shape[1]} tickers")
    print(f"Date range: {panel.dates[0].date()} .. {panel.dates[-1].date()}")
    print(f"Eligible cells: {panel.eligible.values.mean() * 100:.1f}%")
    print(f"Market frame: {market.shape[0]} rows, VIX coverage "
          f"{market['india_vix'].notna().mean() * 100:.1f}%")


if __name__ == "__main__":
    main()

"""Price and market-data download from Yahoo Finance, with on-disk caching.

Downloads are cached as parquet so the expensive network step runs once. Yahoo
throttles aggressively on large ticker lists, so requests are batched with a
pause between batches and failures are recorded rather than raised — a handful of
dead tickers out of 500 must not abort a multi-minute download.

Prices are auto-adjusted (splits and dividends) at the source. Yahoo's adjustment
handling for Indian equities is less reliable than for US large caps, so
`clean.py` re-checks for unadjusted-split artefacts independently.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import yfinance as yf

MARKET_INDEX_TICKER = "^CRSLDX"   # NIFTY 500 total-market proxy
VIX_TICKER = "^INDIAVIX"


def download_prices(
    tickers: list[str],
    start: str,
    end: str,
    cache_path: Path,
    batch_size: int = 40,
    pause_seconds: float = 1.0,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Daily adjusted OHLCV for many tickers.

    Returns a long-format frame: date, ticker, open, high, low, close, volume.
    """
    if cache_path.exists() and not force_refresh:
        return pd.read_parquet(cache_path)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    failed: list[str] = []

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        try:
            raw = yf.download(
                batch, start=start, end=end, progress=False,
                auto_adjust=True, group_by="ticker", threads=True,
            )
        except Exception:
            failed.extend(batch)
            continue

        for ticker in batch:
            sub = _extract_ticker(raw, ticker)
            if sub is None or sub.empty:
                failed.append(ticker)
                continue
            sub["ticker"] = ticker
            frames.append(sub)

        if i + batch_size < len(tickers):
            time.sleep(pause_seconds)

    if not frames:
        raise RuntimeError("No price data downloaded — check network or ticker list.")

    prices = pd.concat(frames, ignore_index=True)
    prices = prices.sort_values(["ticker", "date"], ignore_index=True)
    prices.to_parquet(cache_path, index=False)

    if failed:
        (cache_path.parent / "failed_tickers.txt").write_text("\n".join(sorted(set(failed))))

    return prices


def _extract_ticker(raw: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    """Pull one ticker out of yfinance's multi-index frame into a tidy frame."""
    if isinstance(raw.columns, pd.MultiIndex):
        if ticker not in raw.columns.get_level_values(0):
            return None
        sub = raw[ticker].copy()
    else:
        sub = raw.copy()

    sub = sub.reset_index()
    sub.columns = [str(c).lower() for c in sub.columns]
    required = {"date", "open", "high", "low", "close", "volume"}
    if not required.issubset(sub.columns):
        return None

    sub = sub[["date", "open", "high", "low", "close", "volume"]]
    return sub.dropna(subset=["close"])


def download_series(ticker: str, start: str, end: str, cache_path: Path,
                    force_refresh: bool = False) -> pd.DataFrame:
    """Daily close for a single index/series (market index, India VIX)."""
    if cache_path.exists() and not force_refresh:
        return pd.read_parquet(cache_path)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if raw.empty:
        raise RuntimeError(f"No data returned for {ticker}.")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)

    frame = raw.reset_index()[["Date", "Close"]]
    frame.columns = ["date", "close"]
    frame = frame.dropna()
    frame.to_parquet(cache_path, index=False)
    return frame

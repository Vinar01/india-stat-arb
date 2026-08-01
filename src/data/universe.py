"""Universe construction: NIFTY 500 constituents, sector map, and F&O-eligible names.

Two distinct universes matter for a long/short book in India:

* The *signal* universe (NIFTY 500) — where we look for mispricings.
* The *shortable* universe (F&O-eligible names) — India prohibits naked short
  selling and the stock-lending market is thin, so the short leg is expressed via
  single-stock futures, which exist only for F&O-approved underlyings and trade in
  fixed lot sizes.

Both NSE files are point-in-time *as of download*. NSE does not publish historical
constituent or F&O-eligibility snapshots for free, so a backtest built on them is
survivorship-biased. That bias is disclosed rather than hidden; see README.
"""
from __future__ import annotations

import io
import json
from datetime import date
from pathlib import Path

import pandas as pd
import requests

NIFTY500_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
# Note the host: `nsearchives`, not `archives`. The latter silently serves a PDF
# for this path, which parses as garbage rather than failing loudly.
FO_LOTS_URL = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept": "text/csv,*/*",
    "Accept-Language": "en-US,en;q=0.9",
}


def _fetch(url: str, timeout: int = 30) -> str:
    response = requests.get(url, headers=_HEADERS, timeout=timeout)
    response.raise_for_status()
    text = response.text
    if text.lstrip().startswith("%PDF"):
        raise ValueError(f"{url} served a PDF, not CSV — the endpoint has moved.")
    return text


def fetch_nifty500(cache_dir: Path) -> pd.DataFrame:
    """Current NIFTY 500 constituents with NSE's own industry classification.

    Returns columns: symbol, company_name, industry, isin.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "nifty500_constituents.csv"

    if cache_path.exists():
        return pd.read_csv(cache_path)

    raw = pd.read_csv(io.StringIO(_fetch(NIFTY500_URL)))
    frame = pd.DataFrame(
        {
            "symbol": raw["Symbol"].str.strip(),
            "company_name": raw["Company Name"].str.strip(),
            "industry": raw["Industry"].str.strip(),
            "isin": raw["ISIN Code"].astype(str).str.strip(),
        }
    ).sort_values("symbol", ignore_index=True)

    frame.to_csv(cache_path, index=False)
    _write_snapshot_meta(cache_dir, "nifty500", NIFTY500_URL, len(frame))
    return frame


def fetch_fo_lot_sizes(cache_dir: Path) -> pd.DataFrame:
    """F&O-eligible underlyings and their current derivative lot sizes.

    The file is a matrix of symbol x expiry month. Lot sizes only change at
    scheduled revisions, so we take the nearest expiry column as the current lot
    size and ignore the forward columns.

    Returns columns: symbol, lot_size.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "fo_lot_sizes.csv"

    if cache_path.exists():
        return pd.read_csv(cache_path)

    raw = pd.read_csv(io.StringIO(_fetch(FO_LOTS_URL)))
    raw.columns = [c.strip() for c in raw.columns]
    raw = raw.rename(columns={raw.columns[0]: "underlying", raw.columns[1]: "symbol"})
    raw["symbol"] = raw["symbol"].astype(str).str.strip()

    # Expiry columns look like "JUL-26"; the first is the nearest contract.
    expiry_cols = [c for c in raw.columns if "-" in c and c not in {"underlying", "symbol"}]
    if not expiry_cols:
        raise ValueError("No expiry columns found in F&O lot size file — format changed.")

    lot = pd.to_numeric(raw[expiry_cols[0]], errors="coerce")
    frame = pd.DataFrame({"symbol": raw["symbol"], "lot_size": lot})
    # Index derivatives (NIFTY, BANKNIFTY, ...) and blank rows are not single stocks.
    frame = frame[frame["lot_size"].notna() & (frame["lot_size"] > 0)]
    frame = frame[~frame["symbol"].str.upper().isin({"NIFTY", "BANKNIFTY", "FINNIFTY",
                                                     "MIDCPNIFTY", "NIFTYNXT50", "SYMBOL", "NAN"})]
    frame["lot_size"] = frame["lot_size"].astype(int)
    frame = frame.drop_duplicates("symbol").sort_values("symbol", ignore_index=True)

    frame.to_csv(cache_path, index=False)
    _write_snapshot_meta(cache_dir, "fo_lots", FO_LOTS_URL, len(frame))
    return frame


def build_universe(cache_dir: Path) -> pd.DataFrame:
    """Signal universe joined with shortability and sector.

    Returns columns: symbol, yahoo_ticker, company_name, industry, isin,
    fo_eligible, lot_size.
    """
    constituents = fetch_nifty500(cache_dir)
    lots = fetch_fo_lot_sizes(cache_dir)

    universe = constituents.merge(lots, on="symbol", how="left")
    universe["fo_eligible"] = universe["lot_size"].notna()
    universe["yahoo_ticker"] = universe["symbol"] + ".NS"
    return universe


def _write_snapshot_meta(cache_dir: Path, name: str, url: str, n_rows: int) -> None:
    """Record when a point-in-time file was captured, so the bias is auditable."""
    meta_path = cache_dir / "snapshot_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta[name] = {"url": url, "downloaded_on": date.today().isoformat(), "n_rows": n_rows}
    meta_path.write_text(json.dumps(meta, indent=2))

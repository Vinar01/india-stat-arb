"""Panel construction, corporate-action sanity checks, and return computation.

The output of this module is the single source of truth for every downstream
signal: a date-aligned wide matrix of prices, log returns, and turnover, plus a
boolean eligibility mask saying which (date, stock) cells are actually tradeable.

Nothing downstream is allowed to look at a cell where the mask is False.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# A one-day move larger than this, immediately reversed the next day, is far more
# likely to be a data error or an unadjusted corporate action than a real return.
# Indian equities have 20% circuit limits on most names, so a clean 2x/0.5x jump
# is not something the market mechanism can even produce in one session.
SPLIT_ARTEFACT_RATIO = 1.80
CIRCUIT_LIMIT = 0.20


@dataclass
class Panel:
    """Date-aligned market data. All frames share the same index and columns."""

    close: pd.DataFrame        # adjusted close, INR
    returns: pd.DataFrame      # daily log returns
    turnover: pd.DataFrame     # close * volume, INR
    eligible: pd.DataFrame     # bool: tradeable on this date
    sectors: pd.Series         # ticker -> industry
    lot_sizes: pd.Series       # ticker -> F&O lot size (NaN if not shortable)

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.close.index)

    def slice_dates(self, start: str, end: str) -> "Panel":
        mask = (self.close.index >= start) & (self.close.index <= end)
        return Panel(
            close=self.close.loc[mask],
            returns=self.returns.loc[mask],
            turnover=self.turnover.loc[mask],
            eligible=self.eligible.loc[mask],
            sectors=self.sectors,
            lot_sizes=self.lot_sizes,
        )


def build_panel(
    prices: pd.DataFrame,
    universe: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
    min_history_days: int,
    min_median_turnover_inr: float,
) -> Panel:
    """Assemble a clean, aligned panel from long-format price data."""
    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"])

    close = prices.pivot(index="date", columns="ticker", values="close")
    volume = prices.pivot(index="date", columns="ticker", values="volume")

    # Restrict to days the index itself traded: this defines the market calendar
    # and drops spurious dates coming from individual tickers.
    close = close.reindex(trading_calendar)
    volume = volume.reindex(trading_calendar)

    close = _repair_split_artefacts(close)

    # A short gap is a data hole, not a delisting: carry the last price forward so
    # returns stay well defined, but only briefly, and never to seed a new series.
    close = close.ffill(limit=3)

    returns = np.log(close / close.shift(1))
    # A "return" spanning a forward-filled hole is not a real observation.
    returns = returns.where(close.notna() & close.shift(1).notna())

    turnover = close * volume

    eligible = _eligibility_mask(
        close=close,
        turnover=turnover,
        min_history_days=min_history_days,
        min_median_turnover_inr=min_median_turnover_inr,
    )

    meta = universe.set_index("yahoo_ticker")
    sectors = meta["industry"].reindex(close.columns)
    lot_sizes = meta["lot_size"].reindex(close.columns)

    return Panel(close, returns, turnover, eligible, sectors, lot_sizes)


def _repair_split_artefacts(close: pd.DataFrame) -> pd.DataFrame:
    """Blank out prices around unadjusted split/bonus artefacts.

    Detects a large jump that reverses immediately — the signature of a corporate
    action applied to one day but not its neighbour. We void the affected point
    rather than guessing the true ratio: a wrong repair silently poisons every
    downstream return, while a hole is handled explicitly by the eligibility mask.
    """
    ratio = close / close.shift(1)
    jump_up = ratio > SPLIT_ARTEFACT_RATIO
    jump_down = ratio < (1.0 / SPLIT_ARTEFACT_RATIO)

    # Spike: big move up then straight back down (or vice versa) the next day.
    artefact = (jump_up & jump_down.shift(-1).fillna(False)) | (
        jump_down & jump_up.shift(-1).fillna(False)
    )
    return close.mask(artefact)


def _eligibility_mask(
    close: pd.DataFrame,
    turnover: pd.DataFrame,
    min_history_days: int,
    min_median_turnover_inr: float,
) -> pd.DataFrame:
    """Which (date, stock) cells may be traded.

    Requires, as of each date and using only trailing information:
      * a live price,
      * enough history for the estimation windows to be meaningful,
      * enough traded value that our own order would not dominate the tape.
    """
    has_price = close.notna()

    # Expanding count of observed prices strictly before today.
    history = has_price.shift(1).fillna(False).cumsum()
    has_history = history >= min_history_days

    # Trailing median turnover, lagged one day so today's volume never informs
    # today's eligibility decision.
    median_turnover = turnover.rolling(63, min_periods=21).median().shift(1)
    is_liquid = median_turnover >= min_median_turnover_inr

    return has_price & has_history & is_liquid


def summarise_panel(panel: Panel) -> pd.DataFrame:
    """Per-stock summary statistics, for the data section of the report."""
    returns = panel.returns
    summary = pd.DataFrame(
        {
            "n_obs": returns.notna().sum(),
            "ann_return_pct": returns.mean() * 252 * 100,
            "ann_vol_pct": returns.std() * np.sqrt(252) * 100,
            "skew": returns.skew(),
            "excess_kurtosis": returns.kurtosis(),
            "median_turnover_inr_cr": panel.turnover.median() / 1e7,
            "pct_days_eligible": panel.eligible.mean() * 100,
            "sector": panel.sectors,
            "fo_eligible": panel.lot_sizes.notna(),
        }
    )
    return summary.sort_values("ann_vol_pct", ascending=False)

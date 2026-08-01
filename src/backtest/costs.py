"""Transaction cost model for Indian equities and single-stock futures.

Indian execution costs are dominated by statutory charges that a flat
basis-point assumption gets badly wrong, and they are *asymmetric* between the
long and short leg:

* The long leg is cash equity delivery: STT at 0.10% on both buy and sell.
* The short leg is a single-stock future: STT at 0.02%, sell side only. Naked
  short selling of cash equity is prohibited in India and stock borrowing is
  thin, so futures are the standard institutional route — and here they are also
  five times cheaper in tax.

Ignoring this asymmetry would overstate short-leg costs by roughly an order of
magnitude and make the strategy look worse than it is; assuming symmetric costs
in the other direction would flatter it.

Market impact uses the square-root law: impact grows with the square root of
participation rate, so it is the term that ultimately caps strategy capacity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BPS = 1e-4


@dataclass(frozen=True)
class CostParams:
    """All rates in basis points unless stated otherwise."""

    stt_delivery_buy_bps: float
    stt_delivery_sell_bps: float
    stt_futures_sell_bps: float
    exchange_txn_charge_bps: float
    stamp_duty_buy_bps: float
    gst_on_charges_pct: float
    brokerage_bps: float
    slippage_bps: float
    impact_coefficient: float
    futures_roll_cost_bps: float

    @classmethod
    def from_config(cls, config: dict) -> "CostParams":
        return cls(**{f: config[f] for f in cls.__dataclass_fields__})


def _statutory_cost_bps(params: CostParams, is_buy: bool, is_futures: bool) -> float:
    """Round-trip-agnostic statutory + broker charges for one side of one trade."""
    if is_futures:
        # Futures: STT only on the sell side.
        stt = 0.0 if is_buy else params.stt_futures_sell_bps
        stamp_duty = params.stamp_duty_buy_bps * 0.2 if is_buy else 0.0
    else:
        stt = params.stt_delivery_buy_bps if is_buy else params.stt_delivery_sell_bps
        stamp_duty = params.stamp_duty_buy_bps if is_buy else 0.0

    # GST applies to brokerage and exchange charges, not to STT or stamp duty.
    taxable = params.brokerage_bps + params.exchange_txn_charge_bps
    gst = taxable * params.gst_on_charges_pct / 100.0

    return stt + stamp_duty + taxable + gst + params.slippage_bps


def market_impact_bps(
    trade_value: np.ndarray,
    adv: np.ndarray,
    volatility: np.ndarray,
    coefficient: float,
) -> np.ndarray:
    """Square-root market impact, in basis points.

        impact = coefficient * sigma * sqrt(trade_value / ADV)

    `volatility` is daily and `adv` is average daily traded value in the same
    currency units as `trade_value`.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        participation = np.where(adv > 0, trade_value / adv, 0.0)
    participation = np.clip(participation, 0.0, 1.0)
    return coefficient * volatility * np.sqrt(participation) / BPS


def compute_trade_costs(
    previous_weights: pd.Series,
    target_weights: pd.Series,
    capital: float,
    adv: pd.Series,
    volatility: pd.Series,
    params: CostParams,
) -> tuple[float, pd.Series]:
    """Total cost in currency for moving from one portfolio to another.

    Long positions are treated as cash equity, short positions as single-stock
    futures, matching how the book is actually implemented.

    Returns (total_cost, per_ticker_cost).
    """
    tickers = previous_weights.index.union(target_weights.index)
    previous = previous_weights.reindex(tickers).fillna(0.0)
    target = target_weights.reindex(tickers).fillna(0.0)

    delta = target - previous
    trade_value = delta.abs() * capital
    traded = trade_value > 0
    if not traded.any():
        return 0.0, pd.Series(0.0, index=tickers)

    # A trade's leg type follows the position it moves toward: increasing a short
    # is a futures sell, closing a short is a futures buy.
    is_futures = (target < 0) | ((target == 0) & (previous < 0))
    is_buy = delta > 0

    statutory_bps = pd.Series(
        [
            _statutory_cost_bps(params, bool(b), bool(f))
            for b, f in zip(is_buy, is_futures)
        ],
        index=tickers,
    )

    impact_bps = pd.Series(
        market_impact_bps(
            trade_value=trade_value.to_numpy(),
            adv=adv.reindex(tickers).fillna(0.0).to_numpy(),
            volatility=volatility.reindex(tickers).fillna(0.0).to_numpy(),
            coefficient=params.impact_coefficient,
        ),
        index=tickers,
    )

    per_ticker = trade_value * (statutory_bps + impact_bps) * BPS
    return float(per_ticker.sum()), per_ticker


def futures_roll_cost(short_weights: pd.Series, capital: float,
                      params: CostParams) -> float:
    """Cost of rolling the short leg into the next expiry.

    Single-stock futures expire monthly, so a persistent short must be rolled;
    this is a real recurring cost of the short leg that a cash-equity backtest
    would silently omit.
    """
    short_value = short_weights[short_weights < 0].abs().sum() * capital
    return float(short_value * params.futures_roll_cost_bps * BPS)


def round_to_lots(weights: pd.Series, capital: float, prices: pd.Series,
                  lot_sizes: pd.Series) -> pd.Series:
    """Round short positions to whole futures lots.

    Single-stock futures trade only in exchange-defined lot sizes, so a weight
    implying 1.4 lots is not executable. The optimiser solves the continuous
    relaxation and this rounds the result — a disclosed simplification versus
    solving the full mixed-integer problem, which is far more expensive and does
    not change conclusions at this position count.
    """
    rounded = weights.copy()

    for ticker, weight in weights.items():
        if weight >= 0:
            continue  # long leg is cash equity: any share count is executable

        lot = lot_sizes.get(ticker)
        price = prices.get(ticker)
        if not lot or not np.isfinite(lot) or not price or not np.isfinite(price):
            rounded[ticker] = 0.0   # not shortable without a futures contract
            continue

        lot_value = lot * price
        n_lots = np.round(abs(weight) * capital / lot_value)
        rounded[ticker] = -n_lots * lot_value / capital

    return rounded

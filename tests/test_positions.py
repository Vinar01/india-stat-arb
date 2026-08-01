"""Validate the entry/exit hysteresis state machine."""
from __future__ import annotations

import pandas as pd
import pytest

from src.portfolio.positions import PositionBook

DATE = pd.Timestamp("2022-01-03")


def _signals(rows):
    """rows: {key: (strength, direction, family)}"""
    return pd.DataFrame(
        [{"key": k, "strength": s, "direction": d, "family": f}
         for k, (s, d, f) in rows.items()]
    ).set_index("key")


def _book(entry=1.25, exit_=0.50, stop=3.0, max_days=60):
    return PositionBook(entry, exit_, stop, max_days)


def test_thresholds_must_be_ordered():
    with pytest.raises(ValueError):
        PositionBook(entry_threshold=1.0, exit_threshold=2.0,
                     stop_threshold=3.0, max_holding_days=60)


def test_entry_requires_crossing_entry_threshold():
    book = _book()

    book.update(DATE, _signals({"A": (1.0, 1, "ou")}), None, 0.0, 5)
    assert len(book) == 0

    book.update(DATE, _signals({"A": (1.5, 1, "ou")}), None, 0.0, 5)
    assert book.open_keys == ["A"]


def test_position_held_between_exit_and_entry_thresholds():
    """The core of hysteresis: a drift below entry must NOT close the trade.

    Without this the book churns every time a signal wiggles across the entry
    line, which is what made transaction costs dominate the strategy.
    """
    book = _book()
    book.update(DATE, _signals({"A": (1.5, 1, "ou")}), None, 0.0, 5)

    # Drops below entry (1.25) but stays above exit (0.50): keep holding.
    book.update(DATE, _signals({"A": (0.9, 1, "ou")}), None, 0.0, 5)

    assert book.open_keys == ["A"]


def test_exit_on_convergence():
    book = _book()
    book.update(DATE, _signals({"A": (1.5, 1, "ou")}), None, 0.0, 5)

    exits = book.update(DATE, _signals({"A": (0.3, 1, "ou")}), None, 0.0, 5)

    assert len(book) == 0
    assert [e.reason for e in exits] == ["converged"]


def test_exit_on_stop():
    """A mean-reversion signal that keeps growing is a broken relationship."""
    book = _book()
    book.update(DATE, _signals({"A": (1.5, 1, "ou")}), None, 0.0, 5)

    exits = book.update(DATE, _signals({"A": (3.5, 1, "ou")}), None, 0.0, 5)

    assert len(book) == 0
    assert [e.reason for e in exits] == ["stopped"]


def test_no_entry_beyond_stop_threshold():
    """Never open a position that would immediately be stopped out."""
    book = _book()

    book.update(DATE, _signals({"A": (4.0, 1, "ou")}), None, 0.0, 5)

    assert len(book) == 0


def test_exit_on_time_limit():
    book = _book(max_days=20)
    book.update(DATE, _signals({"A": (2.0, 1, "ou")}), None, 0.0, 5)

    for _ in range(4):
        exits = book.update(DATE, _signals({"A": (2.0, 1, "ou")}), None, 0.0, 5)

    assert len(book) == 0
    assert [e.reason for e in exits] == ["expired"]


def test_exit_when_signal_disappears():
    """A pair dropped at reselection cannot be managed, so it must be closed."""
    book = _book()
    book.update(DATE, _signals({"A": (1.5, 1, "ou")}), None, 0.0, 5)

    exits = book.update(DATE, _signals({"B": (1.5, 1, "ou")}), None, 0.0, 5)

    assert "A" not in book.open_keys
    assert [e.reason for e in exits] == ["stale"]


def test_direction_flip_closes_position():
    book = _book()
    book.update(DATE, _signals({"A": (1.5, 1, "ou")}), None, 0.0, 5)

    exits = book.update(DATE, _signals({"A": (1.5, -1, "ou")}), None, 0.0, 5)

    assert [e.reason for e in exits] == ["converged"]


def test_meta_confidence_gates_entry():
    book = _book()
    signals = _signals({"A": (2.0, 1, "ou"), "B": (2.0, 1, "ou")})
    confidence = pd.Series({"A": 0.80, "B": 0.40})

    book.update(DATE, signals, confidence, min_confidence=0.55, days_elapsed=5)

    assert book.open_keys == ["A"]


def test_alpha_uses_entry_signal_not_current():
    """Sizing must be frozen at entry, or the book re-sizes on every wiggle."""
    book = _book()
    book.update(DATE, _signals({"A": (2.0, 1, "ou")}), None, 0.0, 5)
    alpha_at_entry = book.to_alpha(0.0, use_conviction=False)["A"]

    book.update(DATE, _signals({"A": (1.4, 1, "ou")}), None, 0.0, 5)
    alpha_later = book.to_alpha(0.0, use_conviction=False)["A"]

    assert alpha_at_entry == pytest.approx(2.0)
    assert alpha_later == pytest.approx(alpha_at_entry)


def test_hysteresis_reduces_turnover_versus_stateless():
    """The economic claim behind this module, stated as a test.

    A signal oscillating around the entry threshold should produce many
    entry/exit events under a stateless rule and almost none under hysteresis.
    """
    book = _book()
    oscillating = [1.30, 1.20, 1.30, 1.20, 1.30, 1.20, 1.30, 1.20]

    total_exits = 0
    for strength in oscillating:
        exits = book.update(DATE, _signals({"A": (strength, 1, "ou")}), None, 0.0, 1)
        total_exits += len(exits)

    stateless_round_trips = sum(1 for s in oscillating if s < 1.25)

    assert total_exits == 0
    assert stateless_round_trips > 0


def test_stopped_position_is_not_immediately_reopened():
    """A trade cut on a broken relationship must not reopen while still extreme.

    The signal is still beyond the entry threshold at the moment of the stop,
    so without a re-entry block the book would reopen the position on the very
    same rebalance that closed it.
    """
    book = _book()
    book.update(DATE, _signals({"A": (1.5, 1, "ou")}), None, 0.0, 5)

    book.update(DATE, _signals({"A": (3.5, 1, "ou")}), None, 0.0, 5)
    assert len(book) == 0

    # Still elevated: must stay out.
    book.update(DATE, _signals({"A": (2.0, 1, "ou")}), None, 0.0, 5)
    assert len(book) == 0

    # Signal resets, block lifts.
    book.update(DATE, _signals({"A": (0.2, 1, "ou")}), None, 0.0, 5)
    book.update(DATE, _signals({"A": (2.0, 1, "ou")}), None, 0.0, 5)
    assert book.open_keys == ["A"]


def test_expired_position_is_not_immediately_reopened():
    book = _book(max_days=10)
    book.update(DATE, _signals({"A": (2.0, 1, "ou")}), None, 0.0, 5)

    book.update(DATE, _signals({"A": (2.0, 1, "ou")}), None, 0.0, 5)
    book.update(DATE, _signals({"A": (2.0, 1, "ou")}), None, 0.0, 5)

    assert len(book) == 0

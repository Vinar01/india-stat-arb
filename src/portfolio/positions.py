"""Position state machine with entry/exit hysteresis.

Why this exists
---------------
Rebuilding the target portfolio from scratch at every rebalance is the single
most expensive mistake available to a systematic book. A name whose signal drifts
from 1.26 to 1.24 sigma is economically unchanged, but a stateless optimiser
liquidates it and buys it back the moment it crosses the entry threshold again.
The resulting turnover is pure cost with no informational content.

Real books use *hysteresis*: a wide band to get in, a narrow one to get out.

    enter   when |signal| >= entry_threshold
    hold    while  |signal| >  exit_threshold
    exit    when  |signal| <= exit_threshold        (converged, take the profit)
       or   when  |signal| >= stop_threshold        (diverged, cut it)
       or   when  holding_days >= max_holding_days  (thesis did not play out)

The stop deserves comment. For a mean-reversion trade a signal that keeps growing
is not a better opportunity — it is evidence the relationship has broken, which
is exactly the Adani-Hindenburg failure mode. Adding rather than exiting is how
convergence strategies blow up.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Position:
    """An open trade and the state needed to manage it."""

    key: str
    family: str
    direction: int
    entry_date: pd.Timestamp
    entry_signal: float
    conviction: float          # meta-model confidence at entry, drives sizing
    holding_days: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class ExitEvent:
    key: str
    reason: str                # "converged" | "stopped" | "expired" | "stale"


class PositionBook:
    """Tracks open positions and applies the entry/exit rules."""

    def __init__(self, entry_threshold: float, exit_threshold: float,
                 stop_threshold: float, max_holding_days: int):
        if not exit_threshold < entry_threshold < stop_threshold:
            raise ValueError("Thresholds must satisfy exit < entry < stop.")

        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.stop_threshold = stop_threshold
        self.max_holding_days = max_holding_days
        self.positions: dict[str, Position] = {}

        # Keys that exited for a reason other than convergence, and so must not
        # be re-entered until their signal has actually reset. Without this, a
        # trade stopped out on a broken relationship is immediately reopened —
        # the signal is still extreme, which is precisely why it was cut.
        self.blocked: set[str] = set()

    def update(
        self,
        as_of: pd.Timestamp,
        current_signals: pd.DataFrame,
        confidence: pd.Series | None,
        min_confidence: float,
        days_elapsed: int,
    ) -> list[ExitEvent]:
        """Advance the book by one rebalance.

        `current_signals` is indexed by trade key and must carry `strength`,
        `direction` and `family`. Returns the exits that occurred, for reporting.
        """
        exits = self._process_exits(current_signals, days_elapsed)
        self._process_entries(as_of, current_signals, confidence, min_confidence)
        return exits

    def _process_exits(self, current_signals: pd.DataFrame,
                       days_elapsed: int) -> list[ExitEvent]:
        exits: list[ExitEvent] = []

        for key, position in list(self.positions.items()):
            position.holding_days += days_elapsed

            if key not in current_signals.index:
                # The instrument stopped producing a signal at all — the pair was
                # dropped at reselection, or the name became ineligible. Holding a
                # position we can no longer measure is not a decision, so close it.
                exits.append(ExitEvent(key, "stale"))
                del self.positions[key]
                continue

            row = current_signals.loc[key]
            strength = float(row["strength"])
            direction = int(row["direction"])

            if strength >= self.stop_threshold:
                exits.append(ExitEvent(key, "stopped"))
                del self.positions[key]
                self.blocked.add(key)
            elif direction != position.direction or strength <= self.exit_threshold:
                # A flipped sign means the spread crossed its equilibrium, which
                # is the convergence the trade was waiting for. The signal has
                # reset by definition, so no re-entry block is needed.
                exits.append(ExitEvent(key, "converged"))
                del self.positions[key]
            elif position.holding_days >= self.max_holding_days:
                exits.append(ExitEvent(key, "expired"))
                del self.positions[key]
                self.blocked.add(key)

        return exits

    def _process_entries(self, as_of: pd.Timestamp, current_signals: pd.DataFrame,
                         confidence: pd.Series | None, min_confidence: float) -> None:
        for key, row in current_signals.iterrows():
            if key in self.positions:
                continue

            strength = float(row["strength"])

            # A blocked key is released only once its signal has genuinely
            # normalised, not merely because it is still tradeable.
            if key in self.blocked:
                if strength <= self.exit_threshold:
                    self.blocked.discard(key)
                continue

            if strength < self.entry_threshold or strength >= self.stop_threshold:
                continue

            conviction = 1.0
            if confidence is not None:
                conviction = float(confidence.get(key, 0.0))
                if conviction < min_confidence:
                    continue

            self.positions[key] = Position(
                key=key, family=str(row["family"]), direction=int(row["direction"]),
                entry_date=as_of, entry_signal=strength, conviction=conviction,
                metadata={k: row[k] for k in ("kalman_beta",) if k in row.index},
            )

    def to_alpha(self, min_confidence: float, use_conviction: bool) -> pd.Series:
        """Per-trade alpha for the open book.

        Sizing uses the signal strength at *entry*, not today's. Re-sizing an open
        position every time its signal wiggles reintroduces exactly the churn the
        hysteresis exists to prevent.
        """
        if not self.positions:
            return pd.Series(dtype=float)

        values = {}
        for key, position in self.positions.items():
            weight = position.entry_signal * position.direction
            if use_conviction:
                denominator = max(1.0 - min_confidence, 1e-6)
                scale = max(position.conviction - min_confidence, 0.0) / denominator
                weight *= scale
            values[key] = weight

        return pd.Series(values, dtype=float)

    @property
    def open_keys(self) -> list[str]:
        return list(self.positions)

    def __len__(self) -> int:
        return len(self.positions)

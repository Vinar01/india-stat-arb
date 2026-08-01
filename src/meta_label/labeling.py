"""Triple-barrier labelling and leakage-free cross-validation.

Triple barrier (Lopez de Prado, 2018)
-------------------------------------
A trade is labelled by which of three barriers it touches first: a profit target,
a stop loss, or a time limit. This matches how the position is actually managed,
unlike a fixed-horizon return label that ignores the stop that would have fired
days earlier.

Barriers are set in units of the signal's own equilibrium sigma, so a fast,
tight-spread pair and a slow, wide one are labelled on comparable terms.

Purging and embargo
-------------------
Labels built from overlapping forward windows are serially dependent: a label
starting on Monday and one starting on Tuesday share most of their outcome
window. Ordinary k-fold cross-validation therefore trains on observations whose
outcomes overlap the validation set, which leaks and inflates measured accuracy.

  * Purging removes training observations whose label window overlaps the
    validation window.
  * The embargo additionally drops training observations immediately *after* the
    validation block, since serial correlation makes those nearly as informative.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Label:
    """Outcome of one signal instance."""

    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    holding_days: int
    realised_return: float
    outcome: int          # 1 = profit barrier, -1 = stop, 0 = time limit
    was_profitable: int   # meta-label target


def triple_barrier_label(
    spread: pd.Series,
    entry_index: int,
    direction: int,
    sigma: float,
    profit_take_sigma: float,
    stop_loss_sigma: float,
    max_holding_days: int,
) -> Label | None:
    """Label a single trade by walking forward until a barrier is touched.

    `direction` is +1 when the trade is long the spread (expecting it to rise back
    to equilibrium) and -1 when short. `spread` must be the tradeable quantity in
    return-like units.
    """
    if sigma <= 0 or not np.isfinite(sigma):
        return None

    n = len(spread)
    if entry_index >= n - 1:
        return None

    entry_value = float(spread.iloc[entry_index])
    profit_barrier = profit_take_sigma * sigma
    stop_barrier = stop_loss_sigma * sigma

    last_index = min(entry_index + max_holding_days, n - 1)

    for i in range(entry_index + 1, last_index + 1):
        move = (float(spread.iloc[i]) - entry_value) * direction

        if move >= profit_barrier:
            return _make_label(spread, entry_index, i, move, outcome=1)
        if move <= -stop_barrier:
            return _make_label(spread, entry_index, i, move, outcome=-1)

    final_move = (float(spread.iloc[last_index]) - entry_value) * direction
    return _make_label(spread, entry_index, last_index, final_move, outcome=0)


def _make_label(spread: pd.Series, entry_index: int, exit_index: int,
                move: float, outcome: int) -> Label:
    return Label(
        entry_date=spread.index[entry_index],
        exit_date=spread.index[exit_index],
        holding_days=exit_index - entry_index,
        realised_return=float(move),
        outcome=outcome,
        was_profitable=int(move > 0),
    )


class PurgedWalkForwardCV:
    """Walk-forward splits with purging and an embargo.

    Splits are sequential rather than shuffled: a model that trades in 2023 must
    be trained only on data before 2023. Combined with purging, this removes both
    of the standard leakage paths in financial cross-validation.
    """

    def __init__(self, n_splits: int = 5, purge_days: int = 10, embargo_days: int = 5):
        self.n_splits = n_splits
        self.purge_days = purge_days
        self.embargo_days = embargo_days

    def split(self, entry_dates: pd.Series, exit_dates: pd.Series):
        """Yield (train_positions, validation_positions) index arrays.

        `entry_dates` and `exit_dates` define each observation's label window,
        which is what makes purging possible.
        """
        entry_dates = pd.Series(pd.to_datetime(entry_dates)).reset_index(drop=True)
        exit_dates = pd.Series(pd.to_datetime(exit_dates)).reset_index(drop=True)

        order = np.argsort(entry_dates.to_numpy())
        n = len(order)
        fold_size = n // (self.n_splits + 1)
        if fold_size < 1:
            return

        for fold in range(self.n_splits):
            train_end = fold_size * (fold + 1)
            validation_end = min(fold_size * (fold + 2), n)

            train_positions = order[:train_end]
            validation_positions = order[train_end:validation_end]
            if len(validation_positions) == 0:
                continue

            validation_start_date = entry_dates.iloc[validation_positions].min()
            validation_end_date = exit_dates.iloc[validation_positions].max()

            purge_cutoff = validation_start_date - pd.Timedelta(days=self.purge_days)
            embargo_cutoff = validation_end_date + pd.Timedelta(days=self.embargo_days)

            # Keep a training observation only if its whole label window closes
            # before the purge cutoff, or opens after the embargo window.
            keep = [
                position for position in train_positions
                if exit_dates.iloc[position] < purge_cutoff
                or entry_dates.iloc[position] > embargo_cutoff
            ]

            if keep:
                yield np.array(keep), validation_positions

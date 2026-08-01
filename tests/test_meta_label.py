"""Validate triple-barrier labelling, purged CV leakage control, and the meta-model."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.meta_label.labeling import PurgedWalkForwardCV, triple_barrier_label
from src.meta_label.model import confidence_to_alpha, train_meta_model

PARAMS = dict(objective="binary", n_estimators=40, learning_rate=0.1,
              num_leaves=7, min_child_samples=20, random_state=42, n_jobs=1)


def _series(values):
    return pd.Series(values, index=pd.bdate_range("2022-01-03", periods=len(values)))


def test_profit_barrier_is_detected_first():
    spread = _series([0.0, 0.5, 1.2, 0.0, -5.0])

    label = triple_barrier_label(spread, 0, direction=1, sigma=1.0,
                                 profit_take_sigma=1.0, stop_loss_sigma=2.0,
                                 max_holding_days=10)

    assert label.outcome == 1
    assert label.was_profitable == 1
    assert label.holding_days == 2


def test_stop_barrier_is_detected_first():
    spread = _series([0.0, -1.0, -2.5, 5.0])

    label = triple_barrier_label(spread, 0, direction=1, sigma=1.0,
                                 profit_take_sigma=1.0, stop_loss_sigma=2.0,
                                 max_holding_days=10)

    assert label.outcome == -1
    assert label.was_profitable == 0


def test_time_barrier_when_nothing_is_touched():
    spread = _series([0.0, 0.1, -0.1, 0.05, 0.02, 0.03])

    label = triple_barrier_label(spread, 0, direction=1, sigma=1.0,
                                 profit_take_sigma=1.0, stop_loss_sigma=2.0,
                                 max_holding_days=3)

    assert label.outcome == 0
    assert label.holding_days == 3


def test_direction_flips_the_label():
    """A short trade profits from exactly the move that loses money when long."""
    spread = _series([0.0, -1.5, -2.0])

    long_label = triple_barrier_label(spread, 0, 1, 1.0, 1.0, 2.0, 10)
    short_label = triple_barrier_label(spread, 0, -1, 1.0, 1.0, 2.0, 10)

    assert long_label.was_profitable == 0
    assert short_label.was_profitable == 1


def test_purged_cv_excludes_overlapping_labels():
    """No training label window may overlap the validation window."""
    n = 400
    entries = pd.Series(pd.bdate_range("2020-01-01", periods=n))
    exits = entries + pd.Timedelta(days=20)

    cv = PurgedWalkForwardCV(n_splits=4, purge_days=10, embargo_days=5)

    for train_idx, validation_idx in cv.split(entries, exits):
        validation_start = entries.iloc[validation_idx].min()
        validation_end = exits.iloc[validation_idx].max()

        for position in train_idx:
            overlaps = (exits.iloc[position] >= validation_start - pd.Timedelta(days=10)
                        and entries.iloc[position] <= validation_end + pd.Timedelta(days=5))
            assert not overlaps


def test_purged_cv_trains_only_on_the_past():
    """Walk-forward: every training entry precedes the validation block."""
    n = 300
    entries = pd.Series(pd.bdate_range("2020-01-01", periods=n))
    exits = entries + pd.Timedelta(days=10)

    cv = PurgedWalkForwardCV(n_splits=3, purge_days=5, embargo_days=2)

    for train_idx, validation_idx in cv.split(entries, exits):
        assert entries.iloc[train_idx].max() < entries.iloc[validation_idx].max()


def test_purging_reduces_the_training_set():
    """Guards against a splitter that silently purges nothing."""
    n = 300
    entries = pd.Series(pd.bdate_range("2020-01-01", periods=n))
    exits = entries + pd.Timedelta(days=30)

    purged = PurgedWalkForwardCV(3, purge_days=20, embargo_days=10)
    unpurged = PurgedWalkForwardCV(3, purge_days=0, embargo_days=0)

    purged_sizes = [len(t) for t, _ in purged.split(entries, exits)]
    unpurged_sizes = [len(t) for t, _ in unpurged.split(entries, exits)]

    assert sum(purged_sizes) < sum(unpurged_sizes)


def test_meta_model_learns_a_real_pattern():
    """With a genuinely predictive feature, CV AUC must beat chance."""
    rng = np.random.default_rng(0)
    n = 1_200

    quality = rng.standard_normal(n)
    labels = pd.Series((quality + rng.standard_normal(n) * 0.5 > 0).astype(int))
    features = pd.DataFrame({
        "quality": quality,
        "noise": rng.standard_normal(n),
    })
    entries = pd.Series(pd.bdate_range("2018-01-01", periods=n))
    exits = entries + pd.Timedelta(days=5)

    model = train_meta_model(features, labels, entries, exits, PARAMS,
                             n_splits=4, purge_days=5, embargo_days=2)

    assert model.cv_auc > 0.70
    assert model.feature_importance["quality"] > model.feature_importance["noise"]


def test_meta_model_finds_nothing_in_pure_noise():
    """The essential guard: unpredictable labels must score near chance.

    A model that reports high AUC here would be leaking.
    """
    rng = np.random.default_rng(1)
    n = 1_200

    features = pd.DataFrame(rng.standard_normal((n, 4)),
                            columns=[f"f{i}" for i in range(4)])
    labels = pd.Series(rng.integers(0, 2, n))
    entries = pd.Series(pd.bdate_range("2018-01-01", periods=n))
    exits = entries + pd.Timedelta(days=10)

    model = train_meta_model(features, labels, entries, exits, PARAMS,
                             n_splits=4, purge_days=10, embargo_days=5)

    assert 0.35 < model.cv_auc < 0.65


def test_confidence_vetoes_and_scales():
    signal = pd.Series({"A": 2.0, "B": -3.0, "C": 1.0})
    confidence = pd.Series({"A": 0.80, "B": 0.50, "C": 0.60})

    alpha = confidence_to_alpha(signal, confidence, min_confidence=0.55)

    assert alpha["B"] == 0.0                       # below threshold, vetoed
    assert alpha["A"] == pytest.approx(2.0 * (0.25 / 0.45))
    assert abs(alpha["A"]) > abs(alpha["C"])       # higher conviction, bigger bet

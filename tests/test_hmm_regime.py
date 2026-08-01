"""Validate regime detection, with emphasis on causality of the filtered path."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.meta_label.hmm_regime import (
    filtered_state_probabilities,
    fit_regime_model,
    smoothed_state_probabilities,
)


def _two_regime_series(n_per=400, seed=0):
    """Alternating calm and turbulent blocks with clearly different volatility."""
    rng = np.random.default_rng(seed)
    blocks, labels = [], []
    for i in range(6):
        turbulent = i % 2 == 1
        scale, vix = (0.025, 28.0) if turbulent else (0.006, 12.0)
        blocks.append(np.column_stack([
            rng.standard_normal(n_per) * scale,
            vix + rng.standard_normal(n_per) * 1.5,
        ]))
        labels.extend([int(turbulent)] * n_per)

    data = pd.DataFrame(np.vstack(blocks), columns=["market_return", "india_vix"])
    return data, np.array(labels)


def test_bic_selects_a_model_and_reports_state_count():
    data, _ = _two_regime_series()

    regime = fit_regime_model(data, candidate_states=[2, 3], n_iter=50)

    assert regime.n_states in (2, 3)
    assert np.isfinite(regime.bic)
    assert len(regime.state_order) == regime.n_states


def test_filtered_probabilities_are_valid_distributions():
    data, _ = _two_regime_series()
    regime = fit_regime_model(data, candidate_states=[2], n_iter=50)

    probabilities = filtered_state_probabilities(regime, data)

    assert probabilities.shape == (len(data), regime.n_states)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-9)
    assert (probabilities >= 0).all().all()


def test_filtered_probabilities_are_causal():
    """The definitive test: appending future data must not change past estimates.

    A smoothed posterior would fail this, which is exactly why the forward
    recursion is implemented by hand.
    """
    data, _ = _two_regime_series()
    regime = fit_regime_model(data, candidate_states=[2], n_iter=50)

    full = filtered_state_probabilities(regime, data)
    truncated = filtered_state_probabilities(regime, data.iloc[:1_000])

    np.testing.assert_allclose(
        full.iloc[:1_000].to_numpy(), truncated.to_numpy(), rtol=1e-9,
    )


def test_smoothed_differs_from_filtered():
    """Confirms the two are genuinely different quantities.

    Uses *overlapping* regimes with short blocks, where the current observation
    alone is ambiguous and hindsight materially changes the inference. With
    well-separated regimes both agree trivially, which would make the causality
    guarantee above vacuous — so this is the case that actually exercises it.
    """
    rng = np.random.default_rng(5)
    blocks = []
    for i in range(40):
        turbulent = i % 2 == 1
        scale, vix = (0.014, 19.0) if turbulent else (0.010, 16.0)
        blocks.append(np.column_stack([
            rng.standard_normal(25) * scale,
            vix + rng.standard_normal(25) * 3.0,
        ]))
    data = pd.DataFrame(np.vstack(blocks), columns=["market_return", "india_vix"])

    regime = fit_regime_model(data, candidate_states=[2], n_iter=50)
    filtered = filtered_state_probabilities(regime, data)
    smoothed = smoothed_state_probabilities(regime, data)

    assert not np.allclose(filtered.to_numpy(), smoothed.to_numpy(), atol=1e-3)


def test_regime_states_track_true_volatility_regime():
    """The turbulent-state probability must rise during turbulent blocks."""
    data, labels = _two_regime_series()
    regime = fit_regime_model(data, candidate_states=[2], n_iter=100)

    probabilities = filtered_state_probabilities(regime, data)
    turbulent_probability = probabilities.iloc[:, -1]   # last column = highest vol

    assert turbulent_probability[labels == 1].mean() > \
           turbulent_probability[labels == 0].mean() + 0.3


def test_states_are_ordered_calm_to_turbulent():
    """State ordering must be deterministic, not EM's arbitrary labelling."""
    data, _ = _two_regime_series()
    regime = fit_regime_model(data, candidate_states=[2], n_iter=100)

    variances = np.array([np.atleast_2d(c)[0, 0] for c in regime.model.covars_])
    ordered = variances[regime.state_order]

    assert list(ordered) == sorted(ordered)


def test_fit_is_reproducible():
    """Same seed, same data, same model — EM is seed dependent."""
    data, _ = _two_regime_series()

    first = fit_regime_model(data, candidate_states=[2], n_iter=50, random_state=42)
    second = fit_regime_model(data, candidate_states=[2], n_iter=50, random_state=42)

    assert first.bic == pytest.approx(second.bic)

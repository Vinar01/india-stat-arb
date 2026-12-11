"""Hidden Markov Model regime detection on market-level observations.

Mean reversion is not equally reliable in all market conditions. In a calm market
a dislocated spread usually closes; in a crisis the same dislocation is often the
start of a repricing, and the trade that "should" converge instead runs away.
Rather than hard-coding a volatility threshold, the regime is inferred from data.

Observations are the NIFTY 500 daily return and the India VIX level. The number
of states is chosen by BIC, not assumed.

Filtered, never smoothed
------------------------
`hmmlearn`'s `predict_proba` returns *smoothed* posteriors P(s_t | y_1..T),
conditioned on the entire sample including the future. Using those as a trading
feature is a lookahead bug that is easy to miss and produces excellent fake
results. This module implements the forward recursion explicitly to produce
*filtered* posteriors P(s_t | y_1..t), which is what a trader could actually
have known on day t.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import multivariate_normal


@dataclass
class RegimeModel:
    """A fitted HMM plus the metadata needed to interpret its states."""

    model: GaussianHMM
    n_states: int
    bic: float
    state_order: np.ndarray   # states sorted calm -> turbulent
    feature_names: list[str]

    def state_labels(self) -> list[str]:
        """Human-readable names, ordered by the volatility of each state."""
        if self.n_states == 2:
            return ["calm", "turbulent"]
        if self.n_states == 3:
            return ["calm", "normal", "turbulent"]
        return [f"regime_{i}" for i in range(self.n_states)]


def _bic(log_likelihood: float, n_params: int, n_obs: int) -> float:
    return -2.0 * log_likelihood + n_params * np.log(n_obs)


def _n_parameters(n_states: int, n_features: int) -> int:
    """Free parameters of a full-covariance Gaussian HMM."""
    transitions = n_states * (n_states - 1)
    start = n_states - 1
    means = n_states * n_features
    covariances = n_states * n_features * (n_features + 1) / 2
    return int(transitions + start + means + covariances)


def fit_regime_model(
    observations: pd.DataFrame,
    candidate_states: list[int],
    covariance_type: str = "full",
    n_iter: int = 200,
    random_state: int = 42,
) -> RegimeModel:
    """Fit Gaussian HMMs across candidate state counts and select by BIC.

    BIC penalises parameters more heavily than AIC, which suits a setting where
    extra states risk fitting noise and each additional state costs many
    parameters through its covariance matrix.
    """
    data = observations.dropna()
    if len(data) < 100:
        raise ValueError("Too few observations to identify a regime model.")

    values = data.to_numpy(dtype=float)
    n_features = values.shape[1]

    best: RegimeModel | None = None
    for n_states in candidate_states:
        model = GaussianHMM(
            n_components=n_states, covariance_type=covariance_type,
            n_iter=n_iter, random_state=random_state,
        )
        try:
            model.fit(values)
            log_likelihood = model.score(values)
        except Exception:
            continue

        if not np.isfinite(log_likelihood):
            continue

        # A non-converged EM run has not found a local optimum, so its likelihood
        # — and therefore its BIC — is not comparable with the others. Selecting
        # on it would mean choosing a state count on the strength of a number
        # that does not mean what BIC assumes it means.
        if not model.monitor_.converged:
            continue

        bic = _bic(log_likelihood, _n_parameters(n_states, n_features), len(values))
        if best is None or bic < best.bic:
            # Order states by the volatility of the market-return dimension, so
            # "state 0" always means the calmest regime regardless of EM's
            # arbitrary labelling.
            variances = np.array([np.atleast_2d(c)[0, 0] for c in model.covars_])
            best = RegimeModel(
                model=model, n_states=n_states, bic=bic,
                state_order=np.argsort(variances),
                feature_names=list(data.columns),
            )

    if best is None:
        raise RuntimeError("No candidate HMM converged.")
    return best


def filtered_state_probabilities(regime: RegimeModel,
                                 observations: pd.DataFrame) -> pd.DataFrame:
    """Causal forward recursion: P(state_t | observations up to t).

    Implemented directly rather than via `predict_proba`, which returns smoothed
    posteriors conditioned on the whole sample and would leak the future.
    """
    data = observations.dropna()
    values = data.to_numpy(dtype=float)

    model = regime.model
    n_states = regime.n_states

    log_start = np.log(np.clip(model.startprob_, 1e-300, None))
    log_transition = np.log(np.clip(model.transmat_, 1e-300, None))

    # Emission log-densities for every (observation, state) pair.
    log_emission = np.empty((len(values), n_states))
    for state in range(n_states):
        covariance = np.atleast_2d(model.covars_[state])
        log_emission[:, state] = multivariate_normal.logpdf(
            values, mean=model.means_[state], cov=covariance, allow_singular=True,
        )

    log_alpha = np.empty((len(values), n_states))
    log_alpha[0] = log_start + log_emission[0]
    log_alpha[0] -= _logsumexp(log_alpha[0])

    for t in range(1, len(values)):
        # log sum_j alpha_{t-1}(j) * A(j,i), done in log space for stability.
        predicted = _logsumexp(log_alpha[t - 1][:, None] + log_transition, axis=0)
        log_alpha[t] = predicted + log_emission[t]
        log_alpha[t] -= _logsumexp(log_alpha[t])

    probabilities = np.exp(log_alpha)

    ordered = probabilities[:, regime.state_order]
    return pd.DataFrame(ordered, index=data.index,
                        columns=[f"regime_prob_{label}" for label in regime.state_labels()])


def smoothed_state_probabilities(regime: RegimeModel,
                                 observations: pd.DataFrame) -> pd.DataFrame:
    """Non-causal posteriors, for offline analysis and plots only.

    Never use these as a trading feature — they condition on the entire sample.
    Provided so the report can show what the model concluded with hindsight, and
    so tests can verify that filtered and smoothed genuinely differ.
    """
    data = observations.dropna()
    probabilities = regime.model.predict_proba(data.to_numpy(dtype=float))

    ordered = probabilities[:, regime.state_order]
    return pd.DataFrame(ordered, index=data.index,
                        columns=[f"regime_prob_{label}" for label in regime.state_labels()])


def _logsumexp(array: np.ndarray, axis: int | None = None) -> np.ndarray:
    maximum = np.max(array, axis=axis, keepdims=True)
    result = maximum + np.log(np.sum(np.exp(array - maximum), axis=axis, keepdims=True))
    return np.squeeze(result, axis=axis) if axis is not None else float(result.item())

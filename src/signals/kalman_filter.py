"""Scalar Kalman filter for tracking a time-varying hedge ratio.

State-space model
-----------------
    state:        beta_t = beta_{t-1} + w_t,   w_t ~ N(0, Q)
    observation:  y_t    = beta_t x_t + v_t,   v_t ~ N(0, R)

The hedge ratio between two cointegrated stocks drifts as their businesses and
capital structures diverge, so a beta fixed at formation goes stale. A random-walk
state captures "slowly varying, no preferred level"; assuming mean reversion in
beta itself would impose structure we have no reason to believe.

Q is not guessed. It is the single free parameter, and it is chosen by maximising
the likelihood via the prediction error decomposition — on training data only.

Why the innovation is the trading signal
----------------------------------------
The one-step-ahead innovation e_t = y_t - beta_{t|t-1} x_t is, under the model,
the part of today's price that the tracked relationship could not explain.
Standardising by its own predicted variance F_t gives a quantity that is N(0,1)
under the null of "the relationship holds". A large |e_t|/sqrt(F_t) is therefore
a statistically calibrated dislocation, directly comparable to the OU s-score.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class KalmanResult:
    """Filtered path of the hedge ratio and its diagnostics."""

    beta: np.ndarray              # filtered E[beta_t | y_1..t]
    beta_variance: np.ndarray     # filtered Var[beta_t | y_1..t]
    innovation: np.ndarray        # e_t = y_t - beta_{t|t-1} x_t
    innovation_variance: np.ndarray  # F_t
    log_likelihood: float

    @property
    def standardised_innovation(self) -> np.ndarray:
        """e_t / sqrt(F_t): N(0,1) under the model. This is the trading signal."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.innovation / np.sqrt(self.innovation_variance)


def kalman_filter_beta(
    x: np.ndarray, y: np.ndarray, q: float, r: float,
    beta0: float, p0: float,
) -> KalmanResult:
    """Run the forward filtering recursion.

    Strictly causal: beta_t is conditioned only on observations up to t, so the
    signal at time t could have been computed in real time on day t.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)

    beta = np.empty(n)
    beta_var = np.empty(n)
    innovation = np.empty(n)
    innovation_var = np.empty(n)

    beta_pred, p_pred = beta0, p0 + q
    log_likelihood = 0.0

    for t in range(n):
        # Predict step for t>0 (t=0 uses the priors set above).
        if t > 0:
            beta_pred = beta[t - 1]
            p_pred = beta_var[t - 1] + q

        # Innovation: what the current relationship failed to predict.
        e = y[t] - beta_pred * x[t]
        f = p_pred * x[t] ** 2 + r

        innovation[t] = e
        innovation_var[t] = f

        if not np.isfinite(f) or f <= 0:
            beta[t], beta_var[t] = beta_pred, p_pred
            continue

        # Update step.
        gain = p_pred * x[t] / f
        beta[t] = beta_pred + gain * e
        beta_var[t] = (1.0 - gain * x[t]) * p_pred

        # Prediction error decomposition of the Gaussian log-likelihood.
        log_likelihood += -0.5 * (np.log(2.0 * np.pi) + np.log(f) + e ** 2 / f)

    return KalmanResult(beta, beta_var, innovation, innovation_var, float(log_likelihood))


def calibrate_q(
    x: np.ndarray, y: np.ndarray, r: float, beta0: float, p0: float,
    log10_range: tuple[float, float] = (-9.0, -3.0), n_points: int = 25,
) -> tuple[float, float]:
    """Choose Q by maximum likelihood over a log-spaced grid.

    Q sets how fast the hedge ratio is allowed to move: too small and the filter
    ignores real drift, too large and it chases noise, destroying the signal. A
    grid search over the likelihood is deterministic and reproducible, unlike a
    gradient optimiser that depends on its starting point.

    Returns (best_q, best_log_likelihood).
    """
    grid = np.logspace(log10_range[0], log10_range[1], n_points)

    best_q, best_ll = grid[0], -np.inf
    for q in grid:
        result = kalman_filter_beta(x, y, q=q, r=r, beta0=beta0, p0=p0)
        if np.isfinite(result.log_likelihood) and result.log_likelihood > best_ll:
            best_q, best_ll = float(q), result.log_likelihood

    return best_q, best_ll


def ols_initialisation(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Warm-start the filter from a static regression on the formation window.

    Returns (beta0, p0, r): the OLS slope, its squared standard error as the
    initial state variance, and the residual variance as the observation noise.
    Starting the filter at the static estimate means the Kalman version can only
    improve on it as evidence accumulates, never start from a worse place.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    denominator = float((x ** 2).sum())
    if denominator <= 0:
        return 0.0, 1.0, 1.0

    # No intercept: the cointegrating relationship is in price levels through
    # the origin, matching the observation equation y = beta*x + v.
    beta0 = float((x * y).sum() / denominator)
    residuals = y - beta0 * x
    dof = max(len(x) - 1, 1)
    r = float((residuals ** 2).sum() / dof)
    p0 = r / denominator

    return beta0, max(p0, 1e-12), max(r, 1e-12)

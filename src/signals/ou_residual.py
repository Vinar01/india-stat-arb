"""Ornstein-Uhlenbeck mean-reversion signal on factor residuals.

Model
-----
The cumulative residual X_t follows

    dX_t = kappa (mu - X_t) dt + sigma dW_t

This SDE has a closed-form solution, so the discretely-sampled process is an
*exact* AR(1) — no Euler discretisation error:

    X_{t+dt} = a + b X_t + eps,   b = exp(-kappa dt),  a = mu (1 - b),
    Var(eps) = sigma^2 (1 - b^2) / (2 kappa)

so fitting an OLS AR(1) and inverting gives exact ML estimates of (kappa, mu, sigma):

    kappa = -ln(b) / dt
    mu    = a / (1 - b)
    sigma = sqrt( Var(eps) * 2 kappa / (1 - b^2) )

Two quantities follow analytically rather than being estimated separately:

    half-life      = ln(2) / kappa
    equilibrium sd = sigma / sqrt(2 kappa)

The trading signal is the s-score, the residual's deviation from its equilibrium
level in units of its equilibrium standard deviation:

    s = (X_t - mu) / sigma_eq

Note the OU process is fitted to the *cumulative* residual, not the residual
return. Residual returns are close to white noise; it is their running sum that
carries the mean-reverting level structure.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# b is exp(-kappa*dt): b<=0 means no exponential decay can produce this fit, and
# b>=1 means the process is a random walk or explosive, not mean-reverting.
_MIN_B = 1e-6
_MAX_B = 1.0 - 1e-6

# Dickey-Fuller critical values for the constant-without-trend case, large sample.
# The DF statistic does not follow a t-distribution under the unit-root null, so
# these tabulated values are required — standard t critical values would reject
# far too often.
DF_CRITICAL_VALUES = {0.01: -3.43, 0.05: -2.86, 0.10: -2.57}


@dataclass(frozen=True)
class OUParams:
    """Fitted OU parameters and the quantities derived from them."""

    kappa: float        # mean-reversion speed, per year
    mu: float           # equilibrium level
    sigma: float        # instantaneous volatility, per sqrt(year)
    half_life: float    # trading days to close half the gap
    sigma_eq: float     # stationary standard deviation
    r_squared: float    # AR(1) fit quality
    n_obs: int
    df_stat: float = np.nan       # Dickey-Fuller statistic for H0: unit root
    df_critical: float = np.nan   # critical value the statistic was compared against

    @property
    def rejects_unit_root(self) -> bool:
        """True when the data are inconsistent with a random walk.

        A finite-sample random walk almost always fits AR(1) with b slightly below
        1, which mechanically implies kappa > 0. Estimating a positive kappa is
        therefore no evidence of mean reversion at all; the unit-root null has to
        be rejected explicitly.
        """
        return np.isfinite(self.df_stat) and self.df_stat < self.df_critical

    @property
    def is_mean_reverting(self) -> bool:
        return np.isfinite(self.kappa) and self.kappa > 0.0 and self.rejects_unit_root


def fit_ou(series: np.ndarray, dt: float = 1.0 / 252.0,
           df_alpha: float = 0.05) -> OUParams:
    """Fit an OU process to one path by exact-AR(1) maximum likelihood.

    `series` is the cumulative residual, `dt` the sampling interval in years, and
    `df_alpha` the significance level for the unit-root test that gates whether
    the fit counts as mean-reverting at all.

    Because the model is an AR(1) by construction, the Dickey-Fuller test needs no
    lag augmentation: the plain DF specification is the correctly specified test.
    """
    values = np.asarray(series, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 30:
        return _degenerate(n)

    x, y = values[:-1], values[1:]

    # OLS of y on x with intercept.
    x_mean, y_mean = x.mean(), y.mean()
    x_centred = x - x_mean
    denominator = (x_centred ** 2).sum()
    if denominator <= 0:
        return _degenerate(n)

    b = float((x_centred * (y - y_mean)).sum() / denominator)
    a = float(y_mean - b * x_mean)

    if not (_MIN_B < b < _MAX_B):
        # No mean reversion: random walk (b>=1) or sign-flipping (b<=0).
        return _degenerate(n)

    residuals = y - (a + b * x)
    # Two parameters estimated (a, b), hence the n-2 correction.
    residual_var = float((residuals ** 2).sum() / max(n - 2, 1))

    # Dickey-Fuller statistic: (b - 1) / se(b), tested against tabulated DF values.
    standard_error = np.sqrt(residual_var / denominator)
    df_stat = (b - 1.0) / standard_error if standard_error > 0 else np.nan
    df_critical = DF_CRITICAL_VALUES.get(df_alpha, DF_CRITICAL_VALUES[0.05])

    kappa = -np.log(b) / dt
    mu = a / (1.0 - b)
    sigma = np.sqrt(residual_var * 2.0 * kappa / (1.0 - b ** 2))
    sigma_eq = sigma / np.sqrt(2.0 * kappa)
    half_life_days = np.log(2.0) / kappa * 252.0

    total_var = float(((y - y_mean) ** 2).sum())
    r_squared = 1.0 - float((residuals ** 2).sum()) / total_var if total_var > 0 else np.nan

    return OUParams(
        kappa=float(kappa), mu=float(mu), sigma=float(sigma),
        half_life=float(half_life_days), sigma_eq=float(sigma_eq),
        r_squared=float(r_squared), n_obs=n,
        df_stat=float(df_stat), df_critical=float(df_critical),
    )


def _degenerate(n_obs: int) -> OUParams:
    return OUParams(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, n_obs,
                    df_stat=np.nan, df_critical=np.nan)


def s_score(current_value: float, params: OUParams) -> float:
    """Standardised deviation from equilibrium.

    Positive s means the residual is rich relative to its equilibrium, so the
    mean-reversion trade is to short it.
    """
    if not params.is_mean_reverting or not np.isfinite(params.sigma_eq) or params.sigma_eq <= 0:
        return np.nan
    return float((current_value - params.mu) / params.sigma_eq)


def compute_ou_signals(
    residual_returns: pd.DataFrame,
    min_half_life: float,
    max_half_life: float,
    dt: float = 1.0 / 252.0,
) -> pd.DataFrame:
    """Fit an OU process per ticker over one window and return signals.

    `residual_returns` is dates x tickers of *residual returns* for a single
    estimation window; they are cumulated internally. The s-score is evaluated at
    the last date of the window, which is the decision date.

    The half-life filter is a tradeability constraint, not a fit criterion:
    faster than `min_half_life` and costs eat the edge, slower than
    `max_half_life` and capital is tied up beyond the rebalancing horizon.
    """
    records = []
    cumulative = residual_returns.cumsum()

    for ticker in cumulative.columns:
        path = cumulative[ticker].dropna()
        if len(path) < 30:
            continue

        params = fit_ou(path.to_numpy(), dt=dt)
        if not params.is_mean_reverting:
            continue
        if not (min_half_life <= params.half_life <= max_half_life):
            continue

        score = s_score(float(path.iloc[-1]), params)
        if not np.isfinite(score):
            continue

        records.append({
            "ticker": ticker,
            "s_score": score,
            "half_life": params.half_life,
            "kappa": params.kappa,
            "sigma_eq": params.sigma_eq,
            "ou_r_squared": params.r_squared,
            "n_obs": params.n_obs,
        })

    return pd.DataFrame(records).set_index("ticker") if records else pd.DataFrame(
        columns=["s_score", "half_life", "kappa", "sigma_eq", "ou_r_squared", "n_obs"]
    )


def simulate_ou(
    kappa: float, mu: float, sigma: float, x0: float,
    n_steps: int, dt: float = 1.0 / 252.0, seed: int | None = None,
) -> np.ndarray:
    """Exact-transition OU simulation, used to validate the estimator.

    Samples from the true transition density rather than an Euler step, so
    recovered parameters test the estimator itself and not the discretisation.
    """
    rng = np.random.default_rng(seed)
    b = np.exp(-kappa * dt)
    step_sd = sigma * np.sqrt((1.0 - b ** 2) / (2.0 * kappa))

    path = np.empty(n_steps)
    path[0] = x0
    for i in range(1, n_steps):
        path[i] = mu + b * (path[i - 1] - mu) + step_sd * rng.standard_normal()
    return path

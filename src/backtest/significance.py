"""Statistical significance testing for backtest results.

A backtest produces one realised path. Reporting its Sharpe ratio as though it
were a population parameter is the single most common way quantitative research
fools itself. Three corrections are applied here.

Probabilistic Sharpe Ratio (Bailey & Lopez de Prado, 2014)
    The probability that the true Sharpe exceeds a benchmark, given the observed
    Sharpe, sample length, skewness and kurtosis. Financial returns are
    negatively skewed and fat tailed, both of which make an observed Sharpe less
    trustworthy than the normal-theory standard error suggests.

Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)
    Corrects for selection bias. Trying many strategies and reporting the best
    guarantees a good-looking Sharpe even with no skill; DSR raises the bar by
    the expected maximum Sharpe attainable by chance given the number of trials.

Stationary block bootstrap (Politis & Romano, 1994)
    Confidence intervals on metric *differences* between strategies. Resampling
    individual days would destroy the autocorrelation and volatility clustering
    in returns; sampling geometrically-distributed blocks preserves them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def probabilistic_sharpe_ratio(returns: pd.Series, benchmark_sharpe: float = 0.0) -> float:
    """P(true Sharpe > benchmark), accounting for skew and kurtosis.

    Both inputs are annualised; the computation is done on the per-period scale.
    """
    returns = returns.dropna()
    n = len(returns)
    if n < 30:
        return np.nan

    sd = returns.std(ddof=1)
    if sd == 0:
        return np.nan

    observed = returns.mean() / sd
    benchmark = benchmark_sharpe / np.sqrt(TRADING_DAYS)

    skew = float(stats.skew(returns))
    kurtosis = float(stats.kurtosis(returns, fisher=False))

    # Standard error of the Sharpe estimator under non-normal returns.
    variance = (1.0 - skew * observed + (kurtosis - 1.0) / 4.0 * observed ** 2) / (n - 1)
    if variance <= 0:
        return np.nan

    return float(stats.norm.cdf((observed - benchmark) / np.sqrt(variance)))


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum Sharpe from `n_trials` independent strategies with no skill.

    Uses the standard extreme-value approximation for the maximum of n Gaussians.
    This is the bar a genuinely skilful strategy must clear.
    """
    if n_trials < 2:
        return 0.0

    euler_mascheroni = 0.5772156649015329
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))

    return float(np.sqrt(sharpe_variance) * ((1.0 - euler_mascheroni) * z1 +
                                             euler_mascheroni * z2))


def deflated_sharpe_ratio(returns: pd.Series, n_trials: int,
                          trial_sharpes: np.ndarray | None = None) -> float:
    """PSR evaluated against the selection-bias-adjusted benchmark.

    `n_trials` is how many strategy configurations were actually evaluated. If
    the Sharpe ratios of those trials are available, their variance is used;
    otherwise a conservative default is assumed.
    """
    returns = returns.dropna()
    if len(returns) < 30:
        return np.nan

    if trial_sharpes is not None and len(trial_sharpes) > 1:
        sharpe_variance = float(np.var(trial_sharpes, ddof=1))
    else:
        # Without the trial distribution, assume unit annualised dispersion —
        # deliberately conservative, so the reported DSR understates skill.
        sharpe_variance = 1.0 / TRADING_DAYS

    threshold = expected_max_sharpe(n_trials, sharpe_variance)
    return probabilistic_sharpe_ratio(returns, benchmark_sharpe=threshold * np.sqrt(TRADING_DAYS))


def stationary_bootstrap_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap index sample.

    Block lengths are geometric with mean `block_size`, which keeps the resampled
    series stationary — unlike fixed-length blocks, which do not.
    """
    p = 1.0 / block_size
    indices = np.empty(n, dtype=int)
    current = rng.integers(0, n)

    for i in range(n):
        indices[i] = current
        if rng.random() < p:
            current = rng.integers(0, n)          # start a new block
        else:
            current = (current + 1) % n           # continue the current block

    return indices


def bootstrap_metric_ci(
    returns: pd.Series,
    metric_fn,
    n_iterations: int = 2000,
    block_size: int = 21,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Block-bootstrap confidence interval for any metric.

    Returns (point_estimate, lower, upper).
    """
    returns = returns.dropna()
    if len(returns) < 30:
        return np.nan, np.nan, np.nan

    rng = np.random.default_rng(seed)
    values = returns.to_numpy()

    samples = np.empty(n_iterations)
    for i in range(n_iterations):
        idx = stationary_bootstrap_indices(len(values), block_size, rng)
        samples[i] = metric_fn(pd.Series(values[idx]))

    tail = (1.0 - confidence) / 2.0
    finite = samples[np.isfinite(samples)]
    if len(finite) == 0:
        return metric_fn(returns), np.nan, np.nan

    return (
        float(metric_fn(returns)),
        float(np.quantile(finite, tail)),
        float(np.quantile(finite, 1.0 - tail)),
    )


def bootstrap_difference_test(
    returns_a: pd.Series,
    returns_b: pd.Series,
    metric_fn,
    n_iterations: int = 2000,
    block_size: int = 21,
    seed: int = 42,
) -> dict[str, float]:
    """Test whether strategy A beats strategy B on a metric.

    Both series are resampled with the *same* block indices so the comparison is
    paired: it preserves the contemporaneous correlation between the strategies,
    which is exactly what makes the difference estimable with useful precision.

    Returns the observed difference, its bootstrap CI, and a two-sided p-value
    for the null that the difference is zero.
    """
    aligned = pd.concat([returns_a, returns_b], axis=1, join="inner").dropna()
    if len(aligned) < 30:
        return {"difference": np.nan, "ci_lower": np.nan,
                "ci_upper": np.nan, "p_value": np.nan}

    a = aligned.iloc[:, 0].to_numpy()
    b = aligned.iloc[:, 1].to_numpy()
    observed = metric_fn(pd.Series(a)) - metric_fn(pd.Series(b))

    rng = np.random.default_rng(seed)
    differences = np.empty(n_iterations)
    for i in range(n_iterations):
        idx = stationary_bootstrap_indices(len(a), block_size, rng)
        differences[i] = metric_fn(pd.Series(a[idx])) - metric_fn(pd.Series(b[idx]))

    finite = differences[np.isfinite(differences)]
    if len(finite) == 0:
        return {"difference": observed, "ci_lower": np.nan,
                "ci_upper": np.nan, "p_value": np.nan}

    # Centre the bootstrap distribution on zero to test the null of no difference.
    centred = finite - finite.mean()
    p_value = float((np.abs(centred) >= abs(observed)).mean())

    return {
        "difference": float(observed),
        "ci_lower": float(np.quantile(finite, 0.025)),
        "ci_upper": float(np.quantile(finite, 0.975)),
        "p_value": p_value,
    }

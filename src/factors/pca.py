"""Rolling PCA risk factors and residual extraction.

Follows Avellaneda & Lee (2010): the cross-section of returns is driven by a few
common factors; what is left over after projecting them out is the idiosyncratic
component that may mean-revert.

Two details matter for correctness:

* PCA is run on the *correlation* matrix (returns standardised by their own
  volatility), not the covariance matrix. Otherwise the highest-variance stocks
  dominate the factor definition purely because of their scale.
* Every window used to define factors and betas ends strictly before the date the
  residual is evaluated on. No factor is ever estimated using the return it is
  later asked to explain.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FactorModel:
    """Factor decomposition fitted on one trailing window."""

    betas: pd.DataFrame          # ticker x factor loadings
    factor_returns: pd.DataFrame # date x factor
    residuals: pd.DataFrame      # date x ticker, in-window residual returns
    r_squared: pd.Series         # ticker -> fraction of variance explained
    explained_variance_ratio: np.ndarray


def fit_factor_model(window_returns: pd.DataFrame, n_components: int) -> FactorModel:
    """Fit a PCA factor model to one window of returns.

    `window_returns` is dates x tickers and must contain only tickers with
    complete data over the window — screening is the caller's job.
    """
    if window_returns.shape[1] < n_components + 1:
        raise ValueError("Need more tickers than factors to identify the model.")

    returns = window_returns.to_numpy(dtype=float)
    means = returns.mean(axis=0)
    stds = returns.std(axis=0, ddof=1)
    stds[stds == 0] = np.nan  # a constant series carries no information

    standardised = (returns - means) / stds
    valid = ~np.isnan(standardised).any(axis=0)
    standardised = standardised[:, valid]
    tickers = window_returns.columns[valid]

    # Eigen-decomposition of the correlation matrix. eigh returns ascending order.
    correlation = np.corrcoef(standardised, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    order = np.argsort(eigenvalues)[::-1][:n_components]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Avellaneda-Lee eigenportfolio weights: eigenvector entries scaled by 1/vol,
    # so a factor is a return series of an actual tradeable portfolio.
    weights = eigenvectors / stds[valid][:, None]
    factor_returns = returns[:, valid] @ weights

    # Regress each stock on the factors (with intercept) to get betas.
    design = np.column_stack([np.ones(len(factor_returns)), factor_returns])
    coefficients, *_ = np.linalg.lstsq(design, returns[:, valid], rcond=None)
    fitted = design @ coefficients
    residuals = returns[:, valid] - fitted

    total_variance = returns[:, valid].var(axis=0, ddof=1)
    residual_variance = residuals.var(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_squared = 1.0 - residual_variance / total_variance

    return FactorModel(
        betas=pd.DataFrame(coefficients[1:].T, index=tickers,
                           columns=[f"pc{i + 1}" for i in range(n_components)]),
        factor_returns=pd.DataFrame(factor_returns, index=window_returns.index,
                                    columns=[f"pc{i + 1}" for i in range(n_components)]),
        residuals=pd.DataFrame(residuals, index=window_returns.index, columns=tickers),
        r_squared=pd.Series(r_squared, index=tickers),
        explained_variance_ratio=eigenvalues / len(correlation),
    )


def select_n_components(window_returns: pd.DataFrame, candidates: list[int]) -> int:
    """Choose the factor count by the Marchenko-Pastur eigenvalue threshold.

    Under the null of pure noise, the correlation matrix eigenvalues of a T x N
    panel fall below (1 + sqrt(N/T))^2. Eigenvalues above that bound carry real
    common structure. This is a derived cutoff, not a hand-picked number.
    """
    returns = window_returns.dropna(axis=1, how="any")
    n_obs, n_assets = returns.shape
    if n_assets < 2:
        return min(candidates)

    eigenvalues = np.linalg.eigvalsh(np.corrcoef(returns.to_numpy(), rowvar=False))
    threshold = (1.0 + np.sqrt(n_assets / n_obs)) ** 2
    n_significant = int((eigenvalues > threshold).sum())

    return int(np.clip(n_significant, min(candidates), max(candidates)))

"""Portfolio construction: convex optimisation for the *shape* of the book.

The book is split into two independent decisions:

* Shape (this module) — relative sizing across names, subject to neutrality and
  concentration constraints. Scale-free: the weights sum to a fixed gross
  exposure of 1.
* Scale (`vol_target.py`) — how much capital to deploy against that shape.

Keeping them separate means a risk decision never silently changes the relative
bets, and lets each be ablated on its own.

Objective
---------
    maximise   alpha' w  -  gamma * w' Sigma w

subject to dollar neutrality, per-sector neutrality, a per-name concentration
cap, and a gross exposure budget. This is the standard mean-variance form; the
risk term is what stops the optimiser piling into a handful of correlated names
that happen to share the strongest signal.
"""
from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd


@dataclass
class OptimisationResult:
    weights: pd.Series
    status: str
    objective_value: float

    @property
    def succeeded(self) -> bool:
        return self.status in {"optimal", "optimal_inaccurate"}


def build_covariance(
    returns: pd.DataFrame,
    shrinkage: float = 0.10,
) -> pd.DataFrame:
    """Ledoit-Wolf style shrinkage of the sample covariance toward a diagonal target.

    With a few hundred names and a one-year window the sample covariance is
    near-singular and its smallest eigenvalues are pure noise — an optimiser will
    happily exploit them and produce extreme weights. Shrinking toward the
    diagonal keeps the matrix well conditioned and the solution stable.
    """
    sample = returns.cov()
    target = np.diag(np.diag(sample.to_numpy()))
    shrunk = (1.0 - shrinkage) * sample.to_numpy() + shrinkage * target

    return pd.DataFrame(shrunk, index=sample.index, columns=sample.columns)


def optimise_weights(
    alpha: pd.Series,
    covariance: pd.DataFrame,
    sectors: pd.Series,
    shortable: pd.Series,
    max_position: float,
    max_sector_net: float,
    max_net_exposure: float,
    risk_aversion: float = 1.0,
    previous_weights: pd.Series | None = None,
    turnover_penalty: float = 0.0,
) -> OptimisationResult:
    """Solve for dollar- and sector-neutral weights.

    `alpha` is the expected-return proxy per name (signal strength, optionally
    scaled by meta-model confidence). `shortable` marks names with a listed
    single-stock future; everything else is constrained non-negative because the
    short simply cannot be executed.

    `turnover_penalty` charges the objective for moving away from
    `previous_weights`. Without it, the optimiser rewrites the whole book every
    rebalance in response to covariance noise even when the alpha vector has not
    changed — trading that costs money and conveys no view. The penalty is in the
    same units as the alpha, so it expresses how much expected edge a unit of
    turnover must earn to be worth paying for.
    """
    tickers = [t for t in alpha.index if t in covariance.index]
    if len(tickers) < 2:
        return OptimisationResult(pd.Series(dtype=float), "infeasible", np.nan)

    alpha_vec = alpha.reindex(tickers).fillna(0.0).to_numpy()
    sigma = covariance.loc[tickers, tickers].to_numpy()
    # Numerical guard: nudge onto the PSD cone so the solver cannot fail on a
    # marginally non-PSD matrix produced by floating-point error.
    sigma = (sigma + sigma.T) / 2.0 + np.eye(len(tickers)) * 1e-10

    w = cp.Variable(len(tickers))

    utility = alpha_vec @ w - risk_aversion * cp.quad_form(w, cp.psd_wrap(sigma))

    if turnover_penalty > 0 and previous_weights is not None:
        prior = previous_weights.reindex(tickers).fillna(0.0).to_numpy()
        utility = utility - turnover_penalty * cp.norm1(w - prior)

    objective = cp.Maximize(utility)

    constraints = [
        cp.sum(w) <= max_net_exposure,        # dollar neutrality, two-sided band
        cp.sum(w) >= -max_net_exposure,
        cp.norm1(w) <= 1.0,                   # gross exposure budget
        cp.abs(w) <= max_position,            # concentration cap
    ]

    # Names without a futures contract cannot be shorted in India.
    not_shortable = ~shortable.reindex(tickers).fillna(False).to_numpy().astype(bool)
    if not_shortable.any():
        constraints.append(w[not_shortable] >= 0)

    # Sector neutrality: net exposure within each sector bounded.
    sector_labels = sectors.reindex(tickers).fillna("UNKNOWN")
    for sector in sector_labels.unique():
        mask = (sector_labels == sector).to_numpy()
        if mask.sum() > 1:
            constraints.append(cp.sum(w[mask]) <= max_sector_net)
            constraints.append(cp.sum(w[mask]) >= -max_sector_net)

    problem = cp.Problem(objective, constraints)
    try:
        problem.solve(solver=cp.CLARABEL)
    except Exception:
        try:
            problem.solve(solver=cp.SCS)
        except Exception:
            return OptimisationResult(pd.Series(0.0, index=tickers), "solver_error", np.nan)

    if w.value is None:
        return OptimisationResult(pd.Series(0.0, index=tickers), str(problem.status), np.nan)

    weights = pd.Series(np.asarray(w.value).ravel(), index=tickers)
    weights[weights.abs() < 1e-6] = 0.0   # discard dust the solver leaves behind

    return OptimisationResult(weights, str(problem.status), float(problem.value))

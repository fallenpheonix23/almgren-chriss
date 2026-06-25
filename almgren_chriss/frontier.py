"""Execution efficient frontier: expected cost vs. variance as lambda varies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import MarketImpactParams, optimal_trajectory


@dataclass
class FrontierPoint:
    lam: float
    expected_cost: float
    variance: float
    stdev: float
    kappa: float


def efficient_frontier(
    X: float,
    T: float,
    N: int,
    params: MarketImpactParams,
    lambdas: np.ndarray,
) -> list[FrontierPoint]:
    """Sweep risk-aversion ``lambda`` and record (cost, variance) of each AC optimum.

    The locus of these points is the efficient frontier of execution: no
    strategy can achieve lower expected cost for a given variance.
    """
    points: list[FrontierPoint] = []
    for lam in lambdas:
        traj = optimal_trajectory(X, T, N, params, lam)
        points.append(
            FrontierPoint(
                lam=float(lam),
                expected_cost=traj.expected_cost,
                variance=traj.variance,
                stdev=traj.stdev,
                kappa=traj.kappa,
            )
        )
    return points


def default_lambda_grid(
    params: MarketImpactParams,
    X: float,
    T: float,
    N: int,
    n_points: int = 40,
    kappaT_range: tuple[float, float] = (0.05, 40.0),
) -> np.ndarray:
    """A geometric lambda grid spanning near-risk-neutral to very urgent.

    The urgency is governed by the dimensionless ``kappa * T``:  small values
    are slow (≈TWAP), large values liquidate front-loaded.  Inverting the
    continuous relation ``kappa**2 = lambda sigma**2 / eta_tilde`` gives
    ``lambda = (kappa)**2 eta_tilde / sigma**2``, so we target a fixed range of
    ``kappa*T`` regardless of the calibration's absolute scale.  This keeps the
    efficient frontier well-resolved for any (sigma, eta) pair.
    """
    tau = T / N
    eta_t = params.eta_tilde(tau)
    kappa = np.geomspace(kappaT_range[0], kappaT_range[1], n_points) / T
    return kappa**2 * eta_t / params.sigma**2

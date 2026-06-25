"""Benchmark execution strategies: TWAP and VWAP.

Both produce an :class:`~almgren_chriss.model.ExecutionTrajectory` scored with
the *same* cost/variance formulas as the Almgren-Chriss optimum, so the three
can be compared apples-to-apples.
"""

from __future__ import annotations

import numpy as np

from .model import ExecutionTrajectory, MarketImpactParams, cost_and_variance


def twap_trajectory(
    X: float, T: float, N: int, params: MarketImpactParams
) -> ExecutionTrajectory:
    """Time-Weighted Average Price: sell an equal slice each interval."""
    tau = T / N
    t = np.linspace(0.0, T, N + 1)
    n = np.full(N, X / N)
    x = X - np.concatenate([[0.0], np.cumsum(n)])
    x[-1] = 0.0
    cost, var = cost_and_variance(x, n, params, tau)
    return ExecutionTrajectory(
        t=t, x=x, n=n, kappa=0.0,
        expected_cost=cost, variance=var, label="TWAP",
    )


def vwap_trajectory(
    X: float,
    T: float,
    N: int,
    params: MarketImpactParams,
    volume_profile: np.ndarray | None = None,
) -> ExecutionTrajectory:
    """Volume-Weighted Average Price: trade in proportion to market volume.

    Parameters
    ----------
    volume_profile:
        Relative expected volume in each of the ``N`` intervals.  If ``None`` a
        canonical U-shaped intraday profile (high at open/close) is used.
    """
    tau = T / N
    t = np.linspace(0.0, T, N + 1)
    if volume_profile is None:
        volume_profile = u_shaped_volume(N)
    w = np.asarray(volume_profile, dtype=float)
    if w.shape[0] != N:
        raise ValueError(f"volume_profile must have length N={N}, got {w.shape[0]}")
    w = w / w.sum()
    n = X * w
    x = X - np.concatenate([[0.0], np.cumsum(n)])
    x[-1] = 0.0
    cost, var = cost_and_variance(x, n, params, tau)
    return ExecutionTrajectory(
        t=t, x=x, n=n, kappa=0.0,
        expected_cost=cost, variance=var, label="VWAP",
    )


def u_shaped_volume(N: int) -> np.ndarray:
    """Canonical U-shaped intraday volume curve (heavy open & close)."""
    u = np.linspace(0.0, 1.0, N)
    # symmetric parabola lifted off zero; minimum mid-session
    profile = 0.3 + (2.0 * (u - 0.5)) ** 2
    return profile / profile.sum()

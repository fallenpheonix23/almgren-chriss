"""Almgren-Chriss (2001) optimal execution model.

Reference: R. Almgren and N. Chriss, "Optimal execution of portfolio
transactions", Journal of Risk 3 (2001) 5-40.

Discrete setup
--------------
We liquidate ``X`` shares over a horizon ``T`` split into ``N`` intervals of
length ``tau = T / N``.  Let ``x_k`` be the holdings remaining at time
``t_k = k * tau`` (so ``x_0 = X`` and ``x_N = 0``) and ``n_k = x_{k-1} - x_k``
the shares sold during interval ``k``.

Price dynamics (arithmetic Brownian motion with linear impact):

    permanent impact   S_k = S_{k-1} + sigma * sqrt(tau) * xi_k - tau * g(n_k / tau)
    temporary impact    ~S_k = S_{k-1} - h(n_k / tau)

with linear specifications

    g(v) = gamma * v          (permanent, gamma in $/share per share)
    h(v) = epsilon * sign(v) + eta * v   (temporary, eta in $/share per share/time)

The expected implementation shortfall (cost) and its variance are

    E[X] = 0.5 * gamma * X**2 + epsilon * sum|n_k| + (eta_tilde/tau) * sum n_k**2
    V[X] = sigma**2 * tau * sum x_k**2

with ``eta_tilde = eta - 0.5 * gamma * tau``.

Minimising ``E[X] + lambda * V[X]`` gives the closed-form trajectory

    x_k = X * sinh(kappa * (T - t_k)) / sinh(kappa * T)

where ``kappa`` solves ``2/tau**2 (cosh(kappa tau) - 1) = lambda sigma**2 / eta_tilde``
and to leading order ``kappa ~ sqrt(lambda sigma**2 / eta_tilde)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MarketImpactParams:
    """Linear market-impact and volatility parameters.

    Attributes
    ----------
    sigma:
        Absolute (arithmetic) volatility, in $/share per unit sqrt(time).
    gamma:
        Permanent (linear) impact coefficient, $/share per share traded.
    eta:
        Temporary (linear) impact coefficient, $/share per (share/time).
    epsilon:
        Fixed temporary cost per share (e.g. half the bid-ask spread).
    """

    sigma: float
    gamma: float
    eta: float
    epsilon: float = 0.0

    def eta_tilde(self, tau: float) -> float:
        """Spread-adjusted temporary impact ``eta - 0.5 * gamma * tau``."""
        val = self.eta - 0.5 * self.gamma * tau
        if val <= 0:
            raise ValueError(
                "eta_tilde <= 0: temporary impact too small relative to "
                "permanent impact for this tau; model is ill-posed."
            )
        return val


@dataclass
class ExecutionTrajectory:
    """A liquidation schedule and its risk/cost characteristics."""

    t: np.ndarray          # time grid, shape (N+1,)
    x: np.ndarray          # holdings remaining at each t_k, shape (N+1,)
    n: np.ndarray          # shares traded in each interval, shape (N,)
    kappa: float           # urgency parameter (0 for risk-neutral)
    expected_cost: float   # E[implementation shortfall], dollars
    variance: float        # V[implementation shortfall], dollars**2
    label: str = "AC"

    @property
    def stdev(self) -> float:
        return float(np.sqrt(max(self.variance, 0.0)))


def solve_kappa(params: MarketImpactParams, lam: float, tau: float) -> float:
    """Solve the discrete urgency equation for ``kappa``.

    Uses the exact discrete relation
    ``cosh(kappa tau) = 1 + 0.5 * lambda sigma**2 tau**2 / eta_tilde``
    rather than the continuous approximation, so trajectories match the
    discrete cost/variance exactly.
    """
    if lam <= 0:
        return 0.0
    eta_t = params.eta_tilde(tau)
    cosh_kt = 1.0 + 0.5 * lam * params.sigma**2 * tau**2 / eta_t
    # arccosh; guard against tiny negative round-off
    kappa = np.arccosh(cosh_kt) / tau
    return float(kappa)


def optimal_trajectory(
    X: float,
    T: float,
    N: int,
    params: MarketImpactParams,
    lam: float,
) -> ExecutionTrajectory:
    """Closed-form Almgren-Chriss optimal liquidation trajectory.

    Parameters
    ----------
    X:
        Total shares to liquidate (X > 0 is a sell program).
    T:
        Execution horizon (same time units as ``sigma``/``eta``).
    N:
        Number of trading intervals.
    params:
        Market impact parameters.
    lam:
        Risk-aversion ``lambda``.  ``lam = 0`` reduces to TWAP (linear).
    """
    tau = T / N
    t = np.linspace(0.0, T, N + 1)
    kappa = solve_kappa(params, lam, tau)

    if kappa == 0.0:
        # risk-neutral: linear ramp (== TWAP holdings)
        x = X * (1.0 - t / T)
    else:
        x = X * np.sinh(kappa * (T - t)) / np.sinh(kappa * T)
    x[0] = X
    x[-1] = 0.0
    n = -np.diff(x)  # shares sold each interval (positive)

    cost, var = cost_and_variance(x, n, params, tau)
    return ExecutionTrajectory(
        t=t, x=x, n=n, kappa=kappa,
        expected_cost=cost, variance=var, label=f"AC (lambda={lam:g})",
    )


def cost_and_variance(
    x: np.ndarray,
    n: np.ndarray,
    params: MarketImpactParams,
    tau: float,
) -> tuple[float, float]:
    """Expected implementation shortfall and its variance for any schedule.

    Works for *any* trajectory (AC, TWAP, VWAP), so the three strategies are
    scored on identical formulas.
    """
    X = x[0]
    eta_t = params.eta_tilde(tau)
    permanent = 0.5 * params.gamma * X**2
    spread = params.epsilon * np.sum(np.abs(n))
    temporary = (eta_t / tau) * np.sum(n**2)
    expected_cost = permanent + spread + temporary
    variance = params.sigma**2 * tau * np.sum(x[1:] ** 2)
    return float(expected_cost), float(variance)


def half_life(kappa: float) -> float:
    """Characteristic liquidation time ``1/kappa`` (np.inf if risk-neutral)."""
    return float("inf") if kappa == 0 else 1.0 / kappa

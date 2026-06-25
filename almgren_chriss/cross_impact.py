"""Multi-asset Almgren-Chriss with a cross-impact matrix.

For a basket of ``d`` correlated assets the scalars become matrices:

* ``H`` -- the (symmetric) temporary cross-impact matrix.  ``H[i, j]`` is the
  price concession on asset ``i`` per unit trading rate of asset ``j``.
* ``C`` -- the price covariance matrix (per unit time), ``C = D rho D`` with
  ``D = diag(sigma)``.

Holdings ``x_k in R^d`` minimising ``E[cost] + lambda * Var`` satisfy the
coupled difference equation

    H (x_{k+1} - 2 x_k + x_{k-1}) = lambda * tau**2 * C * x_k .

Solving the generalised eigenproblem ``C v = mu H v`` decouples the system into
``d`` independent scalar Almgren-Chriss problems, one per eigen-mode with
``cosh(kappa_j tau) = 1 + 0.5 * lambda * tau**2 * mu_j``.  Recombining the modes
gives the optimal multi-asset trajectory in closed form.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


@dataclass
class MultiAssetTrajectory:
    t: np.ndarray          # (N+1,)
    x: np.ndarray          # (N+1, d) holdings
    n: np.ndarray          # (N, d) shares traded per interval
    expected_cost: float
    variance: float
    kappas: np.ndarray     # (d,) per-mode urgency
    labels: list[str]

    @property
    def stdev(self) -> float:
        return float(np.sqrt(max(self.variance, 0.0)))


def build_cross_impact_matrix(eta: np.ndarray, cross: np.ndarray | float) -> np.ndarray:
    """Assemble a symmetric temporary cross-impact matrix ``H``.

    Parameters
    ----------
    eta:
        Own-impact coefficients, shape ``(d,)`` (the diagonal).
    cross:
        Either a scalar correlation-like coupling in ``[-1, 1]`` applied as
        ``H[i,j] = rho * sqrt(eta_i eta_j)``, or a full ``(d, d)`` matrix.
    """
    eta = np.asarray(eta, float)
    d = eta.shape[0]
    if np.isscalar(cross):
        H = np.empty((d, d))
        for i in range(d):
            for j in range(d):
                H[i, j] = eta[i] if i == j else cross * np.sqrt(eta[i] * eta[j])
    else:
        H = np.asarray(cross, float).copy()
        np.fill_diagonal(H, eta)
    H = 0.5 * (H + H.T)  # enforce symmetry
    # require positive definiteness (impact must be a genuine cost)
    if np.min(np.linalg.eigvalsh(H)) <= 0:
        raise ValueError("cross-impact matrix H is not positive definite.")
    return H


def build_covariance(sigma: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """Price covariance ``C = diag(sigma) @ corr @ diag(sigma)``."""
    sigma = np.asarray(sigma, float)
    corr = np.asarray(corr, float)
    D = np.diag(sigma)
    C = D @ corr @ D
    return 0.5 * (C + C.T)


def multi_asset_trajectory(
    X: np.ndarray,
    T: float,
    N: int,
    H: np.ndarray,
    C: np.ndarray,
    lam: float,
    labels: list[str] | None = None,
) -> MultiAssetTrajectory:
    """Closed-form optimal liquidation trajectory for a basket.

    ``X`` is the initial holdings vector (shape ``(d,)``).
    """
    X = np.asarray(X, float)
    d = X.shape[0]
    tau = T / N
    t = np.linspace(0.0, T, N + 1)
    if labels is None:
        labels = [f"asset{i}" for i in range(d)]

    # generalised eigenproblem C v = mu H v ; eigvecs H-orthonormal: V^T H V = I
    mu, V = eigh(C, H)                       # mu ascending, V[:, j] modes

    # mode coordinates of the initial holdings: z0 = V^T H X  (since V^-1 = V^T H)
    z0 = V.T @ H @ X
    kappas = np.zeros(d)
    Z = np.zeros((N + 1, d))                 # mode trajectories
    for j in range(d):
        cosh_kt = 1.0 + 0.5 * lam * tau**2 * mu[j]
        if lam <= 0 or cosh_kt <= 1.0:
            kappas[j] = 0.0
            Z[:, j] = z0[j] * (1.0 - t / T)  # risk-neutral linear ramp
        else:
            kappa = np.arccosh(cosh_kt) / tau
            kappas[j] = kappa
            Z[:, j] = z0[j] * np.sinh(kappa * (T - t)) / np.sinh(kappa * T)

    x = Z @ V.T                              # back to asset coordinates, (N+1, d)
    x[0] = X
    x[-1] = 0.0
    n = -np.diff(x, axis=0)                  # (N, d)

    cost, var = multi_cost_and_variance(x, n, H, C, tau)
    return MultiAssetTrajectory(
        t=t, x=x, n=n, expected_cost=cost, variance=var,
        kappas=kappas, labels=labels,
    )


def multi_cost_and_variance(
    x: np.ndarray, n: np.ndarray, H: np.ndarray, C: np.ndarray, tau: float
) -> tuple[float, float]:
    """Expected temporary-impact cost and timing-risk variance for a basket."""
    # temporary impact: (1/tau) sum_k n_k^T H n_k
    cost = (1.0 / tau) * float(np.einsum("ki,ij,kj->", n, H, n))
    # timing risk: tau sum_k x_k^T C x_k  (over remaining holdings)
    xr = x[1:]
    var = tau * float(np.einsum("ki,ij,kj->", xr, C, xr))
    return cost, var

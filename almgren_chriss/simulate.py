"""Monte-Carlo simulation of execution strategies and implementation shortfall.

We simulate a price path, execute a given trajectory against it (paying
permanent + temporary + spread impact), and measure the realised
*implementation shortfall* relative to the arrival price.

Implementation shortfall (for a sell program of ``X`` shares):

    IS = X * S_0 - sum_k n_k * exec_price_k          (dollars, cost > 0)

Two price models are supported:

* ``"bachelier"`` (arithmetic Brownian motion) -- matches the closed-form
  Almgren-Chriss cost/variance exactly, so it is used to *validate* the model.
* ``"gbm"`` (geometric Brownian motion) -- the more realistic multiplicative
  dynamics requested for backtesting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import ExecutionTrajectory, MarketImpactParams


@dataclass
class ShortfallResult:
    label: str
    shortfall: np.ndarray   # realised IS per path, shape (n_paths,)

    @property
    def mean(self) -> float:
        return float(self.shortfall.mean())

    @property
    def std(self) -> float:
        return float(self.shortfall.std(ddof=1))

    def var_quantile(self, q: float = 0.95) -> float:
        """Cost at the ``q`` quantile -- a VaR-style worst-case execution cost."""
        return float(np.quantile(self.shortfall, q))


def simulate_strategy(
    traj: ExecutionTrajectory,
    S0: float,
    params: MarketImpactParams,
    tau: float,
    n_paths: int = 20_000,
    price_model: str = "gbm",
    drift: float = 0.0,
    antithetic: bool = True,
    rng: np.random.Generator | None = None,
) -> ShortfallResult:
    """Execute ``traj`` against ``n_paths`` simulated price paths.

    Parameters
    ----------
    traj:
        The schedule to execute (``traj.n`` shares per interval).
    S0:
        Arrival (decision) price.
    params:
        Market impact parameters.  ``sigma`` is interpreted as *absolute*
        ($/share/sqrt(time)) for the Bachelier model and converted to a return
        volatility ``sigma / S0`` for GBM.
    price_model:
        ``"gbm"`` or ``"bachelier"``.
    drift:
        Per-unit-time drift of the unaffected price (return drift for GBM,
        absolute drift for Bachelier).  Default 0 (martingale).
    """
    if rng is None:
        rng = np.random.default_rng()
    n = traj.n
    N = n.shape[0]
    X = traj.x[0]
    sqrt_tau = np.sqrt(tau)

    # Brownian increments, shape (n_paths, N).  With antithetic variates we draw
    # half the paths and append their negation: because the shortfall is linear
    # in the Brownian path, the timing-risk noise cancels pairwise in the mean,
    # so E[cost] is estimated with a far smaller standard error (exact for the
    # Bachelier model).  The full distribution / std is unaffected.
    if antithetic:
        half = (n_paths + 1) // 2
        Zh = rng.standard_normal((half, N))
        Z = np.concatenate([Zh, -Zh], axis=0)[:n_paths]
    else:
        Z = rng.standard_normal((n_paths, N))
    sigma_ret = params.sigma / S0
    exec_prices = np.empty((n_paths, N))

    # AC convention: slice k executes at the *start-of-interval* public price
    # S_{k-1} (which already carries prior intervals' noise and permanent
    # impact), paying temporary impact + spread on top.  The slice's *own*
    # permanent impact is applied when evolving to the next interval.  This
    # bookkeeping reproduces the closed-form E[cost] with eta_tilde exactly.
    S_start = np.full(n_paths, float(S0))
    for k in range(N):
        rate = n[k] / tau
        exec_prices[:, k] = (
            S_start - params.eta * rate - params.epsilon * np.sign(n[k])
        )
        if price_model == "bachelier":
            S_next = S_start + drift * tau + params.sigma * sqrt_tau * Z[:, k]
        elif price_model == "gbm":
            S_next = S_start * np.exp(
                (drift - 0.5 * sigma_ret**2) * tau + sigma_ret * sqrt_tau * Z[:, k]
            )
        else:
            raise ValueError(f"unknown price_model {price_model!r}")
        # permanent impact of this slice carries into all future prices
        S_start = S_next - params.gamma * n[k]

    captured = exec_prices @ n            # dollars received, shape (n_paths,)
    shortfall = X * S0 - captured
    return ShortfallResult(label=traj.label, shortfall=shortfall)


def implementation_shortfall_bps(result: ShortfallResult, S0: float, X: float) -> np.ndarray:
    """Convert dollar shortfall to basis points of arrival notional."""
    notional = S0 * X
    return 1e4 * result.shortfall / notional

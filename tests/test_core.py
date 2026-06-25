"""Offline correctness checks for the AC core (no network required).

Run:  ./.venv/bin/python -m pytest tests/ -q
  or:  ./.venv/bin/python tests/test_core.py
"""

from __future__ import annotations

import numpy as np

from almgren_chriss import (
    MarketImpactParams,
    optimal_trajectory,
    twap_trajectory,
    vwap_trajectory,
    cost_and_variance,
    efficient_frontier,
    simulate_strategy,
    build_cross_impact_matrix,
    build_covariance,
    multi_asset_trajectory,
)

P = MarketImpactParams(sigma=0.30, gamma=2.5e-7, eta=2.5e-6, epsilon=0.01)
X, T, N = 1_000_000.0, 5.0, 50
TAU = T / N


def test_risk_neutral_equals_twap():
    """lambda=0 AC trajectory must coincide with TWAP holdings."""
    ac = optimal_trajectory(X, T, N, P, lam=0.0)
    tw = twap_trajectory(X, T, N, P)
    assert np.allclose(ac.x, tw.x, rtol=1e-10)
    assert ac.kappa == 0.0


def test_boundary_conditions():
    ac = optimal_trajectory(X, T, N, P, lam=1e-6)
    assert ac.x[0] == X and ac.x[-1] == 0.0
    assert np.isclose(ac.n.sum(), X)            # all shares sold
    assert np.all(ac.n >= -1e-9)                # monotone liquidation


def test_urgency_monotonicity():
    """Higher lambda -> faster liquidation -> larger kappa, lower variance."""
    lo = optimal_trajectory(X, T, N, P, lam=1e-7)
    hi = optimal_trajectory(X, T, N, P, lam=1e-4)
    assert hi.kappa > lo.kappa
    assert hi.variance < lo.variance            # less timing risk
    assert hi.expected_cost > lo.expected_cost  # ...at higher impact cost


def test_frontier_is_monotone():
    grid = np.geomspace(1e-9, 1e-3, 25)
    pts = efficient_frontier(X, T, N, P, grid)
    costs = [p.expected_cost for p in pts]
    varis = [p.variance for p in pts]
    # as lambda rises cost rises and variance falls (monotone trade-off)
    assert all(c2 >= c1 - 1e-6 for c1, c2 in zip(costs, costs[1:]))
    assert all(v2 <= v1 + 1e-6 for v1, v2 in zip(varis, varis[1:]))


def test_cost_variance_formula_consistency():
    ac = optimal_trajectory(X, T, N, P, lam=5e-6)
    c, v = cost_and_variance(ac.x, ac.n, P, TAU)
    assert np.isclose(c, ac.expected_cost)
    assert np.isclose(v, ac.variance)


def test_simulation_matches_closed_form():
    """Bachelier MC mean/var must match the closed-form to MC error."""
    ac = optimal_trajectory(X, T, N, P, lam=5e-6)
    rng = np.random.default_rng(0)
    res = simulate_strategy(ac, S0=400.0, params=P, tau=TAU,
                            n_paths=40_000, price_model="bachelier", rng=rng)
    assert abs(res.mean - ac.expected_cost) / ac.expected_cost < 0.03
    assert abs(res.std - ac.stdev) / ac.stdev < 0.05


def test_vwap_sells_everything():
    vw = vwap_trajectory(X, T, N, P)
    assert np.isclose(vw.n.sum(), X)
    assert vw.x[-1] == 0.0


def test_multi_asset_reduces_to_scalar():
    """A diagonal H with zero correlation must match two independent scalars."""
    eta = np.array([2.5e-6, 4.0e-6])
    sig = np.array([0.30, 0.45])
    H = build_cross_impact_matrix(eta, cross=0.0)
    C = build_covariance(sig, np.eye(2))
    Xv = np.array([X, 0.7 * X])
    lam = 5e-6
    basket = multi_asset_trajectory(Xv, T, N, H, C, lam)

    # independent scalar solves
    s0 = optimal_trajectory(Xv[0], T, N,
                            MarketImpactParams(sig[0], 0.0, eta[0]), lam)
    s1 = optimal_trajectory(Xv[1], T, N,
                            MarketImpactParams(sig[1], 0.0, eta[1]), lam)
    assert np.allclose(basket.x[:, 0], s0.x, rtol=1e-6, atol=1e-3)
    assert np.allclose(basket.x[:, 1], s1.x, rtol=1e-6, atol=1e-3)


def test_multi_asset_boundary():
    eta = np.array([2.5e-6, 4.0e-6])
    H = build_cross_impact_matrix(eta, cross=0.5)
    C = build_covariance(np.array([0.3, 0.45]), np.array([[1, 0.8], [0.8, 1]]))
    Xv = np.array([X, 0.5 * X])
    b = multi_asset_trajectory(Xv, T, N, H, C, 5e-6)
    assert np.allclose(b.x[0], Xv)
    assert np.allclose(b.x[-1], 0.0)
    assert np.allclose(b.n.sum(axis=0), Xv)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nAll {len(fns)} tests passed.")

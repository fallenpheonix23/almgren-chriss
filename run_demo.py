"""End-to-end Almgren-Chriss demo: SPY, multi-day liquidation.

Pipeline
--------
1. Calibrate sigma/gamma/eta from SPY 5-minute intraday data (yfinance).
2. Build AC optimal, TWAP and VWAP trajectories.
3. Sweep lambda -> efficient frontier; overlay benchmarks.
4. Monte-Carlo each strategy on GBM paths -> implementation shortfall.
5. Validate the closed-form cost/variance against a Bachelier simulation.
6. Two-asset (SPY, QQQ) cross-impact matrix and basket liquidation.

Run:  ./.venv/bin/python run_demo.py  [--ticker SPY] [--ticker2 QQQ]
"""

from __future__ import annotations

import argparse

import numpy as np

from almgren_chriss import (
    MarketImpactParams,
    optimal_trajectory,
    twap_trajectory,
    vwap_trajectory,
    efficient_frontier,
    default_lambda_grid,
    simulate_strategy,
    build_cross_impact_matrix,
    build_covariance,
    multi_asset_trajectory,
)
from almgren_chriss import calibration
from almgren_chriss import plots


def banner(msg: str) -> None:
    print("\n" + "=" * 68 + f"\n{msg}\n" + "=" * 68)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ticker", default="SPY")
    ap.add_argument("--ticker2", default="QQQ")
    ap.add_argument("--shares", type=float, default=1_000_000.0, help="shares to liquidate")
    ap.add_argument("--days", type=float, default=5.0, help="execution horizon in trading days")
    ap.add_argument("--steps", type=int, default=50, help="number of trading intervals")
    ap.add_argument("--paths", type=int, default=20_000, help="Monte-Carlo paths")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    X, T, N = args.shares, args.days, args.steps
    tau = T / N

    # ---------------------------------------------------------------- 1. CALIBRATE
    banner(f"1) Calibrating market impact from {args.ticker} 5-min intraday data")
    cal = calibration.calibrate(args.ticker)
    print(cal.summary())
    params = cal.params
    # arrival price = last close
    S0 = float(calibration.fetch_intraday(args.ticker, period="5d")["Close"].iloc[-1])
    print(f"  arrival price S0 = {S0:.2f}")

    # Guard: if calibrated eta is so small the model is ill-posed for this tau,
    # the demo still proceeds by flagging it (eta_tilde checks happen downstream).
    try:
        params.eta_tilde(tau)
    except ValueError as e:
        print(f"  WARNING: {e}\n  Bumping eta to keep the demo well-posed.")
        params = MarketImpactParams(params.sigma, params.gamma,
                                    params.gamma * tau, params.epsilon)

    # ---------------------------------------------------------------- 2. TRAJECTORIES
    banner("2) Building AC / TWAP / VWAP trajectories")
    lam_mid = default_lambda_grid(params, X, T, N, 3)[1]
    ac = optimal_trajectory(X, T, N, params, lam_mid)
    twap = twap_trajectory(X, T, N, params)
    vwap = vwap_trajectory(X, T, N, params)
    for tr in (ac, twap, vwap):
        print(f"  {tr.label:16s}  E[cost]=${tr.expected_cost:,.0f}  "
              f"stdev=${tr.stdev:,.0f}  kappa={tr.kappa:.3g}")

    # family of AC trajectories across lambda
    lam_family = default_lambda_grid(params, X, T, N, 6)
    ac_family = [optimal_trajectory(X, T, N, params, lm) for lm in lam_family]
    p_fam = plots.plot_ac_family(ac_family, X, args.outdir)
    p_traj = plots.plot_trajectories([ac, twap, vwap], X, args.outdir)
    print(f"  saved {p_fam}\n  saved {p_traj}")

    # ---------------------------------------------------------------- 3. FRONTIER
    banner("3) Efficient frontier (expected cost vs risk)")
    grid = default_lambda_grid(params, X, T, N, 40)
    pts = efficient_frontier(X, T, N, params, grid)
    benchmarks = {
        "TWAP": (twap.stdev, twap.expected_cost),
        "VWAP": (vwap.stdev, vwap.expected_cost),
    }
    p_front = plots.plot_frontier(pts, benchmarks, args.outdir)
    print(f"  frontier spans cost ${pts[0].expected_cost:,.0f} -> "
          f"${pts[-1].expected_cost:,.0f}, stdev ${pts[0].stdev:,.0f} -> "
          f"${pts[-1].stdev:,.0f}\n  saved {p_front}")

    # ---------------------------------------------------------------- 4. SHORTFALL (GBM)
    banner(f"4) Monte-Carlo implementation shortfall ({args.paths:,} GBM paths)")
    results = []
    for tr in (ac, twap, vwap):
        res = simulate_strategy(tr, S0, params, tau, n_paths=args.paths,
                                price_model="gbm", rng=rng)
        results.append(res)
        bps = 1e4 * res.mean / (S0 * X)
        print(f"  {tr.label:16s}  mean=${res.mean:,.0f} ({bps:.1f} bps)  "
              f"std=${res.std:,.0f}  95%VaR=${res.var_quantile(0.95):,.0f}")
    p_hist = plots.plot_shortfall_hist(results, S0, X, args.outdir)
    print(f"  saved {p_hist}")

    # ---------------------------------------------------------------- 5. VALIDATION
    banner("5) Closed-form vs Bachelier-simulation cross-check (AC strategy)")
    val = simulate_strategy(ac, S0, params, tau, n_paths=args.paths,
                            price_model="bachelier", rng=rng)
    print(f"  closed-form   E[cost]=${ac.expected_cost:,.0f}  stdev=${ac.stdev:,.0f}")
    print(f"  simulated     E[cost]=${val.mean:,.0f}  stdev=${val.std:,.0f}")
    rel = abs(val.mean - ac.expected_cost) / ac.expected_cost
    print(f"  relative mean error = {rel:.2%}  "
          f"({'OK' if rel < 0.05 else 'check'})")

    # ---------------------------------------------------------------- 6. CROSS-IMPACT
    banner(f"6) Two-asset cross-impact: {args.ticker} + {args.ticker2}")
    cal2 = calibration.calibrate(args.ticker2)
    print(cal2.summary())
    eta_vec = np.array([max(params.eta, 1e-12), max(cal2.params.eta, 1e-12)])
    sig_vec = np.array([params.sigma, cal2.params.sigma])
    # SPY/QQQ are highly correlated; cross-impact coupling assumed 0.6
    corr = np.array([[1.0, 0.85], [0.85, 1.0]])
    H = build_cross_impact_matrix(eta_vec, cross=0.6)
    C = build_covariance(sig_vec, corr)
    labels = [args.ticker, args.ticker2]
    X_vec = np.array([X, 0.5 * X])
    basket = multi_asset_trajectory(X_vec, T, N, H, C, lam_mid, labels=labels)
    print(f"  basket E[cost]=${basket.expected_cost:,.0f}  stdev=${basket.stdev:,.0f}  "
          f"kappas={np.round(basket.kappas, 3)}")
    p_heat = plots.plot_cross_impact_heatmap(H, labels, args.outdir)
    p_basket = plots.plot_multi_asset_trajectory(basket, X_vec, args.outdir)
    print(f"  saved {p_heat}\n  saved {p_basket}")

    banner("Done. Figures written to ./" + args.outdir)


if __name__ == "__main__":
    main()

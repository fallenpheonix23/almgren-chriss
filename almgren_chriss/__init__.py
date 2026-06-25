"""Almgren-Chriss optimal execution toolkit.

Modules
-------
model        : core AC model, closed-form trajectory, cost/variance.
strategies   : TWAP and VWAP benchmark schedules.
frontier     : execution efficient frontier (cost vs risk).
simulate     : Monte-Carlo GBM/Bachelier backtest and implementation shortfall.
calibration  : eta/gamma/sigma from yfinance 5-minute intraday data.
cross_impact : multi-asset cross-impact matrix and basket liquidation.
plots        : figure helpers.
"""

from .model import (
    MarketImpactParams,
    ExecutionTrajectory,
    optimal_trajectory,
    cost_and_variance,
    solve_kappa,
    half_life,
)
from .strategies import twap_trajectory, vwap_trajectory, u_shaped_volume
from .frontier import efficient_frontier, default_lambda_grid, FrontierPoint
from .simulate import simulate_strategy, ShortfallResult, implementation_shortfall_bps
from .cross_impact import (
    build_cross_impact_matrix,
    build_covariance,
    multi_asset_trajectory,
    MultiAssetTrajectory,
)

__all__ = [
    "MarketImpactParams", "ExecutionTrajectory", "optimal_trajectory",
    "cost_and_variance", "solve_kappa", "half_life",
    "twap_trajectory", "vwap_trajectory", "u_shaped_volume",
    "efficient_frontier", "default_lambda_grid", "FrontierPoint",
    "simulate_strategy", "ShortfallResult", "implementation_shortfall_bps",
    "build_cross_impact_matrix", "build_covariance", "multi_asset_trajectory",
    "MultiAssetTrajectory",
]

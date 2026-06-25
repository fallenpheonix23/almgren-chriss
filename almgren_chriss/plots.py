"""Plotting helpers. All functions save a PNG and return the file path."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np

from .cross_impact import MultiAssetTrajectory
from .frontier import FrontierPoint
from .model import ExecutionTrajectory
from .simulate import ShortfallResult


def _save(fig, outdir: str, name: str) -> str:
    Path(outdir).mkdir(parents=True, exist_ok=True)
    path = str(Path(outdir) / name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_trajectories(
    trajs: list[ExecutionTrajectory], X: float, outdir: str, name: str = "trajectories.png"
) -> str:
    """Holdings-remaining over time for several strategies."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for tr in trajs:
        ax.plot(tr.t, tr.x / X, marker="o", ms=3, lw=1.6, label=tr.label)
    ax.set_xlabel("time")
    ax.set_ylabel("fraction of position remaining")
    ax.set_title("Execution trajectories: Almgren-Chriss vs TWAP vs VWAP")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, outdir, name)


def plot_ac_family(
    trajs: list[ExecutionTrajectory], X: float, outdir: str, name: str = "ac_family.png"
) -> str:
    """AC trajectories across a range of risk-aversion lambdas."""
    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.cm.viridis(np.linspace(0, 1, len(trajs)))
    for tr, col in zip(trajs, cmap):
        ax.plot(tr.t, tr.x / X, lw=1.8, color=col, label=tr.label)
    ax.set_xlabel("time")
    ax.set_ylabel("fraction remaining")
    ax.set_title("Almgren-Chriss trajectory vs risk aversion (lambda up = more urgent)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    return _save(fig, outdir, name)


def plot_frontier(
    points: list[FrontierPoint],
    benchmarks: dict[str, tuple[float, float]] | None,
    outdir: str,
    name: str = "efficient_frontier.png",
) -> str:
    """Expected cost vs. execution risk (stdev). Benchmarks overlaid as markers."""
    fig, ax = plt.subplots(figsize=(8, 5))
    stdevs = [p.stdev for p in points]
    costs = [p.expected_cost for p in points]
    ax.plot(stdevs, costs, "-", color="C0", lw=2, label="AC efficient frontier")
    sc = ax.scatter(stdevs, costs, c=[np.log10(p.lam) for p in points], cmap="plasma", s=18, zorder=3)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("log10(lambda)")
    if benchmarks:
        for lbl, (std, cost) in benchmarks.items():
            ax.scatter([std], [cost], s=90, marker="*", zorder=4, label=lbl)
    ax.set_xlabel("execution risk  (stdev of shortfall, $)")
    ax.set_ylabel("expected cost  ($)")
    ax.set_title("Execution efficient frontier")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, outdir, name)


def plot_shortfall_hist(
    results: list[ShortfallResult],
    S0: float,
    X: float,
    outdir: str,
    name: str = "shortfall_hist.png",
) -> str:
    """Implementation-shortfall distributions (in bps of arrival notional)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    notional = S0 * X
    for res in results:
        bps = 1e4 * res.shortfall / notional
        ax.hist(bps, bins=60, alpha=0.45, label=f"{res.label} (mean {bps.mean():.1f} bps)")
        ax.axvline(bps.mean(), color="k", lw=0.8, ls="--", alpha=0.5)
    ax.set_xlabel("implementation shortfall (bps of arrival notional)")
    ax.set_ylabel("frequency")
    ax.set_title("Implementation shortfall distribution by strategy")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, outdir, name)


def plot_cross_impact_heatmap(
    H: np.ndarray, labels: list[str], outdir: str, name: str = "cross_impact_heatmap.png"
) -> str:
    """Heatmap of the temporary cross-impact matrix."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(H, cmap="magma")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            ax.text(j, i, f"{H[i, j]:.2e}", ha="center", va="center",
                    color="w" if H[i, j] < H.max() * 0.6 else "k", fontsize=8)
    fig.colorbar(im, ax=ax, label="impact ($/share per share/time)")
    ax.set_title("Temporary cross-impact matrix H")
    return _save(fig, outdir, name)


def plot_multi_asset_trajectory(
    traj: MultiAssetTrajectory, X: np.ndarray, outdir: str, name: str = "multi_asset_traj.png"
) -> str:
    """Per-asset holdings over time for the basket liquidation."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, lbl in enumerate(traj.labels):
        ax.plot(traj.t, traj.x[:, i] / X[i], marker="o", ms=3, lw=1.6, label=lbl)
    ax.set_xlabel("time")
    ax.set_ylabel("fraction of position remaining")
    ax.set_title("Multi-asset AC liquidation (cross-impact coupled)")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, outdir, name)

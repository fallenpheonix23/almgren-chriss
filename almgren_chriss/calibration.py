"""Calibrate market-impact parameters (sigma, gamma, eta) from intraday data.

We pull 5-minute OHLCV bars from yfinance and estimate:

* ``sigma`` -- absolute price volatility, from close-to-close increments.
* ``gamma`` (permanent impact) -- Kyle's lambda: the slope of contemporaneous
  price change on *signed* volume.
* ``eta`` (temporary impact) -- from the transient (reverting) component of
  impact: the part of a bar's price move that is given back on the next bar.

Caveats
-------
OHLCV bars do not contain trade direction, so we proxy the sign of each bar's
order flow by the intrabar direction ``sign(close - open)``.  This is a noisy,
teaching-grade estimator (true calibration uses tick/quote data and the
methodology of Almgren et al. 2005, "Direct estimation of equity market
impact").  All estimates are reported with R**2 and observation counts so their
reliability is visible.

Time unit convention: everything is expressed per **trading day**.  With a
6.5-hour session of 5-minute bars there are 78 bars/day, so a bar is
``tau_bar = 1/78`` day.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .model import MarketImpactParams

BARS_PER_DAY = 78           # 6.5h session / 5-min bars
TAU_BAR = 1.0 / BARS_PER_DAY  # bar length in days


ETA_R2_TRUST = 0.05   # below this, the temporary-impact regression is unusable
K_LIQ = 0.5           # ADV/vol anchor: trading 1 ADV/day costs ~K_LIQ daily vols


@dataclass
class CalibrationResult:
    params: MarketImpactParams
    sigma_daily: float
    kyle_lambda: float        # $/share per share (permanent slope)
    gamma_r2: float
    eta_reg: float            # eta from reversion regression ($/share per share/day)
    eta_r2: float
    eta_anchor: float         # eta from ADV/volatility anchor
    eta_source: str           # "regression" or "anchor"
    adv: float                # average daily volume (shares)
    n_obs: int
    ticker: str
    note: str = ""

    def summary(self) -> str:
        return (
            f"Calibration [{self.ticker}]  (n={self.n_obs} bars, ADV={self.adv:,.0f})\n"
            f"  sigma   = {self.sigma_daily:.4f} $/share/sqrt(day)\n"
            f"  gamma   = {self.params.gamma:.3e} $/share per share  "
            f"(Kyle lambda, R^2={self.gamma_r2:.3f})\n"
            f"  eta_reg = {self.eta_reg:.3e}  (reversion regression, R^2={self.eta_r2:.3f})\n"
            f"  eta_anc = {self.eta_anchor:.3e}  (ADV/vol anchor, K_LIQ={K_LIQ})\n"
            f"  eta     = {self.params.eta:.3e}  -> using {self.eta_source}\n"
            f"  epsilon = {self.params.epsilon:.4f} $/share (half-spread proxy)\n"
            + (f"  note: {self.note}\n" if self.note else "")
        )


def fetch_intraday(ticker: str, period: str = "60d", interval: str = "5m") -> pd.DataFrame:
    """Download intraday OHLCV bars via yfinance. Raises on failure (no fallback)."""
    import yfinance as yf

    df = yf.download(
        ticker, period=period, interval=interval,
        auto_adjust=False, progress=False, group_by="column",
    )
    if df is None or df.empty:
        raise RuntimeError(
            f"yfinance returned no {interval} data for {ticker!r} over {period}. "
            "Intraday history is limited (~60d for 5m); try a shorter period or "
            "check connectivity."
        )
    # flatten possible MultiIndex columns (single-ticker download)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    return df


def _ols(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Slope through origin and R**2 for ``y ~ slope * x`` (no intercept)."""
    denom = float(x @ x)
    if denom == 0:
        return 0.0, 0.0
    slope = float(x @ y) / denom
    resid = y - slope * x
    ss_tot = float(y @ y)
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def calibrate_from_bars(df: pd.DataFrame, ticker: str = "") -> CalibrationResult:
    """Estimate (sigma, gamma, eta, epsilon) from a single ticker's 5-min bars."""
    o = df["Open"].to_numpy(float)
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    c = df["Close"].to_numpy(float)
    v = df["Volume"].to_numpy(float)

    # --- volatility: absolute close-to-close increments, per sqrt(day) ---
    dp = np.diff(c)                                  # $ change per bar
    sigma_bar = float(np.std(dp))                    # $/share per bar
    sigma_daily = sigma_bar / np.sqrt(TAU_BAR)       # $/share per sqrt(day)

    # --- signed order flow proxy: intrabar direction * volume ---
    sign = np.sign(c - o)
    sign[sign == 0] = 1.0
    q = (sign * v)[1:]                               # align with dp (length-1)

    # --- permanent impact (Kyle lambda): dp ~ lambda * q ---
    kyle_lambda, gamma_r2 = _ols(dp, q)
    kyle_lambda = abs(kyle_lambda)                   # impact opposes flow sign
    gamma = kyle_lambda

    # --- temporary impact: transient move that reverts next bar ---
    # reversion_{k} = -(dp_{k+1}); regress on q_k -> transient slope (per share)
    if dp.shape[0] > 2:
        rev = -dp[1:]                                # length L-1
        q_lead = q[:-1]
        transient_slope, eta_r2 = _ols(rev, q_lead)
        transient_slope = abs(transient_slope)
    else:
        transient_slope, eta_r2 = 0.0, 0.0

    # h(v) = eta * v with v = shares/day. A bar trades q shares in TAU_BAR days,
    # so rate = q / TAU_BAR and the per-bar price concession is eta * q / TAU_BAR.
    # transient_slope is the concession per share, hence eta = transient_slope * TAU_BAR.
    eta_reg = transient_slope * TAU_BAR

    # --- ADV / volatility anchor for eta -------------------------------------
    # Average daily volume from the bars.  The empirical regularity "trading one
    # full ADV in a day moves price by ~K_LIQ daily volatilities" gives a linear
    # temporary-impact coefficient eta_anchor = K_LIQ * sigma_daily / ADV
    # (units: $/share per (share/day)).  This is robust where the OHLCV
    # reversion regression is buried in noise.
    adv = float(np.mean(v) * BARS_PER_DAY)
    eta_anchor = K_LIQ * sigma_daily / adv if adv > 0 else eta_reg

    # trust the regression only if it explains a meaningful share of variance
    if eta_r2 >= ETA_R2_TRUST and eta_reg > 0:
        eta_used, eta_source = eta_reg, "regression"
    else:
        eta_used, eta_source = eta_anchor, "anchor"

    # --- spread proxy: half the average bar range as fixed per-share cost ---
    epsilon = float(np.mean((h - l) / 2.0) * 0.1)    # 10% of half-range, conservative

    params = MarketImpactParams(
        sigma=sigma_daily, gamma=gamma, eta=eta_used, epsilon=epsilon
    )
    note = ""
    if eta_source == "anchor":
        note = (f"temporary-impact regression R^2={eta_r2:.3f} < {ETA_R2_TRUST} "
                "(OHLCV has no trade signs) -> eta from ADV/vol anchor instead.")
    return CalibrationResult(
        params=params, sigma_daily=sigma_daily, kyle_lambda=kyle_lambda,
        gamma_r2=gamma_r2, eta_reg=eta_reg, eta_r2=eta_r2,
        eta_anchor=eta_anchor, eta_source=eta_source, adv=adv,
        n_obs=int(dp.shape[0]), ticker=ticker or "?", note=note,
    )


def calibrate(ticker: str, period: str = "60d", interval: str = "5m") -> CalibrationResult:
    """End-to-end: download bars and calibrate. Raises if data unavailable."""
    df = fetch_intraday(ticker, period=period, interval=interval)
    return calibrate_from_bars(df, ticker=ticker)

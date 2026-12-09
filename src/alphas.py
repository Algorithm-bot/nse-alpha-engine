"""
Formulaic Alpha Library for NSE Cross-Sectional Research.

Each alpha function accepts ohlcv_dict with keys:
open, high, low, close, volume (each dates x tickers DataFrame)
Returns: dates x tickers DataFrame of raw signals.

All functions are pure vectorized Pandas/NumPy, no ML, no shift(-k),
no full-sample normalization. Volume-based inputs treat zero volume as NaN.

Helper definitions:
- parkinson_vol_k = sqrt( rolling_mean( ln(high/low)^2, k ) / (4 * ln 2) )
- beta_i[t] = rolling 60-day OLS beta of ret_1d_i on mkt_ret_1d (cov/var)
- mkt_ret_1d = equal-weighted cross-sectional mean of same-day returns
- cross_sectional_rank = per-date percentile rank over non-NaN names
"""
import numpy as np
import pandas as pd
from typing import Dict


def _get_ret_1d(ohlcv: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Close-to-close return."""
    return ohlcv["close"].pct_change(fill_method=None)


def _get_ret_kd(ohlcv: Dict[str, pd.DataFrame], k: int) -> pd.DataFrame:
    """k-day return: close[t] / close[t-k] - 1."""
    return ohlcv["close"] / ohlcv["close"].shift(k) - 1


def _get_vol_kd(ohlcv: Dict[str, pd.DataFrame], k: int) -> pd.DataFrame:
    """k-day rolling std of ret_1d."""
    ret_1d = _get_ret_1d(ohlcv)
    return ret_1d.rolling(k, min_periods=k).std(ddof=1)


def _get_rel_vol(ohlcv: Dict[str, pd.DataFrame], window: int = 20) -> pd.DataFrame:
    """Relative volume: volume[t] / rolling_mean(volume, window)[t], mean includes day t."""
    vol = ohlcv["volume"].replace(0, np.nan)
    return vol / vol.rolling(window, min_periods=window).mean()


def _get_mkt_ret_1d(ohlcv: Dict[str, pd.DataFrame]) -> pd.Series:
    """Equal-weighted cross-sectional mean of same-day ret_1d."""
    ret_1d = _get_ret_1d(ohlcv)
    return ret_1d.mean(axis=1)


def _get_beta(ohlcv: Dict[str, pd.DataFrame], window: int = 60) -> pd.DataFrame:
    """Rolling 60-day OLS beta of each stock on market (cov/var)."""
    ret_1d = _get_ret_1d(ohlcv)
    mkt_ret = _get_mkt_ret_1d(ohlcv)

    # Rolling covariance and variance
    # cov(x,y) = E[xy] - E[x]E[y]
    # Use rolling apply for vectorized computation
    def rolling_beta(col_ret: pd.Series) -> pd.Series:
        # Align with market
        df = pd.DataFrame({"stock": col_ret, "mkt": mkt_ret}).dropna()
        if len(df) < window:
            return pd.Series(np.nan, index=col_ret.index)

        # Rolling cov and var
        roll_cov = df["stock"].rolling(window, min_periods=window).cov(df["mkt"])
        roll_var = df["mkt"].rolling(window, min_periods=window).var(ddof=1)
        beta = roll_cov / roll_var
        return beta.reindex(col_ret.index)

    betas = ret_1d.apply(rolling_beta)
    return betas


def _get_parkinson_vol(ohlcv: Dict[str, pd.DataFrame], window: int) -> pd.DataFrame:
    """Parkinson volatility over window."""
    high = ohlcv["high"]
    low = ohlcv["low"]
    # ln(high/low)^2
    hl_ratio = np.log(high / low) ** 2
    # rolling mean
    mean_hl = hl_ratio.rolling(window, min_periods=window).mean()
    # sqrt(mean / (4 * ln 2))
    return np.sqrt(mean_hl / (4 * np.log(2)))


def _cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Per-date percentile rank over non-NaN names."""
    return df.rank(axis=1, pct=True, method="first")


# ============================================================
# ALPHA 01: Vol-Conditioned Reversal
# ============================================================
def alpha_01_vol_conditioned_reversal(ohlcv: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Formula: -ret_5d * rel_vol

    Economic Rationale: High-volume 5-day sell-offs and rallies reflect
    liquidity-driven overreaction that mean-reverts as order flow normalizes.
    Expected sign: negative (reversal), so signal is -ret_5d * rel_vol.
    """
    ret_5d = _get_ret_kd(ohlcv, 5)
    rel_vol = _get_rel_vol(ohlcv, 20)
    signal = -ret_5d * rel_vol
    return signal


# ============================================================
# ALPHA 02: Overnight vs Intraday
# ============================================================
def alpha_02_overnight_vs_intraday(ohlcv: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Formula: rolling_sum(open_t/close_{t-1} - 1, 10) - rolling_sum(close_t/open_t - 1, 10)

    Economic Rationale: Information arrives in overnight gaps while retail
    noise drives intraday reversals. The difference captures informed
    overnight flow vs noise-driven intraday moves.
    Expected sign: positive (overnight momentum > intraday reversal).
    """
    open_ = ohlcv["open"]
    close = ohlcv["close"]

    overnight_ret = open_ / close.shift(1) - 1
    intraday_ret = close / open_ - 1

    overnight_sum = overnight_ret.rolling(10, min_periods=10).sum()
    intraday_sum = intraday_ret.rolling(10, min_periods=10).sum()

    signal = overnight_sum - intraday_sum
    return signal


# ============================================================
# ALPHA 03: Sharpe Momentum
# ============================================================
def alpha_03_sharpe_momentum(ohlcv: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Formula: (ret_60d / vol_60d).shift(5)

    Economic Rationale: Risk-adjusted medium-term trends persist; the 5-day
    skip avoids short-term reversal drag.
    Expected sign: positive (momentum).
    """
    ret_60d = _get_ret_kd(ohlcv, 60)
    vol_60d = _get_vol_kd(ohlcv, 60)
    sharpe = ret_60d / (vol_60d + 1e-12)
    signal = sharpe.shift(5)  # 5-day skip
    return signal


# ============================================================
# ALPHA 04: Amihud Illiquidity Reversion (heavy-tailed, use rank)
# ============================================================
def alpha_04_amihud_illiquidity_reversion(ohlcv: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Formula: rolling_mean(abs(ret_1d) / (close * volume), 20) * (-ret_3d)

    Economic Rationale: Sharp 3-day moves in temporarily illiquid names
    embed a liquidity-provision premium. The Amihud illiquidity measure
    (abs(ret)/dollar_vol) identifies names where liquidity is scarce.

    Heavy-tailed: MUST run with pre_transform="rank" in backtester.
    Expected sign: negative * -ret_3d = positive for reversal.
    """
    close = ohlcv["close"]
    volume = ohlcv["volume"].replace(0, np.nan)
    ret_1d = _get_ret_1d(ohlcv)
    ret_3d = _get_ret_kd(ohlcv, 3)

    # Amihud illiquidity: |ret| / (close * volume) = |ret| / dollar_volume
    dollar_vol = close * volume
    amihud = ret_1d.abs() / (dollar_vol + 1e-12)
    amihud_ma = amihud.rolling(20, min_periods=20).mean()

    signal = amihud_ma * (-ret_3d)
    return signal


# ============================================================
# ALPHA 05: CLV Accumulation
# ============================================================
def alpha_05_clv_accumulation(ohlcv: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Formula: rolling_mean( ((close-low)-(high-close))/(high-low+1e-12) * rel_vol, 10 )

    Economic Rationale: Persistent closes near highs on above-average volume
    proxy institutional accumulation. The Close Location Value (CLV) measures
    where the close sits within the day's range.
    Expected sign: positive (accumulation).
    """
    high = ohlcv["high"]
    low = ohlcv["low"]
    close = ohlcv["close"]
    rel_vol = _get_rel_vol(ohlcv, 20)

    clv = ((close - low) - (high - close)) / (high - low + 1e-12)
    signal = (clv * rel_vol).rolling(10, min_periods=10).mean()
    return signal


# ============================================================
# ALPHA 06: Idiosyncratic Vol Anomaly
# ============================================================
def alpha_06_idiosyncratic_vol_anomaly(ohlcv: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Formula: -rolling_std(ret_1d - beta_i * mkt_ret_1d, 20, ddof=1)

    Economic Rationale: Low-idiosyncratic-volatility stocks outperform
    lottery-demand names (negative idiosyncratic vol premium).
    Expected sign: negative (low idio vol -> higher returns).
    """
    ret_1d = _get_ret_1d(ohlcv)
    mkt_ret = _get_mkt_ret_1d(ohlcv)
    beta = _get_beta(ohlcv, 60)

    # Idiosyncratic return = stock_ret - beta * mkt_ret
    idio_ret = ret_1d.sub(beta.mul(mkt_ret, axis=0), axis=0)
    idio_vol = idio_ret.rolling(20, min_periods=20).std(ddof=1)

    signal = -idio_vol
    return signal


# ============================================================
# ALPHA 07: Quiet Volume Accumulation (corrected from v1)
# ============================================================
def alpha_07_quiet_volume_accumulation(ohlcv: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Formula: rank(rel_vol_10d) - rank(abs(ret_10d))
    where rel_vol_10d = rolling_mean(volume,10)/rolling_mean(volume,60)

    Economic Rationale: Targets *high relative volume without commensurate
    price movement* (stealth accumulation). Corrected from v1 which used
    rank(vol) - rank(ret_10d) and rewarded high volume + falling prices
    (nearly identical to alpha_01). This version is bullish by hypothesis;
    expect it to be an uncertain signal. Report correlation with alpha_01.

    Expected sign: positive (quiet accumulation).
    """
    volume = ohlcv["volume"].replace(0, np.nan)
    close = ohlcv["close"]

    # rel_vol_10d = 10-day avg vol / 60-day avg vol
    vol_10d = volume.rolling(10, min_periods=10).mean()
    vol_60d = volume.rolling(60, min_periods=60).mean()
    rel_vol_10d = vol_10d / (vol_60d + 1e-12)

    # 10-day return
    ret_10d = _get_ret_kd(ohlcv, 10)

    # Cross-sectional ranks
    rank_rel_vol = _cross_sectional_rank(rel_vol_10d)
    rank_abs_ret = _cross_sectional_rank(ret_10d.abs())

    signal = rank_rel_vol - rank_abs_ret
    return signal


# ============================================================
# ALPHA 08: Parkinson Vol Breakout
# ============================================================
def alpha_08_parkinson_vol_breakout(ohlcv: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Formula: (parkinson_vol_5 / (parkinson_vol_30 + 1e-12)) * sign(ret_10d)

    Economic Rationale: Range expansion out of compression, aligned with
    the short-term trend, captures early trend initiation.
    Expected sign: positive (breakout in direction of trend).
    """
    pv_5 = _get_parkinson_vol(ohlcv, 5)
    pv_30 = _get_parkinson_vol(ohlcv, 30)
    ret_10d = _get_ret_kd(ohlcv, 10)

    vol_ratio = pv_5 / (pv_30 + 1e-12)
    signal = vol_ratio * np.sign(ret_10d)
    return signal


# ============================================================
# ALPHA REGISTRY
# ============================================================
ALPHA_REGISTRY = {
    "alpha_01_vol_conditioned_reversal": alpha_01_vol_conditioned_reversal,
    "alpha_02_overnight_vs_intraday": alpha_02_overnight_vs_intraday,
    "alpha_03_sharpe_momentum": alpha_03_sharpe_momentum,
    "alpha_04_amihud_illiquidity_reversion": alpha_04_amihud_illiquidity_reversion,
    "alpha_05_clv_accumulation": alpha_05_clv_accumulation,
    "alpha_06_idiosyncratic_vol_anomaly": alpha_06_idiosyncratic_vol_anomaly,
    "alpha_07_quiet_volume_accumulation": alpha_07_quiet_volume_accumulation,
    "alpha_08_parkinson_vol_breakout": alpha_08_parkinson_vol_breakout,
}

# Alpha configurations (which need rank transform, etc.)
ALPHA_CONFIGS = {
    "alpha_01_vol_conditioned_reversal": {"pre_transform": "none"},
    "alpha_02_overnight_vs_intraday": {"pre_transform": "none"},
    "alpha_03_sharpe_momentum": {"pre_transform": "none"},
    "alpha_04_amihud_illiquidity_reversion": {"pre_transform": "rank"},  # heavy-tailed
    "alpha_05_clv_accumulation": {"pre_transform": "none"},
    "alpha_06_idiosyncratic_vol_anomaly": {"pre_transform": "none"},
    "alpha_07_quiet_volume_accumulation": {"pre_transform": "none"},
    "alpha_08_parkinson_vol_breakout": {"pre_transform": "none"},
}


def compute_all_alphas(ohlcv: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Compute all alphas and return as dict."""
    signals = {}
    for name, func in ALPHA_REGISTRY.items():
        print(f"Computing {name}...")
        signals[name] = func(ohlcv)
    return signals
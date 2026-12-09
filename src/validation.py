"""
Statistical validation: Rank IC, ICIR, Deflated Sharpe Ratio, correlation matrices,
exposure diagnostics.

IS/OOS split: IS = 2018-01-01 to 2022-12-31, OOS = 2023-01-01 to DATA_END_DATE.
This is a single fixed holdout, not walk-forward.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

from src.config import (
    IC_HORIZONS,
    MIN_NAMES_FOR_IC,
    IS_END_DATE,
    OOS_START_DATE,
    DSR_BASE_TRIALS,
    DSR_MIN_EFFECTIVE_TRIALS,
    TRADING_DAYS_PER_YEAR,
)


def compute_rank_ic(
    signal: pd.DataFrame,
    forward_returns: pd.DataFrame,
    min_names: int = MIN_NAMES_FOR_IC,
) -> pd.Series:
    """
    Daily cross-sectional Spearman correlation between signal[t] and forward return[t+h].
    Requires at least min_names per date.
    """
    ic_series = []
    dates = signal.index.intersection(forward_returns.index)

    for dt in dates:
        sig = signal.loc[dt].dropna()
        fwd = forward_returns.loc[dt].dropna()
        common = sig.index.intersection(fwd.index)
        if len(common) >= min_names:
            rho, _ = spearmanr(sig[common], fwd[common])
            ic_series.append(rho)
        else:
            ic_series.append(np.nan)

    return pd.Series(ic_series, index=dates, name="rank_ic")


def compute_icir(ic_series: pd.Series) -> float:
    """ICIR = mean(IC) / std(IC) daily."""
    ic_clean = ic_series.dropna()
    if len(ic_clean) < 2:
        return 0.0
    return ic_clean.mean() / ic_clean.std(ddof=1)


def newey_west_tstat(ic_series: pd.Series, lags: int) -> float:
    """
    Newey-West t-statistic for mean IC with given lags.
    Uses statsmodels OLS with HAC covariance.
    """
    ic_clean = ic_series.dropna()
    if len(ic_clean) < lags + 2:
        return 0.0

    # Regression: IC = alpha + epsilon
    X = np.ones((len(ic_clean), 1))
    y = ic_clean.values

    model = OLS(y, X)
    results = model.fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    t_stat = results.tvalues[0]
    return float(t_stat)


def compute_all_ic(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    horizons: List[int] = IC_HORIZONS,
) -> Dict[int, Dict]:
    """
    Compute Rank IC, ICIR, and Newey-West t-stat for multiple horizons.
    Forward return for horizon h: close[t+h]/close[t] - 1.
    """
    results = {}
    for h in horizons:
        fwd_ret = close.shift(-h) / close - 1
        ic = compute_rank_ic(signal, fwd_ret)
        icir = compute_icir(ic)
        nw_t = newey_west_tstat(ic, lags=h - 1)
        results[h] = {
            "ic_series": ic,
            "mean_ic": float(ic.mean()),
            "std_ic": float(ic.std(ddof=1)),
            "icir": float(icir),
            "nw_tstat": float(nw_t),
            "n_obs": int(ic.notna().sum()),
        }
    return results


# ============================================================
# DEFLATED SHARPE RATIO (Bailey & López de Prado, 2014)
# ============================================================
def deflated_sharpe_ratio(
    sr_list: List[float],
    skew: float,
    kurt: float,
    T: int,
    N_eff: float,
) -> float:
    """
    Compute Deflated Sharpe Ratio (DSR).

    Parameters:
    - sr_list: List of Sharpe ratios (non-annualized daily) for each trial
    - skew: Sample skewness of the selected strategy's daily returns
    - kurt: Raw (Pearson, non-excess) kurtosis of the selected strategy's daily returns
    - T: Number of observations (days)
    - N_eff: Effective number of trials

    Formula:
    V = var(SR_k) across trials (ddof=1)
    g = 0.5772156649 (Euler-Mascheroni)
    SR0 = sqrt(V) * ((1-g) * Phi^-1(1-1/N_eff) + g * Phi^-1(1-1/(N_eff * e)))
    DSR = Phi( (SR - SR0) * sqrt(T-1) / sqrt(1 - skew*SR + (kurt-1)/4 * SR^2) )

    Returns DSR in [0, 1].
    """
    if len(sr_list) < 2:
        return 0.5

    V = np.var(sr_list, ddof=1)
    if V <= 1e-12:
        return 0.5

    g = 0.5772156649  # Euler-Mascheroni constant
    N_eff = max(N_eff, DSR_MIN_EFFECTIVE_TRIALS)

    # Expected maximum under null
    z1 = norm.ppf(1 - 1 / N_eff)
    z2 = norm.ppf(1 - 1 / (N_eff * np.e))
    SR0 = np.sqrt(V) * ((1 - g) * z1 + g * z2)

    # Selected strategy's SR (first in list by convention)
    SR = sr_list[0]

    # Denominator correction for non-normal returns
    denom = np.sqrt(1 - skew * SR + (kurt - 1) / 4 * SR**2)
    if denom <= 0:
        denom = 1.0

    z = (SR - SR0) * np.sqrt(T - 1) / denom
    dsr = norm.cdf(z)

    return float(np.clip(dsr, 0.0, 1.0))


def compute_dsr_for_alpha(
    net_returns: pd.Series,
    all_alphas_net_returns: Dict[str, pd.Series],
    extra_trials: int = 0,
) -> Dict:
    """
    Compute DSR for a single alpha given all alphas' net returns.

    Uses IS window only. Returns dict with DSR, SR0, N_eff, etc.
    """
    # Compute daily Sharpe (non-annualized) for each alpha
    sr_dict = {}
    for name, rets in all_alphas_net_returns.items():
        rets_clean = rets.dropna()
        if len(rets_clean) > 1 and rets_clean.std(ddof=1) > 0:
            sr_dict[name] = rets_clean.mean() / rets_clean.std(ddof=1)
        else:
            sr_dict[name] = 0.0

    # Correlation matrix of net returns
    ret_df = pd.DataFrame(all_alphas_net_returns)
    corr_matrix = ret_df.corr()
    rho_bar = corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].mean()

    M = DSR_BASE_TRIALS + extra_trials
    N_eff = rho_bar + (1 - rho_bar) * M
    N_eff = max(N_eff, DSR_MIN_EFFECTIVE_TRIALS)

    # Target alpha's stats
    target_rets = net_returns.dropna()
    T = len(target_rets)
    SR = target_rets.mean() / target_rets.std(ddof=1) if target_rets.std(ddof=1) > 0 else 0.0
    skew = target_rets.skew()
    kurt = target_rets.kurtosis() + 3  # Pearson (raw) kurtosis

    sr_list = list(sr_dict.values())
    dsr = deflated_sharpe_ratio(sr_list, skew, kurt, T, N_eff)

    return {
        "dsr": dsr,
        "sr": SR,
        "sr0": float(np.sqrt(np.var(sr_list, ddof=1)) * ((1 - 0.5772156649) * norm.ppf(1 - 1/N_eff) + 0.5772156649 * norm.ppf(1 - 1/(N_eff * np.e)))) if len(sr_list) > 1 else 0.0,
        "N_eff": float(N_eff),
        "N_naive": float(M),
        "rho_bar": float(rho_bar),
        "skew": float(skew),
        "kurt": float(kurt),
        "T": int(T),
        "all_sr": sr_dict,
    }


def compute_correlation_matrix(
    returns_dict: Dict[str, pd.Series],
    window: str = "full",
) -> pd.DataFrame:
    """
    Pairwise correlation of daily net return streams.
    window: "full", "IS", or "OOS"
    """
    df = pd.DataFrame(returns_dict)
    if window == "IS":
        df = df[df.index <= IS_END_DATE]
    elif window == "OOS":
        df = df[df.index >= OOS_START_DATE]
    return df.corr()


def compute_exposure_diagnostics(
    weights: pd.DataFrame,
    benchmark_returns: pd.Series,
    sector_map: Dict[str, str],
    window_start: Optional[str] = None,
    window_end: Optional[str] = None,
) -> Dict:
    """
    Compute beta to benchmark, average absolute net sector weight, average gross.
    """
    if window_start:
        weights = weights[weights.index >= window_start]
    if window_end:
        weights = weights[weights.index <= window_end]

    # Portfolio returns (net of costs not needed, just weight * benchmark)
    # Beta = cov(portfolio, bench) / var(bench)
    # Use mul(axis=0) to broadcast benchmark returns across all columns
    held = weights.shift(1).fillna(0)
    port_ret = held.mul(benchmark_returns, axis=0).sum(axis=1).fillna(0)
    bench_aligned = benchmark_returns.reindex(port_ret.index).fillna(0)

    # Handle both Series and DataFrame cases
    if isinstance(bench_aligned, pd.DataFrame):
        bench_series = bench_aligned.squeeze()
    else:
        bench_series = bench_aligned
    bench_std = bench_series.std()
    bench_var = bench_series.var()

    if bench_std > 0 and len(port_ret) > 10:
        beta = port_ret.cov(bench_series) / bench_var
    else:
        beta = 0.0

    # Sector exposure
    sectors = pd.Series(sector_map)
    sector_exposure = {}
    for sector in sectors.unique():
        sector_tickers = sectors[sectors == sector].index.tolist()
        sector_tickers = [t for t in sector_tickers if t in weights.columns]
        if sector_tickers:
            net_w = weights[sector_tickers].sum(axis=1)
            sector_exposure[sector] = net_w.abs().mean()

    avg_abs_net_sector = np.mean(list(sector_exposure.values())) if sector_exposure else 0.0
    avg_gross = weights.abs().sum(axis=1).mean()

    return {
        "beta_to_benchmark": float(beta),
        "avg_abs_net_sector_weight": float(avg_abs_net_sector),
        "avg_gross_exposure": float(avg_gross),
        "sector_exposure": {k: float(v) for k, v in sector_exposure.items()},
    }


def regime_breakdown(
    net_returns: pd.Series,
    benchmark_returns: pd.Series,
    regimes: Dict[str, Tuple[str, Optional[str]]],
) -> Dict:
    """
    Compute metrics for each regime period.
    """
    from src.backtester import compute_metrics_window
    from src.config import TRADING_DAYS_PER_YEAR, SQRT_252

    results = {}
    for name, (start, end) in regimes.items():
        if end is None:
            end = net_returns.index[-1].strftime("%Y-%m-%d")

        mask = (net_returns.index >= start) & (net_returns.index <= end)
        net_w = net_returns[mask]
        bench_w = benchmark_returns[mask]

        if len(net_w) < 10:
            results[name] = {"error": "insufficient data"}
            continue

        ann_ret = net_w.mean() * TRADING_DAYS_PER_YEAR
        ann_vol = net_w.std(ddof=1) * SQRT_252
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0

        equity = (1 + net_w).cumprod()
        running_max = equity.cummax()
        max_dd = ((equity - running_max) / running_max).min()

        bench_ret = bench_w.mean() * TRADING_DAYS_PER_YEAR

        results[name] = {
            "start": start,
            "end": end,
            "n_days": int(len(net_w)),
            "ann_return": float(ann_ret),
            "ann_vol": float(ann_vol),
            "sharpe": float(sharpe),
            "max_drawdown": float(max_dd),
            "benchmark_ann_return": float(bench_ret),
            "in_IS": end <= IS_END_DATE,
        }

    return results
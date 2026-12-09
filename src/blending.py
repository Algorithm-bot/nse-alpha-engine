"""
Alpha combination / blending module.

Three blend methods operating on SIGNALS (not return streams):
1. Equal_Weight_Blend: w_k = 1/K
2. Inverse_Vol_Blend: w_k[t] ∝ 1 / vol_k[t-1], normalized, vol_k = trailing 60-day std of standalone net-10bps returns, lagged 1 extra day
3. Rolling_Ridge_Blend: Non-negative L2-regularized regression (Britten-Jones style)

All blends use cross-sectional z-scores of (rank-transformed if configured) signals,
winsorized at ±3, then passed through CrossSectionalBacktester.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from typing import Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

from src.config import RIDGE_LOOKBACK, RIDGE_LAMBDA_CANDIDATES, RIDGE_REBALANCE_FREQ
from src.backtester import CrossSectionalBacktester, BacktestConfig


def _zscore_winsorize(signal: pd.DataFrame, cap: float = 3.0) -> pd.DataFrame:
    """Cross-sectional z-score then winsorize at ±cap."""
    # Cross-sectional mean and std
    cs_mean = signal.mean(axis=1)
    cs_std = signal.std(axis=1, ddof=1)

    z = signal.sub(cs_mean, axis=0).div(cs_std.replace(0, np.nan), axis=0)
    return z.clip(-cap, cap)


def _prepare_alpha_signals(
    alpha_signals: Dict[str, pd.DataFrame],
    alpha_configs: Dict[str, Dict],
    common_index: pd.Index,
    common_columns: pd.Index,
) -> Dict[str, pd.DataFrame]:
    """
    Prepare signals for blending: align, apply rank transform if configured,
    then z-score and winsorize.
    """
    prepared = {}
    for name, signal in alpha_signals.items():
        # Align
        sig = signal.reindex(index=common_index, columns=common_columns)

        # Apply pre-transform if configured
        config = alpha_configs.get(name, {})
        if config.get("pre_transform") == "rank":
            sig = sig.rank(axis=1, pct=True, method="first")

        # Z-score and winsorize
        sig_z = _zscore_winsorize(sig, cap=3.0)
        prepared[name] = sig_z

    return prepared


class EqualWeightBlend:
    """Equal weight blend: w_k = 1/K."""

    def __init__(self, alpha_names: List[str]):
        self.alpha_names = alpha_names
        self.weights_ = None

    def fit(self, signals: Dict[str, pd.DataFrame]) -> "EqualWeightBlend":
        K = len(self.alpha_names)
        dates = signals[self.alpha_names[0]].index
        self.weights_ = pd.DataFrame(
            1.0 / K, index=dates, columns=self.alpha_names
        )
        return self

    def combine(self, signals: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        if self.weights_ is None:
            self.fit(signals)
        combined = pd.DataFrame(0.0, index=signals[self.alpha_names[0]].index, columns=signals[self.alpha_names[0]].columns)
        for name in self.alpha_names:
            combined += self.weights_[name].values[:, np.newaxis] * signals[name].values
        return combined


class InverseVolBlend:
    """
    Inverse volatility blend: w_k[t] ∝ 1 / vol_k[t-1]
    vol_k = trailing 60-day std of standalone net-10bps returns, lagged 1 extra day.
    """

    def __init__(self, alpha_names: List[str], lookback: int = 60):
        self.alpha_names = alpha_names
        self.lookback = lookback
        self.weights_ = None

    def fit(
        self,
        signals: Dict[str, pd.DataFrame],
        standalone_net_returns: Dict[str, pd.Series],
    ) -> "InverseVolBlend":
        dates = signals[self.alpha_names[0]].index
        weights_df = pd.DataFrame(index=dates, columns=self.alpha_names, dtype=float)

        for name in self.alpha_names:
            rets = standalone_net_returns[name].reindex(dates)
            # Trailing 60-day std, lagged 1 extra day
            vol = rets.rolling(self.lookback, min_periods=self.lookback).std(ddof=1).shift(1)
            inv_vol = 1.0 / vol.replace(0, np.nan)
            weights_df[name] = inv_vol

        # Normalize to sum 1 each day
        row_sum = weights_df.sum(axis=1)
        weights_df = weights_df.div(row_sum.replace(0, np.nan), axis=0).fillna(1.0 / len(self.alpha_names))
        self.weights_ = weights_df
        return self

    def combine(self, signals: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        if self.weights_ is None:
            raise ValueError("Must call fit first")
        combined = pd.DataFrame(0.0, index=signals[self.alpha_names[0]].index, columns=signals[self.alpha_names[0]].columns)
        for name in self.alpha_names:
            combined += self.weights_[name].values[:, np.newaxis] * signals[name].values
        return combined


class RollingRidgeBlend:
    """
    Rolling Ridge blend (non-negative, L2-regularized).
    Britten-Jones style: min_w ||1 - R w||^2 + λ||w||^2 s.t. w >= 0
    where R = trailing 252 days of standalone net returns, each scaled by its std.
    Rebalanced monthly. λ chosen from {0.1, 1, 10} using IS data only.
    """

    def __init__(
        self,
        alpha_names: List[str],
        lookback: int = RIDGE_LOOKBACK,
        rebalance_freq: str = RIDGE_REBALANCE_FREQ,
        lambda_grid: List[float] = RIDGE_LAMBDA_CANDIDATES,
    ):
        self.alpha_names = alpha_names
        self.lookback = lookback
        self.rebalance_freq = rebalance_freq
        self.lambda_grid = lambda_grid
        self.weights_ = None
        self.best_lambda_ = None

    def _select_lambda_is(
        self,
        standalone_net_returns: Dict[str, pd.Series],
        is_end_date: str,
    ) -> float:
        """Select best λ using IS data only (up to is_end_date)."""
        # This is a simplified selection - in practice we'd evaluate each λ on IS
        # For now, use the middle value as default (will be overridden by run_research.py)
        return self.lambda_grid[1]  # 1.0

    def fit(
        self,
        signals: Dict[str, pd.DataFrame],
        standalone_net_returns: Dict[str, pd.Series],
        is_end_date: str,
        lambda_override: Optional[float] = None,
    ) -> "RollingRidgeBlend":
        dates = signals[self.alpha_names[0]].index

        # Select λ
        if lambda_override is not None:
            best_lambda = lambda_override
        else:
            best_lambda = self._select_lambda_is(standalone_net_returns, is_end_date)
        self.best_lambda_ = best_lambda

        # Prepare returns matrix R (scaled by std)
        ret_df = pd.DataFrame({name: standalone_net_returns[name].reindex(dates) for name in self.alpha_names})
        ret_std = ret_df.std(ddof=1).replace(0, 1.0)
        R_scaled = ret_df / ret_std

        # Month-end rebalance dates (use business day index)
        rebalance_dates = dates.to_series().resample(self.rebalance_freq).last().dropna().index
        # Align rebalance dates to actual index dates (nearest previous business day)
        rebalance_dates = dates[dates.get_indexer(rebalance_dates, method="pad")]

        weights_list = []
        weight_dates = []

        for d in rebalance_dates:
            # Trailing lookback days up to and including d
            train_end = R_scaled.index.get_loc(d)
            train_start = max(0, train_end - self.lookback + 1)
            R_train = R_scaled.iloc[train_start:train_end + 1].dropna(how="all")

            if len(R_train) < 60:  # minimum window
                w = np.ones(len(self.alpha_names)) / len(self.alpha_names)
            else:
                # Target is vector of ones (Britten-Jones)
                y = np.ones(len(R_train))
                X = R_train.values

                # Ridge with non-negative constraint
                ridge = Ridge(alpha=best_lambda, positive=True, fit_intercept=False, random_state=42)
                ridge.fit(X, y)
                w = ridge.coef_

                if w.sum() == 0:
                    w = np.ones(len(self.alpha_names)) / len(self.alpha_names)
                else:
                    w = w / w.sum()

            weights_list.append(w)
            weight_dates.append(d)

        # Forward-fill weights to daily frequency
        weights_df = pd.DataFrame(weights_list, index=weight_dates, columns=self.alpha_names)
        weights_df = weights_df.reindex(dates).ffill().fillna(1.0 / len(self.alpha_names))
        self.weights_ = weights_df
        return self

    def combine(self, signals: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        if self.weights_ is None:
            raise ValueError("Must call fit first")
        combined = pd.DataFrame(0.0, index=signals[self.alpha_names[0]].index, columns=signals[self.alpha_names[0]].columns)
        for name in self.alpha_names:
            combined += self.weights_[name].values[:, np.newaxis] * signals[name].values
        return combined


def run_all_blends(
    selected_alphas: List[str],
    alpha_signals: Dict[str, pd.DataFrame],
    alpha_configs: Dict[str, Dict],
    standalone_results: Dict[str, Dict],  # contains net_returns, etc.
    ohlcv: Dict[str, pd.DataFrame],
    backtest_config: BacktestConfig,
    is_end_date: str,
    lambda_override: Optional[float] = None,
) -> Dict[str, Dict]:
    """
    Run all three blends on selected alphas.
    Returns dict with blend results.
    """
    # Prepare signals
    common_index = alpha_signals[selected_alphas[0]].index
    common_columns = alpha_signals[selected_alphas[0]].columns
    prepared_signals = _prepare_alpha_signals(
        {k: alpha_signals[k] for k in selected_alphas},
        alpha_configs,
        common_index,
        common_columns,
    )

    # Extract standalone net returns
    standalone_net_returns = {}
    for name in selected_alphas:
        standalone_net_returns[name] = standalone_results[name]["net_returns"]

    # Equal Weight
    ew_blend = EqualWeightBlend(selected_alphas)
    ew_blend.fit(prepared_signals)
    ew_combined = ew_blend.combine(prepared_signals)

    # Inverse Vol
    iv_blend = InverseVolBlend(selected_alphas)
    iv_blend.fit(prepared_signals, standalone_net_returns)
    iv_combined = iv_blend.combine(prepared_signals)

    # Rolling Ridge
    rr_blend = RollingRidgeBlend(selected_alphas)
    rr_blend.fit(prepared_signals, standalone_net_returns, is_end_date, lambda_override)
    rr_combined = rr_blend.combine(prepared_signals)

    # Backtest each blend
    bt = CrossSectionalBacktester(backtest_config)

    results = {}

    for blend_name, combined_signal in [
        ("Equal_Weight_Blend", ew_combined),
        ("Inverse_Vol_Blend", iv_combined),
        ("Rolling_Ridge_Blend", rr_combined),
    ]:
        res = bt.run(
            combined_signal,
            ohlcv["close"],
            ohlcv["returns_cc"],
            ohlcv["traded_value"],
        )
        results[blend_name] = {
            "signal": combined_signal,
            "weights": res.weights,
            "held": res.held,
            "gross_returns": res.gross_returns,
            "net_returns": res.net_returns,
            "turnover_series": res.turnover_series,
            "cost_series": res.cost_series,
            "flat_days": res.flat_days,
            "metrics": res.metrics,
            "blend_weights": ew_blend.weights_ if blend_name == "Equal_Weight_Blend" else
                            iv_blend.weights_ if blend_name == "Inverse_Vol_Blend" else
                            rr_blend.weights_,
        }

    return results
"""
Cross-sectional backtester with zero-lookahead guarantees.

Execution timing convention (exec_lag=1):
- weights[t] uses data through close of day t
- held[t+1] = weights[t]
- return on day t+1 = sum(held[t+1] * returns_cc[t+1])
This assumes MOC execution at day-t closing auction price.

exec_lag=2 variant trades one day later (at t+1 close).
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass
class BacktestConfig:
    cost_bps: float = 10.0
    max_weight: float = 0.05
    winsorize_pct: Optional[Tuple[float, float]] = (1, 99)
    min_names: int = 30
    min_liquidity_inr: float = 2e8
    pre_transform: str = "none"  # "none" or "rank"
    exec_lag: int = 1
    short_borrow_bps_annual: float = 0.0


@dataclass
class BacktestResult:
    weights: pd.DataFrame  # target weights (dated at signal formation)
    held: pd.DataFrame     # held weights (shifted by exec_lag)
    gross_returns: pd.Series
    net_returns: pd.Series
    turnover_series: pd.Series  # one-way turnover (0.5 * L1)
    cost_series: pd.Series
    flat_days: pd.Series  # boolean, True if flat
    metrics: Dict


class CrossSectionalBacktester:
    """
    Vectorized cross-sectional backtester with per-leg water-filling cap enforcement.
    """

    def __init__(self, config: Optional[BacktestConfig] = None, **kwargs):
        if config is None:
            config = BacktestConfig(**kwargs)
        self.config = config

    def _winsorize(self, signal: pd.Series, pct: Tuple[float, float]) -> pd.Series:
        """Cross-sectional winsorization at given percentiles."""
        lower, upper = np.percentile(signal.dropna(), pct)
        return signal.clip(lower, upper)

    def _rank_transform(self, signal: pd.Series) -> pd.Series:
        """Cross-sectional rank (percentile)."""
        return signal.rank(pct=True, method="first")

    def _demean(self, signal: pd.Series) -> pd.Series:
        """Cross-sectional demeaning."""
        return signal - signal.mean()

    def _split_legs(self, signal: pd.Series) -> Tuple[pd.Series, pd.Series]:
        """Split into long/short legs, each summing to +/-0.5."""
        long_mask = signal > 0
        short_mask = signal < 0

        long_signal = signal.where(long_mask, 0.0)
        short_signal = signal.where(short_mask, 0.0)

        long_sum = long_signal.sum()
        short_sum = short_signal.sum()

        if long_sum > 0:
            long_weights = long_signal / long_sum * 0.5
        else:
            long_weights = pd.Series(0.0, index=signal.index)

        if short_sum < 0:
            short_weights = short_signal / short_sum * (-0.5)
        else:
            short_weights = pd.Series(0.0, index=signal.index)

        return long_weights, short_weights

    def _waterfill_cap(self, leg: pd.Series, cap: float) -> pd.Series:
        """
        Per-leg water-filling cap enforcement.
        Repeatedly clips names above cap, freezes them, redistributes excess.
        """
        if cap is None:
            return leg

        leg = leg.copy()
        frozen = pd.Series(False, index=leg.index)
        target_sum = leg.sum()  # should be 0.5 or -0.5

        while True:
            # Find unfrozen names exceeding cap
            excess_mask = (~frozen) & (leg.abs() > cap + 1e-12)
            if not excess_mask.any():
                break

            # Clip excess names to cap (preserving sign)
            excess_names = leg.index[excess_mask]
            for name in excess_names:
                sign = np.sign(leg[name])
                leg[name] = sign * cap
                frozen[name] = True

            # Redistribute excess to unfrozen names proportionally
            current_sum = leg.sum()
            diff = target_sum - current_sum
            if abs(diff) < 1e-12:
                break

            unfrozen_mask = ~frozen
            unfrozen_weights = leg[unfrozen_mask]
            unfrozen_sum = unfrozen_weights.sum()

            if unfrozen_sum == 0:
                # All remaining are frozen but we still have diff - shouldn't happen
                break

            # Redistribute proportionally
            leg[unfrozen_mask] += diff * (unfrozen_weights / unfrozen_sum)

        return leg

    def _compute_tradable_universe(
        self,
        signal: pd.DataFrame,
        close: pd.DataFrame,
        traded_value: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute daily tradable universe mask.
        Eligible iff: signal finite, close finite, trailing-20-day median traded_value >= min_liquidity_inr.
        """
        # Signal finite
        sig_finite = signal.notna()

        # Close finite
        close_finite = close.notna()

        # Trailing 20-day median traded_value
        tv_median = traded_value.rolling(20, min_periods=1).median()
        liquid = tv_median >= self.config.min_liquidity_inr

        eligible = sig_finite & close_finite & liquid
        return eligible

    def _check_min_names(self, eligible: pd.DataFrame) -> pd.Series:
        """Check if enough names for both legs, return flat_days boolean series."""
        n_eligible = eligible.sum(axis=1)
        min_per_leg = int(np.ceil(0.5 / self.config.max_weight)) if self.config.max_weight else 1
        n_long = (eligible).sum(axis=1)  # will be filtered by signal sign later
        # We check total eligible names and that each leg can have min_per_leg
        # Actual check happens after signal split
        flat = n_eligible < self.config.min_names
        return flat

    def run(
        self,
        signal: pd.DataFrame,
        close: pd.DataFrame,
        returns_cc: pd.DataFrame,
        traded_value: pd.DataFrame,
    ) -> BacktestResult:
        """
        Run backtest on a single signal.

        Parameters:
        - signal: DataFrame (dates x tickers) of raw signals
        - close: DataFrame (dates x tickers) of close prices
        - returns_cc: DataFrame (dates x tickers) of close-to-close returns
        - traded_value: DataFrame (dates x tickers) of close * volume (INR)

        Returns BacktestResult with weights, returns, metrics.
        """
        config = self.config
        dates = signal.index
        tickers = signal.columns

        # Align all inputs
        signal = signal.reindex(index=dates, columns=tickers)
        close = close.reindex(index=dates, columns=tickers)
        returns_cc = returns_cc.reindex(index=dates, columns=tickers)
        traded_value = traded_value.reindex(index=dates, columns=tickers)

        # Initialize output arrays
        weights_list = []
        flat_days_list = []
        n_eligible_list = []
        n_long_list = []
        n_short_list = []

        # Daily loop for cross-sectional operations
        for i, dt in enumerate(dates):
            sig = signal.loc[dt].dropna()
            if len(sig) == 0:
                weights_list.append(pd.Series(0.0, index=tickers))
                flat_days_list.append(True)
                n_eligible_list.append(0)
                n_long_list.append(0)
                n_short_list.append(0)
                continue

            # Tradable universe
            elig = self._compute_tradable_universe(
                signal.loc[[dt]], close.loc[[dt]], traded_value.loc[[dt]]
            ).loc[dt]

            # Combine signal finite with eligibility
            sig = sig[elig.loc[sig.index]]
            if len(sig) < config.min_names:
                weights_list.append(pd.Series(0.0, index=tickers))
                flat_days_list.append(True)
                n_eligible_list.append(len(sig))
                n_long_list.append(0)
                n_short_list.append(0)
                continue

            # Pre-transform
            if config.pre_transform == "rank":
                sig = self._rank_transform(sig)

            # Winsorize
            if config.winsorize_pct is not None:
                sig = self._winsorize(sig, config.winsorize_pct)

            # Demean
            sig = self._demean(sig)

            # Split legs
            long_w, short_w = self._split_legs(sig)

            # Check per-leg minimum names
            min_per_leg = int(np.ceil(0.5 / config.max_weight)) if config.max_weight else 1
            if (long_w != 0).sum() < min_per_leg or (short_w != 0).sum() < min_per_leg:
                weights_list.append(pd.Series(0.0, index=tickers))
                flat_days_list.append(True)
                n_eligible_list.append(len(sig))
                n_long_list.append((long_w != 0).sum())
                n_short_list.append((short_w != 0).sum())
                continue

            # Cap enforcement (water-filling)
            if config.max_weight is not None:
                long_w = self._waterfill_cap(long_w, config.max_weight)
                short_w = self._waterfill_cap(short_w, config.max_weight)

            # Combine
            w = long_w.add(short_w, fill_value=0.0)

            # Align to full ticker list
            w_full = w.reindex(tickers).fillna(0.0)
            weights_list.append(w_full)
            flat_days_list.append(False)
            n_eligible_list.append(len(sig))
            n_long_list.append((long_w != 0).sum())
            n_short_list.append((short_w != 0).sum())

        weights = pd.DataFrame(weights_list, index=dates, columns=tickers)
        flat_days = pd.Series(flat_days_list, index=dates, name="flat")

        # Execution timing
        if config.exec_lag == 1:
            held = weights.shift(1)
        elif config.exec_lag == 2:
            held = weights.shift(2)
        else:
            raise ValueError(f"exec_lag must be 1 or 2, got {config.exec_lag}")

        # First day(s) have no held positions
        held.iloc[:config.exec_lag] = 0.0

        # Strategy returns
        # NaN returns on held names treated as 0
        daily_gross = (held * returns_cc).sum(axis=1)
        daily_gross = daily_gross.fillna(0.0)

        # Turnover: L1 = sum |held[t] - held[t-1]|
        held_prev = held.shift(1).fillna(0.0)
        l1 = (held - held_prev).abs().sum(axis=1)
        one_way_turnover = 0.5 * l1  # one-way turnover as % of gross

        # Costs
        cost_per_day = config.cost_bps / 10000.0 * l1
        if config.short_borrow_bps_annual > 0:
            short_gross = held.clip(upper=0).abs().sum(axis=1)
            borrow_cost = config.short_borrow_bps_annual / 10000.0 / 252 * short_gross
            cost_per_day += borrow_cost

        daily_net = daily_gross - cost_per_day

        # Metrics
        metrics = self._compute_metrics(
            daily_gross, daily_net, one_way_turnover, l1, flat_days, held
        )

        return BacktestResult(
            weights=weights,
            held=held,
            gross_returns=daily_gross,
            net_returns=daily_net,
            turnover_series=one_way_turnover,
            cost_series=cost_per_day,
            flat_days=flat_days,
            metrics=metrics,
        )

    def _compute_metrics(
        self,
        gross: pd.Series,
        net: pd.Series,
        turnover: pd.Series,
        l1: pd.Series,
        flat_days: pd.Series,
        held: pd.DataFrame,
    ) -> Dict:
        """Compute performance metrics for a return series."""
        # Active days only
        active = ~flat_days
        gross_active = gross[active]
        net_active = net[active]

        if len(net_active) == 0:
            return {
                "ann_return_gross": 0.0,
                "ann_vol_gross": 0.0,
                "gross_sharpe": 0.0,
                "ann_return_net": 0.0,
                "ann_vol_net": 0.0,
                "net_sharpe": 0.0,
                "max_drawdown": 0.0,
                "cagr": 0.0,
                "calmar_ratio": 0.0,
                "avg_daily_turnover_pct": 0.0,
                "breakeven_cost_bps": 0.0,
                "n_active_days": 0,
                "n_flat_days": int(flat_days.sum()),
                "flat_dates": flat_days[flat_days].index.tolist(),
            }

        from src.config import TRADING_DAYS_PER_YEAR, SQRT_252

        # Annualized metrics
        ann_ret_gross = gross_active.mean() * TRADING_DAYS_PER_YEAR
        ann_vol_gross = gross_active.std(ddof=1) * SQRT_252
        gross_sharpe = ann_ret_gross / ann_vol_gross if ann_vol_gross > 0 else 0.0

        ann_ret_net = net_active.mean() * TRADING_DAYS_PER_YEAR
        ann_vol_net = net_active.std(ddof=1) * SQRT_252
        net_sharpe = ann_ret_net / ann_vol_net if ann_vol_net > 0 else 0.0

        # Equity curve and drawdown
        equity = (1 + net_active).cumprod()
        running_max = equity.cummax()
        drawdown = (equity - running_max) / running_max
        max_dd = drawdown.min()

        # CAGR from equity curve
        n_years = len(net_active) / TRADING_DAYS_PER_YEAR
        cagr = equity.iat[-1] ** (1 / n_years) - 1 if n_years > 0 else 0.0
        calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

        # Breakeven cost
        mean_gross = gross_active.mean()
        mean_l1 = l1[active].mean()
        breakeven = mean_gross / mean_l1 * 10000 if mean_l1 > 0 else 0.0

        return {
            "ann_return_gross": float(ann_ret_gross),
            "ann_vol_gross": float(ann_vol_gross),
            "gross_sharpe": float(gross_sharpe),
            "ann_return_net": float(ann_ret_net),
            "ann_vol_net": float(ann_vol_net),
            "net_sharpe": float(net_sharpe),
            "max_drawdown": float(max_dd),
            "cagr": float(cagr),
            "calmar_ratio": float(calmar),
            "avg_daily_turnover_pct": float(turnover[active].mean() * 100),
            "breakeven_cost_bps": float(breakeven),
            "n_active_days": int(active.sum()),
            "n_flat_days": int(flat_days.sum()),
            "flat_dates": flat_days[flat_days].index.strftime("%Y-%m-%d").tolist(),
        }

    def run_cost_sweep(
        self,
        signal: pd.DataFrame,
        close: pd.DataFrame,
        returns_cc: pd.DataFrame,
        traded_value: pd.DataFrame,
        cost_bps_list: List[float],
    ) -> pd.DataFrame:
        """Run backtest at multiple cost levels."""
        results = []
        for c in cost_bps_list:
            config = BacktestConfig(
                cost_bps=c,
                max_weight=self.config.max_weight,
                winsorize_pct=self.config.winsorize_pct,
                min_names=self.config.min_names,
                min_liquidity_inr=self.config.min_liquidity_inr,
                pre_transform=self.config.pre_transform,
                exec_lag=self.config.exec_lag,
                short_borrow_bps_annual=self.config.short_borrow_bps_annual,
            )
            bt = CrossSectionalBacktester(config)
            res = bt.run(signal, close, returns_cc, traded_value)
            m = res.metrics
            m["cost_bps"] = c
            results.append(m)
        return pd.DataFrame(results)

    def run_exec_lag_comparison(
        self,
        signal: pd.DataFrame,
        close: pd.DataFrame,
        returns_cc: pd.DataFrame,
        traded_value: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compare exec_lag=1 vs exec_lag=2."""
        results = []
        for lag in [1, 2]:
            config = BacktestConfig(
                cost_bps=self.config.cost_bps,
                max_weight=self.config.max_weight,
                winsorize_pct=self.config.winsorize_pct,
                min_names=self.config.min_names,
                min_liquidity_inr=self.config.min_liquidity_inr,
                pre_transform=self.config.pre_transform,
                exec_lag=lag,
                short_borrow_bps_annual=self.config.short_borrow_bps_annual,
            )
            bt = CrossSectionalBacktester(config)
            res = bt.run(signal, close, returns_cc, traded_value)
            m = res.metrics
            m["exec_lag"] = lag
            results.append(m)
        return pd.DataFrame(results)


def compute_metrics_window(
    gross: pd.Series,
    net: pd.Series,
    turnover: pd.Series,
    l1: pd.Series,
    flat_days: pd.Series,
    start: str,
    end: str,
) -> Dict:
    """Compute metrics for a specific date window."""
    mask = (gross.index >= start) & (gross.index <= end)
    gross_w = gross[mask]
    net_w = net[mask]
    turnover_w = turnover[mask]
    l1_w = l1[mask]
    flat_w = flat_days[mask]

    # Reuse the logic from _compute_metrics but on windowed data
    active = ~flat_w
    gross_a = gross_w[active]
    net_a = net_w[active]

    if len(net_a) == 0:
        return {
            "ann_return_gross": 0.0,
            "ann_vol_gross": 0.0,
            "gross_sharpe": 0.0,
            "ann_return_net": 0.0,
            "ann_vol_net": 0.0,
            "net_sharpe": 0.0,
            "max_drawdown": 0.0,
            "cagr": 0.0,
            "calmar_ratio": 0.0,
            "avg_daily_turnover_pct": 0.0,
            "breakeven_cost_bps": 0.0,
            "n_active_days": 0,
            "n_flat_days": int(flat_w.sum()),
        }

    from src.config import TRADING_DAYS_PER_YEAR, SQRT_252

    ann_ret_gross = gross_a.mean() * TRADING_DAYS_PER_YEAR
    ann_vol_gross = gross_a.std(ddof=1) * SQRT_252
    gross_sharpe = ann_ret_gross / ann_vol_gross if ann_vol_gross > 0 else 0.0

    ann_ret_net = net_a.mean() * TRADING_DAYS_PER_YEAR
    ann_vol_net = net_a.std(ddof=1) * SQRT_252
    net_sharpe = ann_ret_net / ann_vol_net if ann_vol_net > 0 else 0.0

    equity = (1 + net_a).cumprod()
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    max_dd = drawdown.min()

    n_years = len(net_a) / TRADING_DAYS_PER_YEAR
    cagr = equity.iat[-1] ** (1 / n_years) - 1 if n_years > 0 else 0.0
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    mean_gross = gross_a.mean()
    mean_l1 = l1_w[active].mean()
    breakeven = mean_gross / mean_l1 * 10000 if mean_l1 > 0 else 0.0

    return {
        "ann_return_gross": float(ann_ret_gross),
        "ann_vol_gross": float(ann_vol_gross),
        "gross_sharpe": float(gross_sharpe),
        "ann_return_net": float(ann_ret_net),
        "ann_vol_net": float(ann_vol_net),
        "net_sharpe": float(net_sharpe),
        "max_drawdown": float(max_dd),
        "cagr": float(cagr),
        "calmar_ratio": float(calmar),
        "avg_daily_turnover_pct": float(turnover_a.mean() * 100) if len(turnover_a := turnover_w[active]) > 0 else 0.0,
        "breakeven_cost_bps": float(breakeven),
        "n_active_days": int(active.sum()),
        "n_flat_days": int(flat_w.sum()),
    }
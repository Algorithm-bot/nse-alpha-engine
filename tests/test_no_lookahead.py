"""
Zero-lookahead tests for backtester, alphas, validation, and blending.

Core principle: Mutate data at/after split point T_split.
Weights/signals for t < T_split must be BIT-FOR-BIT IDENTICAL.
"""
import numpy as np
import pandas as pd
import pytest
from tests.synthetic import generate_synthetic_ohlcv, mutate_data_at_split


def make_ohlcv_dict(data):
    """Convert synthetic data to ohlcv_dict format."""
    return {
        "open": data["open"],
        "high": data["high"],
        "low": data["low"],
        "close": data["close"],
        "volume": data["volume"],
    }


class TestBacktesterNoLookahead:
    """Test backtester for lookahead bias."""

    def test_weights_lookahead(self):
        """Mutate OHLCV at T_split; weights before T_split unchanged."""
        from src.backtester import CrossSectionalBacktester, BacktestConfig

        # Generate base data
        data = generate_synthetic_ohlcv(30, 300, seed=42)
        ohlcv = make_ohlcv_dict(data)

        # Create signal from close
        signal = ohlcv["close"].pct_change(5)

        T_split = 150

        # Original run
        config = BacktestConfig(cost_bps=0.0, max_weight=None, winsorize_pct=None,
                                 min_names=10, min_liquidity_inr=0)
        bt = CrossSectionalBacktester(config)
        res_orig = bt.run(signal, ohlcv["close"], ohlcv["close"].pct_change(), ohlcv["close"] * ohlcv["volume"])

        # Mutate data at T_split
        mutated_data = mutate_data_at_split(data, T_split, factor=1.5, noise_std=0.01)
        mutated_ohlcv = make_ohlcv_dict(mutated_data)
        mutated_signal = mutated_ohlcv["close"].pct_change(5)

        # Mutated run
        bt2 = CrossSectionalBacktester(config)
        res_mut = bt2.run(mutated_signal, mutated_ohlcv["close"],
                          mutated_ohlcv["close"].pct_change(), mutated_ohlcv["close"] * mutated_ohlcv["volume"])

        # Weights before T_split must be identical
        before_split = res_orig.weights.index < res_orig.weights.index[T_split]
        pd.testing.assert_frame_equal(
            res_orig.weights[before_split],
            res_mut.weights[before_split],
            check_exact=True,
            rtol=0,
            atol=0,
        )

    def test_returns_lookahead(self):
        """Mutate returns after T_split; strategy returns at and before T_split unchanged."""
        from src.backtester import CrossSectionalBacktester, BacktestConfig

        data = generate_synthetic_ohlcv(30, 300, seed=42)
        ohlcv = make_ohlcv_dict(data)

        signal = ohlcv["close"].pct_change(5)
        returns_cc = ohlcv["close"].pct_change()
        traded_value = ohlcv["close"] * ohlcv["volume"]

        T_split = 150

        config = BacktestConfig(cost_bps=0.0, max_weight=None, winsorize_pct=None,
                                 min_names=10, min_liquidity_inr=0)
        bt = CrossSectionalBacktester(config)
        res_orig = bt.run(signal, ohlcv["close"], returns_cc, traded_value)

        # Mutate ONLY returns_cc AFTER T_split (T_split+1 onwards)
        # Returns on day T_split depend on weights[T_split-1] and returns[T_split],
        # so mutating returns[T_split] would change the return on day T_split.
        # But mutating returns[T_split+1:] should not affect returns up to T_split.
        mutated_returns = returns_cc.copy()
        mutated_returns.iloc[T_split+1:] *= 1.5
        mutated_returns.iloc[T_split+1:] += np.random.normal(0, 0.001, mutated_returns.iloc[T_split+1:].shape)

        bt2 = CrossSectionalBacktester(config)
        res_mut = bt2.run(signal, ohlcv["close"], mutated_returns, traded_value)

        # Strategy returns up to and including T_split must be unchanged
        up_to_split = res_orig.gross_returns.index <= res_orig.gross_returns.index[T_split]
        pd.testing.assert_series_equal(
            res_orig.gross_returns[up_to_split],
            res_mut.gross_returns[up_to_split],
            check_exact=True,
            rtol=0,
            atol=0,
        )


class TestAlphasNoLookahead:
    """Test every alpha for lookahead bias."""

    @pytest.mark.parametrize("alpha_name", [
        "alpha_01_vol_conditioned_reversal",
        "alpha_02_overnight_vs_intraday",
        "alpha_03_sharpe_momentum",
        "alpha_04_amihud_illiquidity_reversion",
        "alpha_05_clv_accumulation",
        "alpha_06_idiosyncratic_vol_anomaly",
        "alpha_07_quiet_volume_accumulation",
        "alpha_08_parkinson_vol_breakout",
    ])
    def test_alpha_signal_lookahead(self, alpha_name):
        """Raw alpha signals before T_split unchanged by future mutations."""
        from src.alphas import ALPHA_REGISTRY

        data = generate_synthetic_ohlcv(30, 300, seed=42)
        ohlcv = make_ohlcv_dict(data)

        alpha_func = ALPHA_REGISTRY[alpha_name]

        T_split = 150

        # Original signal
        sig_orig = alpha_func(ohlcv)

        # Mutate OHLCV at T_split
        mutated_data = mutate_data_at_split(data, T_split, factor=1.5, noise_std=0.01)
        mutated_ohlcv = make_ohlcv_dict(mutated_data)

        # Mutated signal
        sig_mut = alpha_func(mutated_ohlcv)

        # Signals before T_split must be identical
        before_split = sig_orig.index < sig_orig.index[T_split]
        pd.testing.assert_frame_equal(
            sig_orig[before_split],
            sig_mut[before_split],
            check_exact=True,
            rtol=0,
            atol=0,
        )

    @pytest.mark.parametrize("alpha_name", [
        "alpha_01_vol_conditioned_reversal",
        "alpha_02_overnight_vs_intraday",
        "alpha_03_sharpe_momentum",
        "alpha_04_amihud_illiquidity_reversion",
        "alpha_05_clv_accumulation",
        "alpha_06_idiosyncratic_vol_anomaly",
        "alpha_07_quiet_volume_accumulation",
        "alpha_08_parkinson_vol_breakout",
    ])
    def test_alpha_backtest_lookahead(self, alpha_name):
        """Backtest weights before T_split unchanged by future mutations."""
        from src.alphas import ALPHA_REGISTRY
        from src.backtester import CrossSectionalBacktester, BacktestConfig

        data = generate_synthetic_ohlcv(30, 300, seed=42)
        ohlcv = make_ohlcv_dict(data)

        alpha_func = ALPHA_REGISTRY[alpha_name]
        signal = alpha_func(ohlcv)

        T_split = 150

        pre_transform = "rank" if alpha_name == "alpha_04_amihud_illiquidity_reversion" else "none"
        config = BacktestConfig(cost_bps=0.0, max_weight=None, winsorize_pct=None,
                                 min_names=10, min_liquidity_inr=0,
                                 pre_transform=pre_transform)
        bt = CrossSectionalBacktester(config)
        res_orig = bt.run(signal, ohlcv["close"], ohlcv["close"].pct_change(), ohlcv["close"] * ohlcv["volume"])

        # Mutate
        mutated_data = mutate_data_at_split(data, T_split, factor=1.5, noise_std=0.01)
        mutated_ohlcv = make_ohlcv_dict(mutated_data)
        mutated_signal = alpha_func(mutated_ohlcv)

        bt2 = CrossSectionalBacktester(config)
        res_mut = bt2.run(mutated_signal, mutated_ohlcv["close"],
                          mutated_ohlcv["close"].pct_change(), mutated_ohlcv["close"] * mutated_ohlcv["volume"])

        # Weights before T_split must be identical
        before_split = res_orig.weights.index < res_orig.weights.index[T_split]
        pd.testing.assert_frame_equal(
            res_orig.weights[before_split],
            res_mut.weights[before_split],
            check_exact=True,
            rtol=0,
            atol=0,
        )


class TestPositiveControl:
    """Positive control: leaky signal MUST be detected."""

    def test_leaky_signal_detected(self):
        """Signal using shift(-1) must fail lookahead test."""
        from src.backtester import CrossSectionalBacktester, BacktestConfig

        data = generate_synthetic_ohlcv(30, 300, seed=42)
        ohlcv = make_ohlcv_dict(data)

        # Leaky signal: next day's return (has future info)
        # But we need to handle the NaN at the end - fill with 0 for the test
        leaky_signal = ohlcv["close"].pct_change().shift(-1).fillna(0)

        T_split = 150

        config = BacktestConfig(cost_bps=0.0, max_weight=None, winsorize_pct=None,
                                 min_names=10, min_liquidity_inr=0)
        bt = CrossSectionalBacktester(config)
        res_orig = bt.run(leaky_signal, ohlcv["close"], ohlcv["close"].pct_change(), ohlcv["close"] * ohlcv["volume"])

        # Mutate
        mutated_data = mutate_data_at_split(data, T_split, factor=1.5, noise_std=0.01)
        mutated_ohlcv = make_ohlcv_dict(mutated_data)
        mutated_leaky = mutated_ohlcv["close"].pct_change().shift(-1).fillna(0)

        bt2 = CrossSectionalBacktester(config)
        res_mut = bt2.run(mutated_leaky, mutated_ohlcv["close"],
                          mutated_ohlcv["close"].pct_change(), mutated_ohlcv["close"] * mutated_ohlcv["volume"])

        # Weights before T_split SHOULD DIFFER (lookahead detected)
        before_split = res_orig.weights.index < res_orig.weights.index[T_split]
        weights_diff = (res_orig.weights[before_split] != res_mut.weights[before_split]).any().any()
        assert weights_diff, "Leaky signal was NOT detected - lookahead test failed!"

    def test_leaky_signal_high_sharpe(self):
        """Leaky signal should produce absurdly high Sharpe."""
        from src.backtester import CrossSectionalBacktester, BacktestConfig

        data = generate_synthetic_ohlcv(30, 300, seed=42)
        ohlcv = make_ohlcv_dict(data)

        leaky_signal = ohlcv["close"].pct_change().shift(-1).fillna(0)

        config = BacktestConfig(cost_bps=0.0, max_weight=None, winsorize_pct=None,
                                 min_names=10, min_liquidity_inr=0)
        bt = CrossSectionalBacktester(config)
        res = bt.run(leaky_signal, ohlcv["close"], ohlcv["close"].pct_change(), ohlcv["close"] * ohlcv["volume"])

        # Leaky signal should have very high Sharpe (using future returns)
        # Note: The signal is next-day return, but we trade at next-day close
        # So it's actually using t+1 return to predict t+1 return - perfect foresight
        assert res.metrics["gross_sharpe"] > 5.0, f"Leaky signal Sharpe only {res.metrics['gross_sharpe']}"


class TestStaticScan:
    """Static code scan for forbidden patterns."""

    def test_no_shift_minus(self):
        """Scan source files for shift(- pattern (excluding docstrings/comments)."""
        from pathlib import Path

        src_dir = Path(__file__).parent.parent / "src"
        forbidden_files = []

        for py_file in src_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            in_docstring = False
            docstring_delim = None
            lines = content.split("\n")
            for i, line in enumerate(lines):
                stripped = line.strip()
                # Track docstrings
                if '"""' in stripped or "'''" in stripped:
                    if not in_docstring:
                        in_docstring = True
                        docstring_delim = '"""' if '"""' in stripped else "'''"
                    elif docstring_delim in stripped:
                        in_docstring = False
                        docstring_delim = None
                # Skip comments and docstrings
                if stripped.startswith("#") or in_docstring:
                    continue
                if "shift(-" in line:
                    forbidden_files.append(f"{py_file.name}:{i+1}: {line.strip()}")

        assert not forbidden_files, f"Found shift(- in: {forbidden_files}"

    def test_no_iloc_minus(self):
        """Scan source files for .iloc[- pattern (excluding docstrings/comments)."""
        from pathlib import Path

        src_dir = Path(__file__).parent.parent / "src"
        forbidden_files = []

        for py_file in src_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            in_docstring = False
            docstring_delim = None
            lines = content.split("\n")
            for i, line in enumerate(lines):
                stripped = line.strip()
                if '"""' in stripped or "'''" in stripped:
                    if not in_docstring:
                        in_docstring = True
                        docstring_delim = '"""' if '"""' in stripped else "'''"
                    elif docstring_delim in stripped:
                        in_docstring = False
                        docstring_delim = None
                if stripped.startswith("#") or in_docstring:
                    continue
                if ".iloc[-" in line:
                    forbidden_files.append(f"{py_file.name}:{i+1}: {line.strip()}")

        assert not forbidden_files, f"Found .iloc[- in: {forbidden_files}"


class TestAlphaShape:
    """Test alpha output shapes and NaN ratios."""

    @pytest.mark.parametrize("alpha_name", [
        "alpha_01_vol_conditioned_reversal",
        "alpha_02_overnight_vs_intraday",
        "alpha_03_sharpe_momentum",
        "alpha_04_amihud_illiquidity_reversion",
        "alpha_05_clv_accumulation",
        "alpha_06_idiosyncratic_vol_anomaly",
        "alpha_07_quiet_volume_accumulation",
        "alpha_08_parkinson_vol_breakout",
    ])
    def test_alpha_shape_and_nans(self, alpha_name):
        """Alpha returns same index/columns as close, >=60% non-NaN after warmup."""
        from src.alphas import ALPHA_REGISTRY

        data = generate_synthetic_ohlcv(30, 400, seed=42)
        ohlcv = make_ohlcv_dict(data)

        alpha_func = ALPHA_REGISTRY[alpha_name]
        signal = alpha_func(ohlcv)

        # Same index and columns as close
        assert signal.index.equals(ohlcv["close"].index), f"{alpha_name}: index mismatch"
        assert list(signal.columns) == list(ohlcv["close"].columns), f"{alpha_name}: columns mismatch"

        # At least 60% non-NaN after warmup (longest window = 60)
        warmup = 60
        post_warmup = signal.iloc[warmup:]
        non_nan_pct = post_warmup.notna().mean().mean()
        assert non_nan_pct >= 0.6, f"{alpha_name}: only {non_nan_pct:.1%} non-NaN after warmup"


class TestBlendsNoLookahead:
    """Test blend weights for lookahead bias."""

    def test_equal_weight_blend_lookahead(self):
        """Equal weight blend weights before T_split unchanged."""
        from src.blending import EqualWeightBlend
        from src.alphas import ALPHA_REGISTRY

        data = generate_synthetic_ohlcv(30, 300, seed=42)
        ohlcv = make_ohlcv_dict(data)

        alpha_names = ["alpha_01_vol_conditioned_reversal", "alpha_02_overnight_vs_intraday"]
        signals = {name: ALPHA_REGISTRY[name](ohlcv) for name in alpha_names}

        T_split = 150

        # Prepare signals (z-score winsorize)
        from src.blending import _prepare_alpha_signals
        from src.alphas import ALPHA_CONFIGS
        prepared = _prepare_alpha_signals(signals, ALPHA_CONFIGS, signals[alpha_names[0]].index, signals[alpha_names[0]].columns)

        # Original blend
        ew = EqualWeightBlend(alpha_names)
        ew.fit(prepared)
        combined_orig = ew.combine(prepared)

        # Mutate
        mutated_data = mutate_data_at_split(data, T_split, factor=1.5, noise_std=0.01)
        mutated_ohlcv = make_ohlcv_dict(mutated_data)
        mutated_signals = {name: ALPHA_REGISTRY[name](mutated_ohlcv) for name in alpha_names}
        mutated_prepared = _prepare_alpha_signals(mutated_signals, ALPHA_CONFIGS, mutated_signals[alpha_names[0]].index, mutated_signals[alpha_names[0]].columns)

        ew2 = EqualWeightBlend(alpha_names)
        ew2.fit(mutated_prepared)
        combined_mut = ew2.combine(mutated_prepared)

        # Combined signals before T_split identical
        before_split = combined_orig.index < combined_orig.index[T_split]
        pd.testing.assert_frame_equal(
            combined_orig[before_split],
            combined_mut[before_split],
            check_exact=True,
            rtol=0,
            atol=0,
        )

    def test_inverse_vol_blend_lookahead(self):
        """Inverse vol blend weights before T_split unchanged."""
        from src.blending import InverseVolBlend
        from src.alphas import ALPHA_REGISTRY

        data = generate_synthetic_ohlcv(30, 300, seed=42)
        ohlcv = make_ohlcv_dict(data)

        alpha_names = ["alpha_01_vol_conditioned_reversal", "alpha_02_overnight_vs_intraday"]
        signals = {name: ALPHA_REGISTRY[name](ohlcv) for name in alpha_names}

        # Mock standalone net returns
        standalone_returns = {
            name: pd.Series(np.random.randn(300) * 0.001, index=signals[name].index)
            for name in alpha_names
        }

        T_split = 150

        from src.blending import _prepare_alpha_signals
        from src.alphas import ALPHA_CONFIGS
        prepared = _prepare_alpha_signals(signals, ALPHA_CONFIGS, signals[alpha_names[0]].index, signals[alpha_names[0]].columns)

        iv = InverseVolBlend(alpha_names)
        iv.fit(prepared, standalone_returns)
        combined_orig = iv.combine(prepared)

        # Mutate
        mutated_data = mutate_data_at_split(data, T_split, factor=1.5, noise_std=0.01)
        mutated_ohlcv = make_ohlcv_dict(mutated_data)
        mutated_signals = {name: ALPHA_REGISTRY[name](mutated_ohlcv) for name in alpha_names}
        mutated_prepared = _prepare_alpha_signals(mutated_signals, ALPHA_CONFIGS, mutated_signals[alpha_names[0]].index, mutated_signals[alpha_names[0]].columns)

        iv2 = InverseVolBlend(alpha_names)
        iv2.fit(mutated_prepared, standalone_returns)  # same returns
        combined_mut = iv2.combine(mutated_prepared)

        before_split = combined_orig.index < combined_orig.index[T_split]
        pd.testing.assert_frame_equal(
            combined_orig[before_split],
            combined_mut[before_split],
            check_exact=True,
            rtol=0,
            atol=0,
        )

    def test_rolling_ridge_blend_lookahead(self):
        """Rolling ridge blend weights before T_split unchanged."""
        from src.blending import RollingRidgeBlend
        from src.alphas import ALPHA_REGISTRY

        data = generate_synthetic_ohlcv(30, 400, seed=42)  # Need more for ridge lookback
        ohlcv = make_ohlcv_dict(data)

        alpha_names = ["alpha_01_vol_conditioned_reversal", "alpha_02_overnight_vs_intraday"]
        signals = {name: ALPHA_REGISTRY[name](ohlcv) for name in alpha_names}

        # Mock standalone net returns
        standalone_returns = {
            name: pd.Series(np.random.randn(400) * 0.001, index=signals[name].index)
            for name in alpha_names
        }

        T_split = 200

        from src.blending import _prepare_alpha_signals
        from src.alphas import ALPHA_CONFIGS
        prepared = _prepare_alpha_signals(signals, ALPHA_CONFIGS, signals[alpha_names[0]].index, signals[alpha_names[0]].columns)

        rr = RollingRidgeBlend(alpha_names, lookback=100)  # Smaller lookback for test
        rr.fit(prepared, standalone_returns, is_end_date="2019-06-01", lambda_override=1.0)
        combined_orig = rr.combine(prepared)

        # Mutate
        mutated_data = mutate_data_at_split(data, T_split, factor=1.5, noise_std=0.01)
        mutated_ohlcv = make_ohlcv_dict(mutated_data)
        mutated_signals = {name: ALPHA_REGISTRY[name](mutated_ohlcv) for name in alpha_names}
        mutated_prepared = _prepare_alpha_signals(mutated_signals, ALPHA_CONFIGS, mutated_signals[alpha_names[0]].index, mutated_signals[alpha_names[0]].columns)

        rr2 = RollingRidgeBlend(alpha_names, lookback=100)
        rr2.fit(mutated_prepared, standalone_returns, is_end_date="2019-06-01", lambda_override=1.0)
        combined_mut = rr2.combine(mutated_prepared)

        before_split = combined_orig.index < combined_orig.index[T_split]
        pd.testing.assert_frame_equal(
            combined_orig[before_split],
            combined_mut[before_split],
            check_exact=True,
            rtol=0,
            atol=0,
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
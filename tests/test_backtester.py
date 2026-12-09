"""
Tests for CrossSectionalBacktester.
All tests use synthetic data (no network).
"""
import numpy as np
import pandas as pd
import pytest
from tests.synthetic import generate_synthetic_ohlcv, mutate_data_at_split


def make_test_data(n_tickers=10, n_days=200, seed=42):
    """Generate synthetic data for backtester tests."""
    data = generate_synthetic_ohlcv(n_tickers, n_days, seed)
    close = data["close"]
    returns_cc = close.pct_change(fill_method=None)
    traded_value = close * data["volume"]
    return {
        "close": close,
        "returns_cc": returns_cc,
        "traded_value": traded_value,
        "volume": data["volume"],
    }


class TestBacktesterConstraints:
    """Test portfolio constraints: neutrality, gross=1, max weight."""

    def test_neutrality_and_gross(self):
        """Sum of weights = 0, sum of abs(weights) = 1 on active days."""
        from src.backtester import CrossSectionalBacktester, BacktestConfig

        data = make_test_data(20, 200)
        # Create a signal with both positive and negative values - 10 pos, 10 neg
        # Use varying values so demeaning doesn't make everything zero
        signal_vals = np.tile(np.arange(-10, 10), (200, 1)).astype(float)
        signal = pd.DataFrame(
            signal_vals,
            index=data["close"].index,
            columns=data["close"].columns,
        )

        config = BacktestConfig(
            cost_bps=0.0,
            max_weight=0.05,
            winsorize_pct=None,
            min_names=10,
            min_liquidity_inr=0,
        )
        bt = CrossSectionalBacktester(config)
        res = bt.run(signal, data["close"], data["returns_cc"], data["traded_value"])

        # Check active days
        active = ~res.flat_days
        weights_active = res.weights[active]

        # Neutrality
        net = weights_active.sum(axis=1)
        assert np.allclose(net, 0, atol=1e-10), f"Net weights not zero: {net[net != 0]}"

        # Gross = 1
        gross = weights_active.abs().sum(axis=1)
        assert np.allclose(gross, 1, atol=1e-10), f"Gross not 1: {gross[~np.isclose(gross, 1)]}"

    def test_max_weight_cap(self):
        """No weight exceeds max_weight."""
        from src.backtester import CrossSectionalBacktester, BacktestConfig

        data = make_test_data(20, 200)
        # Signal where many names would exceed cap - use varying values
        signal_vals = np.tile(np.arange(1, 21), (200, 1)).astype(float)
        signal_vals[:, 10:] *= -1
        signal = pd.DataFrame(
            signal_vals,
            index=data["close"].index,
            columns=data["close"].columns,
        )

        config = BacktestConfig(
            cost_bps=0.0,
            max_weight=0.05,
            winsorize_pct=None,
            min_names=10,
            min_liquidity_inr=0,
        )
        bt = CrossSectionalBacktester(config)
        res = bt.run(signal, data["close"], data["returns_cc"], data["traded_value"])

        active = ~res.flat_days
        weights_active = res.weights[active]
        max_w = weights_active.abs().max().max()
        assert max_w <= 0.05 + 1e-10, f"Max weight exceeded: {max_w}"

    def test_flat_day_when_few_names(self):
        """Portfolio is flat when fewer than min_names eligible."""
        from src.backtester import CrossSectionalBacktester, BacktestConfig

        data = make_test_data(10, 100)
        signal_vals = np.ones((100, 10))
        signal_vals[:, 5:] *= -1
        signal = pd.DataFrame(
            signal_vals,
            index=data["close"].index,
            columns=data["close"].columns,
        ).astype(float)

        config = BacktestConfig(
            cost_bps=0.0,
            max_weight=0.05,
            min_names=30,  # More than available
            min_liquidity_inr=0,
        )
        bt = CrossSectionalBacktester(config)
        res = bt.run(signal, data["close"], data["returns_cc"], data["traded_value"])

        # All days should be flat
        assert res.flat_days.all(), "Should be flat when min_names not met"

    def test_flat_day_when_few_per_leg(self):
        """Portfolio is flat when fewer than ceil(0.5/max_weight) per leg."""
        from src.backtester import CrossSectionalBacktester, BacktestConfig

        data = make_test_data(20, 100)
        signal_vals = np.zeros((100, 20))
        signal_vals[:, 0] = 1.0
        signal_vals[:, 1] = 1.0
        signal_vals[:, 2] = -1.0
        signal_vals[:, 3] = -1.0
        signal = pd.DataFrame(
            signal_vals,
            index=data["close"].index,
            columns=data["close"].columns,
        ).astype(float)

        config = BacktestConfig(
            cost_bps=0.0,
            max_weight=0.05,
            min_names=2,
            min_liquidity_inr=0,
        )
        bt = CrossSectionalBacktester(config)
        res = bt.run(signal, data["close"], data["returns_cc"], data["traded_value"])

        # Should be flat
        assert res.flat_days.all(), "Should be flat when per-leg minimum not met"


class TestDeterministicToy:
    """Deterministic 3-asset toy test with exact expected values."""

    def test_toy_example(self):
        """Test exact weights, turnover, returns against specification."""
        from src.backtester import CrossSectionalBacktester, BacktestConfig

        # 3 assets, 4 days
        tickers = ["A", "B", "C"]
        dates = pd.date_range("2018-01-01", periods=4, freq="B")

        # Signals: [1,0,-1], [1,0,-1], [-1,0,1], [-1,0,1]
        signal_data = np.array([
            [1, 0, -1],
            [1, 0, -1],
            [-1, 0, 1],
            [-1, 0, 1],
        ])
        signal = pd.DataFrame(signal_data, index=dates, columns=tickers)

        # Close prices (arbitrary, just need returns)
        close = pd.DataFrame(100.0, index=dates, columns=tickers)

        # Returns: day 0: [0,0,0], day 1: [.02,0,-.01], day 2: [-.01,0,.01], day 3: [.01,0,.03]
        ret_data = np.array([
            [0.0, 0.0, 0.0],
            [0.02, 0.0, -0.01],
            [-0.01, 0.0, 0.01],
            [0.01, 0.0, 0.03],
        ])
        returns_cc = pd.DataFrame(ret_data, index=dates, columns=tickers)

        traded_value = pd.DataFrame(1e9, index=dates, columns=tickers)  # Very liquid

        config = BacktestConfig(
            cost_bps=0.0,
            max_weight=None,
            winsorize_pct=None,
            min_names=2,
            min_liquidity_inr=0,
            pre_transform="none",
            exec_lag=1,
        )
        bt = CrossSectionalBacktester(config)
        res = bt.run(signal, close, returns_cc, traded_value)

        # Expected weights: [.5,0,-.5], [.5,0,-.5], [-.5,0,.5], [-.5,0,.5]
        expected_weights = np.array([
            [0.5, 0, -0.5],
            [0.5, 0, -0.5],
            [-0.5, 0, 0.5],
            [-0.5, 0, 0.5],
        ])
        np.testing.assert_allclose(res.weights.values, expected_weights, atol=1e-12)

        # L1 = [0, 1.0, 0, 2.0] (initial build on day 1)
        expected_l1 = np.array([0.0, 1.0, 0.0, 2.0])
        actual_l1 = (res.held.diff().abs().sum(axis=1)).fillna(0).values
        np.testing.assert_allclose(actual_l1, expected_l1, atol=1e-12)

        # One-way turnover = [0, .5, 0, 1.0]
        expected_turnover = np.array([0.0, 0.5, 0.0, 1.0])
        np.testing.assert_allclose(res.turnover_series.values, expected_turnover, atol=1e-12)

        # Gross returns = [0, .015, -.010, .010]
        # Day 1: held[1] = weights[0] = [.5,0,-.5], returns[1] = [.02,0,-.01] -> .5*.02 + -.5*-.01 = .01 + .005 = .015
        # Day 2: held[2] = weights[1] = [.5,0,-.5], returns[2] = [-.01,0,.01] -> .5*-.01 + -.5*.01 = -.005 - .005 = -.01
        # Day 3: held[3] = weights[2] = [-.5,0,.5], returns[3] = [.01,0,.03] -> -.5*.01 + .5*.03 = -.005 + .015 = .01
        expected_gross = np.array([0.0, 0.015, -0.01, 0.01])
        np.testing.assert_allclose(res.gross_returns.values, expected_gross, atol=1e-12)

        # Net at 10 bps = [0, .014, -.010, .008]
        config10 = BacktestConfig(cost_bps=10.0, max_weight=None, winsorize_pct=None,
                                   min_names=2, min_liquidity_inr=0, exec_lag=1)
        bt10 = CrossSectionalBacktester(config10)
        res10 = bt10.run(signal, close, returns_cc, traded_value)
        expected_net10 = np.array([0.0, 0.014, -0.010, 0.008])
        np.testing.assert_allclose(res10.net_returns.values, expected_net10, atol=1e-12)

        # Net at 20 bps = [0, .013, -.010, .006]
        config20 = BacktestConfig(cost_bps=20.0, max_weight=None, winsorize_pct=None,
                                   min_names=2, min_liquidity_inr=0, exec_lag=1)
        bt20 = CrossSectionalBacktester(config20)
        res20 = bt20.run(signal, close, returns_cc, traded_value)
        expected_net20 = np.array([0.0, 0.013, -0.010, 0.006])
        np.testing.assert_allclose(res20.net_returns.values, expected_net20, atol=1e-12)


class TestMetrics:
    """Test metrics calculations."""

    def test_constant_returns(self):
        """Constant daily return stream gives closed-form Sharpe, Calmar."""
        from src.backtester import compute_metrics_window

        # 252 days of 0.01% daily return
        n_days = 252
        dates = pd.bdate_range("2018-01-01", periods=n_days)
        gross = pd.Series(0.0001, index=dates)
        net = pd.Series(0.0001, index=dates)
        turnover = pd.Series(0.0, index=dates)
        l1 = pd.Series(0.0, index=dates)
        flat = pd.Series(False, index=dates)

        metrics = compute_metrics_window(gross, net, turnover, l1, flat, "2018-01-01", "2018-12-31")

        # Ann return = 0.0001 * 252 = 0.0252
        # Ann vol = 0 * sqrt(252) = 0 -> Sharpe = inf, but we get 0 std
        # With zero std, our code returns 0 for Sharpe
        assert metrics["ann_return_net"] == pytest.approx(0.0252, rel=1e-3)
        # Max drawdown = 0 (always rising)
        assert metrics["max_drawdown"] == 0.0
        # CAGR = (1.0001)^252 - 1 ≈ 0.0255
        assert metrics["cagr"] == pytest.approx(0.0255, rel=1e-2)


class TestCostSweep:
    """Test cost sweep functionality."""

    def test_cost_sweep_runs(self):
        """Cost sweep produces expected columns."""
        from src.backtester import CrossSectionalBacktester, BacktestConfig

        data = make_test_data(20, 200)
        np.random.seed(42)
        signal = pd.DataFrame(
            np.random.randn(200, 20),
            index=data["close"].index,
            columns=data["close"].columns,
        )

        config = BacktestConfig(cost_bps=10.0)
        bt = CrossSectionalBacktester(config)
        sweep = bt.run_cost_sweep(signal, data["close"], data["returns_cc"], data["traded_value"], [0, 5, 10, 15, 20])

        assert len(sweep) == 5
        assert "cost_bps" in sweep.columns
        assert "net_sharpe" in sweep.columns
        assert sweep["net_sharpe"].iloc[0] >= sweep["net_sharpe"].iloc[-1]  # Higher cost -> lower Sharpe


class TestExecLag:
    """Test exec_lag comparison."""

    def test_exec_lag_comparison(self):
        """Exec lag 1 vs 2 produces different results."""
        from src.backtester import CrossSectionalBacktester, BacktestConfig

        data = make_test_data(20, 200)
        # Use a simple signal
        returns = data["returns_cc"]
        signal = returns.shift(1)  # Previous day's return

        config = BacktestConfig(cost_bps=10.0, min_liquidity_inr=0, min_names=10)
        bt = CrossSectionalBacktester(config)
        comp = bt.run_exec_lag_comparison(signal, data["close"], data["returns_cc"], data["traded_value"])

        assert len(comp) == 2
        assert set(comp["exec_lag"]) == {1, 2}
        # Different Sharpe expected (exec_lag changes timing)
        assert comp["net_sharpe"].iloc[0] != comp["net_sharpe"].iloc[1]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
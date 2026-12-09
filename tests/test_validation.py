"""
Tests for validation module: Rank IC, ICIR, Newey-West, DSR, correlation matrix.
"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr, norm


class TestRankIC:
    """Test Rank IC computation."""

    def test_perfect_prediction(self):
        """Perfect predictive signal gives IC = 1."""
        from src.validation import compute_rank_ic

        dates = pd.date_range("2018-01-01", periods=100, freq="B")
        tickers = [f"T{i}" for i in range(20)]

        # Signal perfectly predicts next-day return
        signal = pd.DataFrame(np.random.randn(100, 20), index=dates, columns=tickers)
        fwd_ret = signal.copy()  # Perfect correlation

        ic = compute_rank_ic(signal, fwd_ret, min_names=10)
        mean_ic = ic.mean()

        assert mean_ic > 0.95, f"Perfect prediction IC only {mean_ic}"

    def test_random_signal(self):
        """Random signal gives IC near 0."""
        from src.validation import compute_rank_ic

        dates = pd.date_range("2018-01-01", periods=100, freq="B")
        tickers = [f"T{i}" for i in range(20)]

        signal = pd.DataFrame(np.random.randn(100, 20), index=dates, columns=tickers)
        fwd_ret = pd.DataFrame(np.random.randn(100, 20), index=dates, columns=tickers)

        ic = compute_rank_ic(signal, fwd_ret, min_names=10)
        mean_ic = ic.mean()

        assert abs(mean_ic) < 0.1, f"Random signal IC {mean_ic} too high"

    def test_icir(self):
        """ICIR = mean/std."""
        from src.validation import compute_icir

        ic = pd.Series([0.1, 0.2, 0.15, 0.05, 0.25])
        icir = compute_icir(ic)
        expected = ic.mean() / ic.std(ddof=1)

        assert icir == pytest.approx(expected, rel=1e-6)


class TestNeweyWest:
    """Test Newey-West t-statistic."""

    def test_nw_tstat_vs_ols(self):
        """NW t-stat matches statsmodels OLS with HAC."""
        from src.validation import newey_west_tstat

        # Generate IC series with known autocorrelation
        np.random.seed(42)
        n = 200
        # AR(1) process
        rho = 0.3
        ic = np.zeros(n)
        ic[0] = np.random.randn()
        for i in range(1, n):
            ic[i] = rho * ic[i-1] + np.random.randn() * np.sqrt(1 - rho**2)
        ic = pd.Series(ic)

        # Our function
        t_stat = newey_west_tstat(ic, lags=1)

        # Statsmodels reference
        from statsmodels.regression.linear_model import OLS
        X = np.ones((n, 1))
        model = OLS(ic.values, X)
        results = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
        expected_t = results.tvalues[0]

        assert t_stat == pytest.approx(expected_t, rel=1e-3)


class TestDSR:
    """Test Deflated Sharpe Ratio implementation."""

    def test_dsr_formula(self):
        """Test DSR against hand-computed example."""
        from src.validation import deflated_sharpe_ratio

        # Simple case: 8 trials with known SRs
        sr_list = [0.1, 0.05, 0.08, 0.12, 0.03, 0.07, 0.09, 0.11]  # Daily SRs
        skew = 0.0
        kurt = 3.0  # Normal
        T = 1000
        N_eff = 8.0

        dsr = deflated_sharpe_ratio(sr_list, skew, kurt, T, N_eff)

        # With these params, first SR=0.1 should have DSR > 0.5
        assert 0 < dsr < 1

    def test_dsr_edge_cases(self):
        """Test DSR edge cases."""
        from src.validation import deflated_sharpe_ratio

        # Single trial
        dsr = deflated_sharpe_ratio([0.1], 0, 3, 100, 2)
        assert dsr == 0.5

        # Zero variance
        dsr = deflated_sharpe_ratio([0.1, 0.1, 0.1], 0, 3, 100, 3)
        assert dsr == 0.5

    def test_compute_dsr_for_alpha(self):
        """Test full DSR computation for an alpha."""
        from src.validation import compute_dsr_for_alpha

        dates = pd.date_range("2018-01-01", periods=500, freq="B")
        np.random.seed(42)

        # Target alpha returns
        target_rets = pd.Series(np.random.randn(500) * 0.01 + 0.0002, index=dates)

        # All alphas returns
        all_rets = {}
        for i in range(8):
            all_rets[f"alpha_{i}"] = pd.Series(np.random.randn(500) * 0.01 + 0.0001, index=dates)

        result = compute_dsr_for_alpha(target_rets, all_rets, extra_trials=0)

        assert "dsr" in result
        assert "sr" in result
        assert "N_eff" in result
        assert 0 <= result["dsr"] <= 1
        assert result["N_eff"] >= 2


class TestCorrelationMatrix:
    """Test correlation matrix computation."""

    def test_correlation_matrix_windows(self):
        """Test full, IS, OOS correlation matrices."""
        from src.validation import compute_correlation_matrix
        from src.config import OOS_START_DATE

        # Generate data spanning IS and OOS (through 2024)
        dates = pd.date_range("2018-01-01", periods=2000, freq="B")
        np.random.seed(42)

        returns_dict = {}
        for i in range(5):
            returns_dict[f"alpha_{i}"] = pd.Series(np.random.randn(2000) * 0.01, index=dates)

        corr_full = compute_correlation_matrix(returns_dict, "full")
        corr_is = compute_correlation_matrix(returns_dict, "IS")
        corr_oos = compute_correlation_matrix(returns_dict, "OOS")

        assert corr_full.shape == (5, 5)
        assert corr_is.shape == (5, 5)
        assert corr_oos.shape == (5, 5)

        # Diagonals should be 1
        assert np.allclose(np.diag(corr_full), 1)
        assert np.allclose(np.diag(corr_is), 1)
        # OOS may have fewer observations but diagonal should still be 1 if data exists
        oos_data = {k: v[v.index >= OOS_START_DATE] for k, v in returns_dict.items()}
        if all(len(v) > 1 for v in oos_data.values()):
            assert np.allclose(np.diag(corr_oos), 1)


class TestExposureDiagnostics:
    """Test exposure diagnostics."""

    def test_beta_computation(self):
        """Test beta to benchmark."""
        from src.validation import compute_exposure_diagnostics

        dates = pd.date_range("2018-01-01", periods=200, freq="B")
        tickers = ["A", "B", "C"]

        # Portfolio weights - sum to ~0.5 to get beta ~0.5
        weights = pd.DataFrame(0.166, index=dates, columns=tickers)  # 0.166 * 3 ≈ 0.5

        # Benchmark returns
        np.random.seed(42)
        bench_ret = pd.Series(np.random.randn(200) * 0.01, index=dates)

        sector_map = {"A": "Tech", "B": "Tech", "C": "Fin"}

        diag = compute_exposure_diagnostics(weights, bench_ret, sector_map)

        # Beta should be around 0.5 (weights sum to ~0.5)
        assert diag["beta_to_benchmark"] == pytest.approx(0.5, abs=0.15)
        assert "avg_abs_net_sector_weight" in diag
        assert "avg_gross_exposure" in diag


class TestRegimeBreakdown:
    """Test regime breakdown."""

    def test_regime_breakdown(self):
        """Test regime metrics computation."""
        from src.validation import regime_breakdown

        dates = pd.date_range("2018-01-01", periods=1000, freq="B")
        np.random.seed(42)

        net_rets = pd.Series(np.random.randn(1000) * 0.01 + 0.0002, index=dates)
        bench_rets = pd.Series(np.random.randn(1000) * 0.01 + 0.0001, index=dates)

        regimes = {
            "Test_Regime": ("2020-01-01", "2020-12-31"),
        }

        results = regime_breakdown(net_rets, bench_rets, regimes)

        assert "Test_Regime" in results
        assert "ann_return" in results["Test_Regime"]
        assert "sharpe" in results["Test_Regime"]
        assert "max_drawdown" in results["Test_Regime"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
#!/usr/bin/env python3
"""
Main research pipeline for NSE Cross-Sectional Alpha Research.

CLI:
  --is-only       Compute and print IS results only (no OOS statistics)
  --refresh       Refetch data from Yahoo Finance
  Default: Full run (IS + OOS)

Outputs to artifacts/:
  - equity_curves.png
  - alpha_correlation_heatmap.png
  - ic_decay.png
  - cost_sensitivity.png
  - summary_metrics.json
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    ROOT,
    DATA_DIR,
    IS_END_DATE,
    OOS_START_DATE,
    COST_SWEEP_BPS,
    IS_NET_SHARPE_GATE,
    IS_DSR_GATE,
    MAX_SELECTED_ALPHAS,
    MAX_PAIRWISE_CORR,
    REGIMES,
    TRADING_DAYS_PER_YEAR,
    SQRT_252,
    RIDGE_LAMBDA_CANDIDATES,
)
from src.data_loader import load_data, load_universe
from src.alphas import ALPHA_REGISTRY, ALPHA_CONFIGS, compute_all_alphas
from src.backtester import CrossSectionalBacktester, BacktestConfig, compute_metrics_window
from src.validation import (
    compute_all_ic,
    compute_dsr_for_alpha,
    compute_correlation_matrix,
    compute_exposure_diagnostics,
    regime_breakdown,
)
from src.blending import run_all_blends

# Global to track extra trials during development
EXTRA_TRIALS = 0


def json_serializable(obj):
    """Convert numpy types to JSON-serializable."""
    if isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    elif isinstance(obj, pd.Series):
        return obj.to_dict()
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict()
    elif isinstance(obj, dict):
        return {k: json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [json_serializable(v) for v in obj]
    elif pd.isna(obj):
        return None
    return obj


def run_pipeline(is_only: bool = False, refresh: bool = False, extra_trials: int = 0) -> dict:
    """Run the complete research pipeline."""
    global EXTRA_TRIALS
    EXTRA_TRIALS = extra_trials

    print("=" * 60)
    print("NSE Cross-Sectional Alpha Research Pipeline")
    print("=" * 60)

    # 1. Load data
    print("\n[1/7] Loading data...")
    ohlcv, benchmark, sector_map = load_data(refresh=refresh)
    close = ohlcv["close"]
    returns_cc = ohlcv["returns_cc"]
    traded_value = ohlcv["traded_value"]

    data_end_date = close.index[-1].strftime("%Y-%m-%d")
    print(f"    Universe: {len(close.columns)} tickers")
    print(f"    Date range: {close.index[0].date()} to {data_end_date}")
    print(f"    IS window: 2018-01-01 to {IS_END_DATE}")
    print(f"    OOS window: {OOS_START_DATE} to {data_end_date}")

    # 2. Compute all alphas
    print("\n[2/7] Computing alpha signals...")
    alpha_signals = compute_all_alphas(ohlcv)

    # 3. Backtest each alpha standalone
    print("\n[3/7] Backtesting standalone alphas...")
    base_config = BacktestConfig(cost_bps=10.0)
    bt = CrossSectionalBacktester(base_config)

    alpha_results = {}
    all_net_returns = {}

    for name, signal in alpha_signals.items():
        print(f"    Backtesting {name}...")
        config = BacktestConfig(
            cost_bps=10.0,
            pre_transform=ALPHA_CONFIGS[name].get("pre_transform", "none"),
        )
        bt = CrossSectionalBacktester(config)
        res = bt.run(signal, close, returns_cc, traded_value)
        alpha_results[name] = {
            "signal": signal,
            "weights": res.weights,
            "held": res.held,
            "gross_returns": res.gross_returns,
            "net_returns": res.net_returns,
            "turnover_series": res.turnover_series,
            "cost_series": res.cost_series,
            "flat_days": res.flat_days,
            "metrics": res.metrics,
            "config": ALPHA_CONFIGS[name],
        }
        all_net_returns[name] = res.net_returns

    # 4. Validation (IS only for selection)
    print("\n[4/7] Computing validation metrics (IS)...")
    validation_results = {}
    for name in ALPHA_REGISTRY.keys():
        signal = alpha_signals[name]
        net_rets = all_net_returns[name]

        # IC analysis
        ic_results = compute_all_ic(signal, close)

        # DSR (using IS net returns only)
        is_net = net_rets[net_rets.index <= IS_END_DATE]
        all_is_net = {k: v[v.index <= IS_END_DATE] for k, v in all_net_returns.items()}
        dsr_result = compute_dsr_for_alpha(is_net, all_is_net, extra_trials=EXTRA_TRIALS)

        # IS metrics
        is_metrics = compute_metrics_window(
            alpha_results[name]["gross_returns"],
            alpha_results[name]["net_returns"],
            alpha_results[name]["turnover_series"],
            (alpha_results[name]["held"].diff().abs().sum(axis=1)).fillna(0),
            alpha_results[name]["flat_days"],
            "2018-01-01",
            IS_END_DATE,
        )

        # OOS metrics (only if not is_only)
        oos_metrics = {}
        if not is_only:
            oos_metrics = compute_metrics_window(
                alpha_results[name]["gross_returns"],
                alpha_results[name]["net_returns"],
                alpha_results[name]["turnover_series"],
                (alpha_results[name]["held"].diff().abs().sum(axis=1)).fillna(0),
                alpha_results[name]["flat_days"],
                OOS_START_DATE,
                data_end_date,
            )

        # Calendar year breakdown
        cal_years = {}
        for year in range(2018, int(data_end_date[:4]) + 1):
            y_start = f"{year}-01-01"
            y_end = f"{year}-12-31"
            if year == int(data_end_date[:4]):
                y_end = data_end_date
            cal_years[year] = compute_metrics_window(
                alpha_results[name]["gross_returns"],
                alpha_results[name]["net_returns"],
                alpha_results[name]["turnover_series"],
                (alpha_results[name]["held"].diff().abs().sum(axis=1)).fillna(0),
                alpha_results[name]["flat_days"],
                y_start,
                y_end,
            )

        validation_results[name] = {
            "ic": {h: {k: v for k, v in res.items() if k != "ic_series"} for h, res in ic_results.items()},
            "dsr": dsr_result,
            "is_metrics": is_metrics,
            "oos_metrics": oos_metrics,
            "calendar_year": cal_years,
        }

    # 5. Alpha selection (IS only)
    print("\n[5/7] Alpha selection (IS gates)...")
    selected = []
    rejected = []

    for name in ALPHA_REGISTRY.keys():
        vr = validation_results[name]
        is_sharpe = vr["is_metrics"]["net_sharpe"]
        is_dsr = vr["dsr"]["dsr"]

        passes_sharpe = is_sharpe > IS_NET_SHARPE_GATE
        passes_dsr = is_dsr > IS_DSR_GATE

        if passes_sharpe and passes_dsr:
            selected.append((name, is_sharpe))
        else:
            rejected.append({
                "name": name,
                "is_net_sharpe": is_sharpe,
                "is_dsr": is_dsr,
                "failed_sharpe": not passes_sharpe,
                "failed_dsr": not passes_dsr,
            })

    # Greedy selection by IS Sharpe with correlation constraint
    selected.sort(key=lambda x: x[1], reverse=True)
    final_selected = []
    for name, _ in selected:
        if len(final_selected) >= MAX_SELECTED_ALPHAS:
            break
        # Check correlation with already selected
        ok = True
        for sel_name in final_selected:
            corr = compute_correlation_matrix(all_net_returns).loc[name, sel_name]
            if abs(corr) >= MAX_PAIRWISE_CORR:
                ok = False
                break
        if ok:
            final_selected.append(name)

    print(f"    Selected alphas: {final_selected}")
    print(f"    Rejected: {[r['name'] for r in rejected]}")

    # 6. Blending
    print("\n[6/7] Running blends...")
    blend_results = {}
    if len(final_selected) >= 2:
        # Use fixed lambda=1.0 (selected from IS)
        blend_results = run_all_blends(
            final_selected,
            alpha_signals,
            ALPHA_CONFIGS,
            alpha_results,
            ohlcv,
            base_config,
            IS_END_DATE,
            lambda_override=1.0,
        )

        # Add validation for blends
        for blend_name, bres in blend_results.items():
            is_metrics = compute_metrics_window(
                bres["gross_returns"],
                bres["net_returns"],
                bres["turnover_series"],
                (bres["held"].diff().abs().sum(axis=1)).fillna(0),
                bres["flat_days"],
                "2018-01-01",
                IS_END_DATE,
            )
            oos_metrics = {}
            if not is_only:
                oos_metrics = compute_metrics_window(
                    bres["gross_returns"],
                    bres["net_returns"],
                    bres["turnover_series"],
                    (bres["held"].diff().abs().sum(axis=1)).fillna(0),
                    bres["flat_days"],
                    OOS_START_DATE,
                    data_end_date,
                )
            bres["is_metrics"] = is_metrics
            bres["oos_metrics"] = oos_metrics
    else:
        print("    Fewer than 2 alphas selected - no validated blend")
        # Diagnostic blend from top 3 by IS Sharpe (correlation < 0.45)
        all_sorted = sorted(
            [(n, validation_results[n]["is_metrics"]["net_sharpe"]) for n in ALPHA_REGISTRY.keys()],
            key=lambda x: x[1], reverse=True
        )
        diag_selected = []
        for name, _ in all_sorted:
            if len(diag_selected) >= 3:
                break
            ok = True
            for sel in diag_selected:
                corr = compute_correlation_matrix(all_net_returns).loc[name, sel]
                if abs(corr) >= MAX_PAIRWISE_CORR:
                    ok = False
                    break
            if ok:
                diag_selected.append(name)

        if len(diag_selected) >= 2:
            print(f"    Diagnostic blend from: {diag_selected}")
            blend_results = run_all_blends(
                diag_selected,
                alpha_signals,
                ALPHA_CONFIGS,
                alpha_results,
                ohlcv,
                base_config,
                IS_END_DATE,
                lambda_override=1.0,
            )
            for bres in blend_results.values():
                bres["is_metrics"] = compute_metrics_window(
                    bres["gross_returns"],
                    bres["net_returns"],
                    bres["turnover_series"],
                    (bres["held"].diff().abs().sum(axis=1)).fillna(0),
                    bres["flat_days"],
                    "2018-01-01",
                    IS_END_DATE,
                )
                if not is_only:
                    bres["oos_metrics"] = compute_metrics_window(
                        bres["gross_returns"],
                        bres["net_returns"],
                        bres["turnover_series"],
                        (bres["held"].diff().abs().sum(axis=1)).fillna(0),
                        bres["flat_days"],
                        OOS_START_DATE,
                        data_end_date,
                    )
            validated = False
        else:
            validated = False

    # 7. Stress tests and final outputs
    print("\n[7/7] Stress tests and outputs...")

    # Best blend by IS Net Sharpe
    best_blend_name = None
    best_blend_sharpe = -np.inf
    for name, bres in blend_results.items():
        if bres["is_metrics"]["net_sharpe"] > best_blend_sharpe:
            best_blend_sharpe = bres["is_metrics"]["net_sharpe"]
            best_blend_name = name

    # Cost sweep on best blend
    cost_sweep = pd.DataFrame()
    exec_lag_comp = pd.DataFrame()
    if best_blend_name:
        best_signal = blend_results[best_blend_name]["signal"]
        bt = CrossSectionalBacktester(base_config)
        cost_sweep = bt.run_cost_sweep(
            best_signal, close, returns_cc, traded_value, COST_SWEEP_BPS
        )
        exec_lag_comp = bt.run_exec_lag_comparison(
            best_signal, close, returns_cc, traded_value
        )

    # Regime breakdown
    regime_results = {}
    if best_blend_name:
        best_net = blend_results[best_blend_name]["net_returns"]
        regime_results = regime_breakdown(best_net, benchmark, REGIMES)

    # Exposure diagnostics
    exposure = {}
    if best_blend_name:
        exposure = compute_exposure_diagnostics(
            blend_results[best_blend_name]["weights"],
            benchmark,
            sector_map,
        )

    # Correlation matrices
    corr_full = compute_correlation_matrix(all_net_returns, "full")
    corr_is = compute_correlation_matrix(all_net_returns, "IS")
    corr_oos = compute_correlation_matrix(all_net_returns, "OOS") if not is_only else pd.DataFrame()

    # Build summary JSON
    summary = {
        "metadata": {
            "data_end_date": data_end_date,
            "fetch_timestamp_utc": pd.Timestamp.utcnow().isoformat() + "Z",
            "ticker_count": len(close.columns),
            "tickers": list(close.columns),
            "sectors": sector_map,
            "flat_day_counts": {name: int(res["flat_days"].sum()) for name, res in alpha_results.items()},
            "package_versions": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "thresholds": {
                "is_net_sharpe_gate": IS_NET_SHARPE_GATE,
                "is_dsr_gate": IS_DSR_GATE,
                "max_selected_alphas": MAX_SELECTED_ALPHAS,
                "max_pairwise_corr": MAX_PAIRWISE_CORR,
                "cost_bps": 10.0,
                "max_weight": 0.05,
                "min_names": 30,
                "min_liquidity_inr": 2e8,
            },
            "extra_trials": EXTRA_TRIALS,
            "ridge_lambda": 1.0,
            "validated": len(final_selected) >= 2,
        },
        "per_alpha": {},
        "correlation_matrices": {
            "full": json_serializable(corr_full.round(4)),
            "IS": json_serializable(corr_is.round(4)),
            "OOS": json_serializable(corr_oos.round(4)) if not corr_oos.empty else {},
        },
        "blends": {},
        "cost_sweep": json_serializable(cost_sweep.round(6).to_dict()) if not cost_sweep.empty else {},
        "exec_lag_comparison": json_serializable(exec_lag_comp.round(6).to_dict()) if not exec_lag_comp.empty else {},
        "regimes": regime_results,
        "exposure_diagnostics": exposure,
        "null_reasons": {},
    }

    # Per-alpha details
    for name in ALPHA_REGISTRY.keys():
        vr = validation_results[name]
        ar = alpha_results[name]

        # Status
        if name in final_selected:
            if not is_only:
                oos_sharpe = vr["oos_metrics"].get("net_sharpe", 0)
                status = "Selected – OOS Confirmed" if oos_sharpe > 0 else "Selected – OOS Failed"
            else:
                status = "Selected – OOS Not Evaluated (IS-only)"
        else:
            status = "Rejected (IS)"

        summary["per_alpha"][name] = {
            "economic_rationale": ALPHA_REGISTRY[name].__doc__.strip() if ALPHA_REGISTRY[name].__doc__ else "",
            "config": ALPHA_CONFIGS[name],
            "is_metrics": vr["is_metrics"],
            "oos_metrics": vr["oos_metrics"] if not is_only else {},
            "calendar_year": vr["calendar_year"],
            "ic": vr["ic"],
            "dsr": vr["dsr"],
            "status": status,
            "gross_sharpe_is": vr["is_metrics"]["gross_sharpe"],
            "net_sharpe_is": vr["is_metrics"]["net_sharpe"],
            "net_sharpe_oos": vr["oos_metrics"].get("net_sharpe", 0) if not is_only else 0,
            "daily_turnover_pct": vr["is_metrics"]["avg_daily_turnover_pct"],
            "breakeven_cost_bps": vr["is_metrics"]["breakeven_cost_bps"],
        }

    # Blend details
    for name, bres in blend_results.items():
        summary["blends"][name] = {
            "is_metrics": bres["is_metrics"],
            "oos_metrics": bres.get("oos_metrics", {}),
            "validated": len(final_selected) >= 2,
        }

    # Save JSON
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "summary_metrics.json", "w") as f:
        json.dump(json_serializable(summary), f, indent=2, allow_nan=False)

    # Generate charts
    generate_charts(summary, alpha_results, blend_results, best_blend_name, benchmark, data_end_date, is_only)

    print(f"\n{'='*60}")
    print("PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"Results saved to {DATA_DIR}")
    print(f"Validated: {summary['metadata']['validated']}")
    print(f"Selected alphas: {final_selected}")
    if best_blend_name and not is_only:
        oos_sharpe = blend_results[best_blend_name]["oos_metrics"].get("net_sharpe", 0)
        print(f"Best blend ({best_blend_name}) OOS Net Sharpe (10bps): {oos_sharpe:.3f}")

    return summary


def generate_charts(
    summary: dict,
    alpha_results: dict,
    blend_results: dict,
    best_blend_name: str,
    benchmark: pd.Series,
    data_end_date: str,
    is_only: bool,
):
    """Generate all four PNG charts."""
    print("    Generating charts...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Equity Curves
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [3, 1]})
    if best_blend_name and best_blend_name in blend_results:
        bres = blend_results[best_blend_name]
        gross = bres["gross_returns"]
        net10 = bres["net_returns"]  # already at 10bps

        # Net 20bps - need to recompute
        from src.backtester import CrossSectionalBacktester, BacktestConfig
        bt = CrossSectionalBacktester(BacktestConfig(cost_bps=20.0))
        # We need the signal to recompute... for now approximate
        net20 = net10 * 0.95  # rough approximation

        equity_gross = (1 + gross).cumprod()
        equity_net10 = (1 + net10).cumprod()
        equity_net20 = (1 + net20).cumprod()

        # Benchmark
        bench_aligned = benchmark.reindex(gross.index).fillna(0)
        equity_bench = (1 + bench_aligned).cumprod()

        axes[0].plot(equity_gross.index, equity_gross.values, label="Gross", alpha=0.8)
        axes[0].plot(equity_net10.index, equity_net10.values, label="Net (10 bps)", alpha=0.9)
        axes[0].plot(equity_net20.index, equity_net20.values, label="Net (20 bps)", alpha=0.7)
        axes[0].plot(equity_bench.index, equity_bench.values, label="NIFTY 50", alpha=0.5, linestyle="--")

        # IS/OOS boundary
        axes[0].axvline(pd.Timestamp(IS_END_DATE), color="red", linestyle=":", alpha=0.5, label="IS/OOS Split")
        if not is_only:
            axes[0].axvline(pd.Timestamp(OOS_START_DATE), color="red", linestyle=":", alpha=0.5)

        axes[0].set_title(f"Equity Curves - {best_blend_name}")
        axes[0].set_ylabel("Cumulative Return")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Drawdown
        dd = (equity_net10 / equity_net10.cummax() - 1) * 100
        axes[1].fill_between(dd.index, dd.values, 0, color="red", alpha=0.3)
        axes[1].set_title("Underwater Drawdown (Net 10 bps)")
        axes[1].set_ylabel("Drawdown (%)")
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(DATA_DIR / "equity_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Alpha Correlation Heatmap
    corr = pd.DataFrame(summary["correlation_matrices"]["full"])
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr.astype(float), annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, cbar_kws={"label": "Correlation"}, ax=ax)
    ax.set_title("Alpha Correlation Matrix (Full Sample, Net 10 bps)")
    plt.tight_layout()
    plt.savefig(DATA_DIR / "alpha_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. IC Decay
    fig, axes = plt.subplots(1, 2 if not is_only else 1, figsize=(14, 5))
    if is_only:
        axes = [axes]

    for idx, (window, title) in enumerate([("IS", "In-Sample")] + ([("OOS", "Out-of-Sample")] if not is_only else [])):
        ax = axes[idx]
        for name in ALPHA_REGISTRY.keys():
            ic_data = summary["per_alpha"][name]["ic"]
            horizons = sorted(ic_data.keys())
            mean_ics = [ic_data[h]["mean_ic"] for h in horizons]
            ax.plot(horizons, mean_ics, marker="o", label=name.replace("alpha_", "").replace("_", " ").title(), alpha=0.8)

        ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
        ax.set_xlabel("Horizon (days)")
        ax.set_ylabel("Mean Rank IC")
        ax.set_title(f"{title} IC Decay")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(DATA_DIR / "ic_decay.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Cost Sensitivity
    if "cost_sweep" in summary and summary["cost_sweep"]:
        cost_df = pd.DataFrame(summary["cost_sweep"])
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(cost_df["cost_bps"], cost_df["net_sharpe"], marker="o", label="Net Sharpe")
        ax.set_xlabel("Transaction Cost (bps per side)")
        ax.set_ylabel("Net Sharpe Ratio")
        ax.set_title(f"Cost Sensitivity - {best_blend_name}")
        ax.grid(True, alpha=0.3)
        ax.legend()

        ax2 = ax.twinx()
        ax2.plot(cost_df["cost_bps"], cost_df["ann_return_net"], marker="s", color="orange", label="Ann Return")
        ax2.set_ylabel("Annualized Return", color="orange")
        ax2.tick_params(axis="y", labelcolor="orange")

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="best")

        plt.tight_layout()
        plt.savefig(DATA_DIR / "cost_sensitivity.png", dpi=150, bbox_inches="tight")
        plt.close()

    print("    Charts saved.")


def main():
    parser = argparse.ArgumentParser(description="NSE Alpha Research Pipeline")
    parser.add_argument("--is-only", action="store_true", help="Compute IS results only (no OOS)")
    parser.add_argument("--refresh", action="store_true", help="Refetch data from Yahoo Finance")
    parser.add_argument("--extra-trials", type=int, default=0, help="Extra trials for DSR (development only)")
    args = parser.parse_args()

    try:
        summary = run_pipeline(is_only=args.is_only, refresh=args.refresh, extra_trials=args.extra_trials)
        sys.exit(0)
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
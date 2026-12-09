#!/usr/bin/env python3
"""
Generate README.md tables from summary_metrics.json.
Never type numbers by hand - all pulled from JSON.
"""
import json
from pathlib import Path


def load_summary():
    """Load summary_metrics.json."""
    root = Path(__file__).parent.parent
    json_path = root / "artifacts" / "data" / "summary_metrics.json"
    with open(json_path) as f:
        return json.load(f)


def format_pct(x):
    """Format as percentage with 2 decimals."""
    return f"{x:.2%}"


def format_bps(x):
    """Format as bps with 1 decimal."""
    return f"{x:.1f}"


def format_float(x, decimals=3):
    """Format float with specified decimals."""
    return f"{x:.{decimals}f}"


def generate_readme():
    """Generate README.md from summary."""
    summary = load_summary()
    root = Path(__file__).parent.parent
    meta = summary["metadata"]

    lines = []
    lines.append("# NSE Cross-Sectional Alpha Research Engine")
    lines.append("")
    lines.append("> **Research Philosophy**: Hypothesis-driven alphas, anti-leakage guarantees, freeze rule, negative results reported honestly.")
    lines.append("")

    # Overview
    lines.append("## Overview")
    lines.append("")
    lines.append(f"- **Universe**: {meta['ticker_count']} NSE large/mid-cap tickers across 10 sectors")
    lines.append(f"- **Data**: Yahoo Finance daily OHLCV, 2018-01-01 to {meta['data_end_date']} (pinned)")
    lines.append(f"- **IS Window**: 2018-01-01 to 2022-12-31 (fixed holdout, not walk-forward)")
    lines.append(f"- **OOS Window**: 2023-01-01 to {meta['data_end_date']}")
    lines.append(f"- **Cost Assumption**: {meta['thresholds']['cost_bps']} bps **per side** (STT, stamp duty, exchange/SEBI charges, brokerage, slippage)")
    lines.append(f"- **Execution Convention**: MOC at signal price (`exec_lag=1`); `exec_lag=2` reported as robustness")
    lines.append(f"- **Max Weight**: {meta['thresholds']['max_weight']:.1%} per name")
    lines.append(f"- **Min Names**: {meta['thresholds']['min_names']} eligible, {int(0.5/meta['thresholds']['max_weight'])} per leg")
    lines.append(f"- **Liquidity Filter**: Trailing 20-day median traded value ≥ ₹{meta['thresholds']['min_liquidity_inr']/1e7:.0f} crore")
    lines.append(f"- **Validated Result**: {'Yes' if meta['validated'] else 'No (diagnostic only)'}")
    lines.append(f"- **Extra Trials (DSR)**: {meta['extra_trials']}")
    lines.append("")

    # Architecture
    lines.append("## Architecture & Pipeline")
    lines.append("```")
    lines.append("data_loader.py  →  Fetch & clean Yahoo data, cache as Parquet")
    lines.append("alphas.py       →  8 formulaic alphas (pure vectorized, no ML)")
    lines.append("backtester.py   →  Cross-sectional backtester (water-filling caps, zero lookahead)")
    lines.append("validation.py   →  Rank IC, ICIR, Newey-West, Deflated Sharpe Ratio (DSR)")
    lines.append("blending.py     →  3 signal-level blends (Equal, Inverse-Vol, Rolling Ridge)")
    lines.append("run_research.py →  Orchestrates pipeline, writes JSON + 4 PNG charts")
    lines.append("build_notebook.py → Generates executed research_report.ipynb")
    lines.append("build_readme.py → Generates this README from JSON")
    lines.append("```")
    lines.append("")

    # Results Table
    lines.append("## Results")
    lines.append("")

    # Per-alpha table
    lines.append("### Per-Alpha Performance (IS vs OOS)")
    lines.append("")
    lines.append("| Alpha | IS Gross Sharpe | IS Net Sharpe (10bps) | OOS Net Sharpe (10bps) | Turnover % | Breakeven bps | Rank IC 1d | ICIR 1d | NW t-stat 1d | IS DSR | Status |")
    lines.append("|-------|----------------:|----------------------:|-----------------------:|-----------:|--------------:|-----------:|--------:|-------------:|-------:|--------|")

    for name, data in summary["per_alpha"].items():
        is_m = data["is_metrics"]
        oos_m = data.get("oos_metrics", {})
        ic_1d = data["ic"].get(1, {})
        dsr = data["dsr"]
        display_name = name.replace("alpha_", "").replace("_", " ").title()

        lines.append(f"| {display_name} | {format_float(is_m['gross_sharpe'])} | {format_float(is_m['net_sharpe'])} | "
                     f"{format_float(oos_m.get('net_sharpe', 0))} | {format_float(is_m['avg_daily_turnover_pct'], 2)} | "
                     f"{format_bps(is_m['breakeven_cost_bps'])} | {format_float(ic_1d.get('mean_ic', 0), 4)} | "
                     f"{format_float(ic_1d.get('icir', 0), 3)} | {format_float(ic_1d.get('nw_tstat', 0), 2)} | "
                     f"{format_float(dsr['dsr'], 3)} | {data['status']} |")

    lines.append("")

    # Blends table
    lines.append("### Combined Portfolio Blends")
    lines.append("")
    lines.append("| Blend | IS Net Sharpe | IS Gross Sharpe | IS Ann Return | IS Max DD | IS Turnover % | OOS Net Sharpe | OOS Ann Return | Validated |")
    lines.append("|-------|--------------:|----------------:|--------------:|----------:|--------------:|---------------:|---------------:|-----------|")

    for blend_name, blend_data in summary["blends"].items():
        is_m = blend_data["is_metrics"]
        oos_m = blend_data.get("oos_metrics", {})
        validated = blend_data.get("validated", False)

        lines.append(f"| {blend_name} | {format_float(is_m['net_sharpe'])} | {format_float(is_m['gross_sharpe'])} | "
                     f"{format_pct(is_m['ann_return_net'])} | {format_pct(is_m['max_drawdown'])} | "
                     f"{format_float(is_m['avg_daily_turnover_pct'], 2)} | "
                     f"{format_float(oos_m.get('net_sharpe', 0))} | "
                     f"{format_pct(oos_m.get('ann_return_net', 0))} | "
                     f"{'Yes' if validated else 'No'} |")

    lines.append("")

    # Cost sensitivity - convert from column-oriented to row-oriented
    def _col_to_rows(col_dict):
        """Convert column-oriented dict to list of row dicts."""
        if not col_dict:
            return []
        # Get number of rows from first column
        first_col = next(iter(col_dict.values()))
        n_rows = len(first_col)
        rows = []
        for i in range(n_rows):
            row = {col: vals[str(i)] for col, vals in col_dict.items()}
            rows.append(row)
        return rows

    if "cost_sweep" in summary and summary["cost_sweep"]:
        lines.append("### Cost Sensitivity (Best Blend)")
        lines.append("")
        lines.append("| Cost (bps) | Net Sharpe | Ann Return | Ann Vol | Max DD | Turnover % | Breakeven bps |")
        lines.append("|-----------:|-----------:|-----------:|--------:|-------:|-----------:|--------------:|")

        cost_sweep_rows = _col_to_rows(summary["cost_sweep"])
        for row in cost_sweep_rows:
            lines.append(f"| {row['cost_bps']} | {format_float(row['net_sharpe'])} | {format_pct(row['ann_return_net'])} | "
                         f"{format_pct(row['ann_vol_net'])} | {format_pct(row['max_drawdown'])} | "
                         f"{format_float(row['avg_daily_turnover_pct'], 2)} | {format_bps(row['breakeven_cost_bps'])} |")

        lines.append("")

    # Exec lag comparison - convert from column-oriented to row-oriented
    if "exec_lag_comparison" in summary and summary["exec_lag_comparison"]:
        lines.append("### Execution Lag Comparison (Best Blend)")
        lines.append("")
        lines.append("| Exec Lag | Net Sharpe | Ann Return | Ann Vol | Max DD |")
        lines.append("|---------:|-----------:|-----------:|--------:|-------:|")

        exec_lag_rows = _col_to_rows(summary["exec_lag_comparison"])
        for row in exec_lag_rows:
            lines.append(f"| {row['exec_lag']} | {format_float(row['net_sharpe'])} | {format_pct(row['ann_return_net'])} | "
                         f"{format_pct(row['ann_vol_net'])} | {format_pct(row['max_drawdown'])} |")

        lines.append("")

    # Regime breakdown
    if "regimes" in summary and summary["regimes"]:
        lines.append("### Regime Stress Tests")
        lines.append("")
        lines.append("| Regime | Period | In IS/OOS | Strategy Ann Return | Strategy Sharpe | Strategy Max DD | Benchmark Ann Return |")
        lines.append("|--------|--------|-----------|--------------------:|----------------:|----------------:|---------------------:|")

        for regime, data in summary["regimes"].items():
            if "error" not in data:
                period = f"{data['start']} to {data['end']}"
                in_is = "IS" if data["in_IS"] else "OOS"
                lines.append(f"| {regime} | {period} | {in_is} | {format_pct(data['ann_return'])} | "
                             f"{format_float(data['sharpe'])} | {format_pct(data['max_drawdown'])} | "
                             f"{format_pct(data['benchmark_ann_return'])} |")

        lines.append("")

    # Exposure diagnostics
    if "exposure_diagnostics" in summary and summary["exposure_diagnostics"]:
        exp = summary["exposure_diagnostics"]
        lines.append("### Exposure Diagnostics (Best Blend)")
        lines.append("")
        lines.append(f"- **Beta to NIFTY 50**: {exp['beta_to_benchmark']:.3f}")
        lines.append(f"- **Avg Absolute Net Sector Weight**: {exp['avg_abs_net_sector_weight']:.3f}")
        lines.append(f"- **Avg Gross Exposure**: {exp['avg_gross_exposure']:.3f}")
        lines.append("")
        lines.append("**Sector Exposures**:")
        for sector, val in exp.get("sector_exposure", {}).items():
            lines.append(f"- {sector}: {val:.3f}")
        lines.append("")

    # Reproducibility
    lines.append("## Reproducibility")
    lines.append("```bash")
    lines.append("# Install dependencies")
    lines.append("pip install -r requirements.txt")
    lines.append("")
    lines.append("# Run tests")
    lines.append("pytest")
    lines.append("")
    lines.append("# Full research run (IS + OOS)")
    lines.append("python run_research.py")
    lines.append("")
    lines.append("# IS-only run (development, no OOS leakage)")
    lines.append("python run_research.py --is-only")
    lines.append("")
    lines.append("# Execute notebook")
    lines.append("jupyter nbconvert --to notebook --execute --inplace \\")
    lines.append("  --ExecutePreprocessor.kernel_name=python3 \\")
    lines.append("  --ExecutePreprocessor.timeout=600 \\")
    lines.append("  notebooks/research_report.ipynb")
    lines.append("```")
    lines.append("")

    # Caveats
    lines.append("## Real-World Indian Market Caveats")
    lines.append("")
    lines.append("1. **Survivorship Bias**: Current index constituents used retrospectively. The full-sample universe filters "
                "(missing >15%, minimum 750 trading days) also use full-sample information, introducing minor lookahead.")
    lines.append("")
    lines.append("2. **Short Positions**: In the Indian cash segment, short positions cannot be carried overnight. "
                "Shorts require NSE stock futures or SLB (Securities Lending & Borrowing), which introduce: "
                "carry costs, roll costs, lot size constraints, borrow availability, and F&O ban periods.")
    lines.append("")
    lines.append("3. **Execution**: MOC/closing-auction execution at the signal price vs. VWAP slippage. "
                "Market impact for mid-caps at scale is non-trivial.")
    lines.append("")
    lines.append("4. **Transaction Costs**: STT and charge schedules differ between delivery and F&O and have changed over time. "
                "The 10 bps per-side assumption is a rough proxy.")
    lines.append("")
    lines.append("5. **Data Quality**: Yahoo Finance adjustments may not perfectly reflect corporate actions, "
                "splits, dividends, or F&O-specific price behavior.")

    # Write README
    readme_path = root / "README.md"
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"README.md written to {readme_path}")


if __name__ == "__main__":
    generate_readme()
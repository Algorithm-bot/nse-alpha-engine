#!/usr/bin/env python3
"""
Generate research_report.ipynb from summary_metrics.json using nbformat.
The notebook must run correctly when executed from notebooks/ directory.
"""
import json
from pathlib import Path
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell, new_raw_cell


def find_root():
    """Locate project root by finding artifacts directory."""
    from pathlib import Path
    cwd = Path.cwd()
    for p in [cwd] + list(cwd.parents):
        if (p / "artifacts").exists():
            return p
    raise FileNotFoundError("Could not find project root with artifacts/ directory")


def load_summary():
    """Load summary_metrics.json."""
    root = find_root()
    json_path = root / "artifacts" / "data" / "summary_metrics.json"
    with open(json_path) as f:
        return json.load(f)


def generate_notebook():
    """Generate the research report notebook."""
    summary = load_summary()
    root = find_root()
    artifacts_dir = root / "artifacts" / "data"

    nb = new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}}

    # ============================================================
    # Cell 1: Title and Imports
    # ============================================================
    nb.cells.append(new_markdown_cell("""
# NSE Cross-Sectional Alpha Research Report

**Autonomous Build Specification v2** — Honest research artifact.
Negative results ("no alpha survives costs and out-of-sample testing") are acceptable and valuable outcomes.

**Freeze Rule**: Alpha formulas, parameters, thresholds and gates were frozen before the first full IS+OOS run.
"""))

    nb.cells.append(new_code_cell("""
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Robust root detection
ROOT = next(p for p in (Path.cwd(), Path.cwd().parent) if (p / "artifacts").exists())
ARTIFACTS = ROOT / "artifacts" / "data"

with open(ARTIFACTS / "summary_metrics.json") as f:
    summary = json.load(f)

meta = summary["metadata"]
print(f"Data end date: {meta['data_end_date']}")
print(f"Tickers: {meta['ticker_count']}")
print(f"Validated: {meta['validated']}")
print(f"Extra trials: {meta['extra_trials']}")
"""))

    # ============================================================
    # Section 1: Executive Summary & Universe Construction
    # ============================================================
    nb.cells.append(new_markdown_cell("""
## 1. Executive Summary & Universe Construction
"""))

    nb.cells.append(new_code_cell("""
meta = summary["metadata"]
print(f"**Universe:** {meta['ticker_count']} tickers")
print(f"**Date Range:** {meta.get('date_range', {}).get('start', 'N/A')} to {meta['data_end_date']}")
print(f"**IS Window:** 2018-01-01 to 2022-12-31")
print(f"**OOS Window:** 2023-01-01 to {meta['data_end_date']}")
print(f"**Cost Assumption:** {meta['thresholds']['cost_bps']} bps per side")
print(f"**Max Weight:** {meta['thresholds']['max_weight']:.1%}")
print(f"**Min Names:** {meta['thresholds']['min_names']}")
print(f"**Min Liquidity:** ₹{meta['thresholds']['min_liquidity_inr']/1e7:.0f} crore")
print(f"**Flat Day Counts:** {meta['flat_day_counts']}")
print(f"**Survivorship Caveat:** Current index constituents used retrospectively; "
      f"full-sample universe filters (missing >15%, min 750 days) introduce minor lookahead.")
print(f"**Final Verdict:** {'VALIDATED' if meta['validated'] else 'NOT VALIDATED'} "
      f"({'OOS Confirmed' if meta['validated'] and any(b.get('oos_metrics',{{}}).get('net_sharpe',0)>0 for b in summary['blends'].values()) else 'OOS Failed/Not Evaluated'})")
"""))

    # ============================================================
    # Section 2: Full 8-Alpha Table
    # ============================================================
    nb.cells.append(new_markdown_cell("""
## 2. Full 8-Alpha Performance Table (IS vs OOS)
"""))

    nb.cells.append(new_code_cell("""
import pandas as pd

rows = []
for name, data in summary["per_alpha"].items():
    is_m = data["is_metrics"]
    oos_m = data.get("oos_metrics", {})
    ic_1d = data["ic"].get(1, {})
    ic_5d = data["ic"].get(5, {})
    dsr = data["dsr"]

    rows.append({
        "Alpha": name.replace("alpha_", "").replace("_", " ").title(),
        "IS Gross Sharpe": is_m["gross_sharpe"],
        "IS Net Sharpe (10bps)": is_m["net_sharpe"],
        "OOS Net Sharpe (10bps)": oos_m.get("net_sharpe", 0),
        "Daily Turnover %": is_m["avg_daily_turnover_pct"],
        "Breakeven bps": is_m["breakeven_cost_bps"],
        "Rank IC 1d": ic_1d.get("mean_ic", 0),
        "ICIR 1d": ic_1d.get("icir", 0),
        "NW t-stat 1d": ic_1d.get("nw_tstat", 0),
        "Rank IC 5d": ic_5d.get("mean_ic", 0),
        "ICIR 5d": ic_5d.get("icir", 0),
        "NW t-stat 5d": ic_5d.get("nw_tstat", 0),
        "IS DSR": dsr["dsr"],
        "Status": data["status"],
    })

df = pd.DataFrame(rows)
pd.set_option('display.float_format', '{:.4f}'.format)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
display(df)
"""))

    # ============================================================
    # Section 3: Economic Rationales
    # ============================================================
    nb.cells.append(new_markdown_cell("""
## 3. Economic Rationales for All 8 Alphas
"""))

    nb.cells.append(new_code_cell("""
for name, data in summary["per_alpha"].items():
    rationale = data.get("economic_rationale", "N/A")
    config = data.get("config", {})
    pre_t = config.get("pre_transform", "none")
    print(f"**{name.replace('alpha_', '').replace('_', ' ').title()}** (pre_transform={pre_t})")
    print(f"> {rationale}")
    print()
"""))

    # ============================================================
    # Section 4: Post-Mortem on Rejected/OOS-Failed Alphas
    # ============================================================
    nb.cells.append(new_markdown_cell("""
## 4. Post-Mortem on Rejected or OOS-Failed Alphas

Evidence-driven analysis. Rule-based tags suggest likely cause:
- **Cost-driven**: Gross Sharpe > 0 but Net Sharpe ≤ 0 (breakeven < 10 bps)
- **Signal decay**: Gross Sharpe or IC falls sharply IS → OOS
- **No edge**: Gross Sharpe ≈ 0 in IS
"""))

    nb.cells.append(new_code_cell("""
for name, data in summary["per_alpha"].items():
    if "Selected" not in data["status"]:
        is_m = data["is_metrics"]
        oos_m = data.get("oos_metrics", {})
        ic_1d = data["ic"].get(1, {})
        ic_5d = data["ic"].get(5, {})

        gross_is = is_m["gross_sharpe"]
        net_is = is_m["net_sharpe"]
        gross_oos = oos_m.get("gross_sharpe", 0)
        net_oos = oos_m.get("net_sharpe", 0)
        breakeven = is_m["breakeven_cost_bps"]
        turnover = is_m["avg_daily_turnover_pct"]

        # Tagging logic
        tags = []
        if gross_is > 0.2 and net_is <= 0:
            tags.append("**Cost-driven**")
        if gross_is > 0.2 and gross_oos < gross_is * 0.5:
            tags.append("**Signal decay**")
        if gross_is < 0.1:
            tags.append("**No edge**")
        if ic_1d.get("mean_ic", 0) > 0.02 and ic_1d.get("mean_ic", 0) > ic_5d.get("mean_ic", 0) * 2:
            tags.append("**Short-horizon only**")

        print(f"### {name.replace('alpha_', '').replace('_', ' ').title()} {' '.join(tags)}")
        print(f"- IS Gross Sharpe: {gross_is:.3f} | IS Net Sharpe: {net_is:.3f}")
        print(f"- OOS Gross Sharpe: {gross_oos:.3f} | OOS Net Sharpe: {net_oos:.3f}")
        print(f"- IC 1d: {ic_1d.get('mean_ic', 0):.4f} (ICIR: {ic_1d.get('icir', 0):.3f}, NW t: {ic_1d.get('nw_tstat', 0):.2f})")
        print(f"- IC 5d: {ic_5d.get('mean_ic', 0):.4f} (ICIR: {ic_5d.get('icir', 0):.3f}, NW t: {ic_5d.get('nw_tstat', 0):.2f})")
        print(f"- Turnover: {turnover:.2f}% | Breakeven: {breakeven:.1f} bps")
        print()
"""))

    # ============================================================
    # Section 5: Signal Orthogonalization & Combined Portfolio
    # ============================================================
    nb.cells.append(new_markdown_cell("""
## 5. Signal Orthogonalization & Combined Portfolio Performance

### Correlation Matrices
"""))

    nb.cells.append(new_code_cell("""
# Full sample correlation heatmap
corr_full = pd.DataFrame(summary["correlation_matrices"]["full"])
corr_is = pd.DataFrame(summary["correlation_matrices"]["IS"])
corr_oos = pd.DataFrame(summary["correlation_matrices"]["OOS"])

print("**Full Sample Correlation (Net 10 bps)**")
display(corr_full.round(3))

print("**In-Sample Correlation**")
display(corr_is.round(3))

if not corr_oos.empty:
    print("**Out-of-Sample Correlation**")
    display(corr_oos.round(3))

# Alpha_07 vs Alpha_01 specifically
if "alpha_07_quiet_volume_accumulation" in corr_full.index and "alpha_01_vol_conditioned_reversal" in corr_full.columns:
    corr_07_01 = corr_full.loc["alpha_07_quiet_volume_accumulation", "alpha_01_vol_conditioned_reversal"]
    print(f"\\n**Alpha_07 vs Alpha_01 correlation: {corr_07_01:.3f}**")
"""))

    nb.cells.append(new_markdown_cell("""
### Combined Portfolio Performance (Equal vs Inverse-Vol vs Rolling Ridge)
"""))

    nb.cells.append(new_code_cell("""
for blend_name, blend_data in summary["blends"].items():
    is_m = blend_data["is_metrics"]
    oos_m = blend_data.get("oos_metrics", {})
    validated = blend_data.get("validated", False)

    print(f"## {blend_name} {'✓ VALIDATED' if validated else '✗ DIAGNOSTIC'}")
    print(f"- IS Net Sharpe (10bps): {is_m['net_sharpe']:.3f}")
    print(f"- IS Gross Sharpe: {is_m['gross_sharpe']:.3f}")
    print(f"- IS Ann Return: {is_m['ann_return_net']:.2%}")
    print(f"- IS Max DD: {is_m['max_drawdown']:.2%}")
    print(f"- IS Turnover: {is_m['avg_daily_turnover_pct']:.2f}%")
    if oos_m:
        print(f"- OOS Net Sharpe (10bps): {oos_m['net_sharpe']:.3f}")
        print(f"- OOS Gross Sharpe: {oos_m['gross_sharpe']:.3f}")
        print(f"- OOS Ann Return: {oos_m['ann_return_net']:.2%}")
        print(f"- OOS Max DD: {oos_m['max_drawdown']:.2%}")
    print()
"""))

    # ============================================================
    # Section 6: Stress Tests
    # ============================================================
    nb.cells.append(new_markdown_cell("""
## 6. Stress Tests

### Cost Sensitivity
"""))

    nb.cells.append(new_code_cell("""
if "cost_sweep" in summary and summary["cost_sweep"]:
    cost_df = pd.DataFrame(summary["cost_sweep"])
    display(cost_df.round(4))
"""))

    nb.cells.append(new_markdown_cell("""
### Execution Lag Robustness
"""))

    nb.cells.append(new_code_cell("""
if "exec_lag_comparison" in summary and summary["exec_lag_comparison"]:
    lag_df = pd.DataFrame(summary["exec_lag_comparison"])
    display(lag_df.round(4))
"""))

    nb.cells.append(new_markdown_cell("""
### Regime Breakdown
"""))

    nb.cells.append(new_code_cell("""
if "regimes" in summary and summary["regimes"]:
    for regime, data in summary["regimes"].items():
        if "error" not in data:
            print(f"**{regime}** ({data['start']} to {data['end']}, {'IS' if data['in_IS'] else 'OOS'})")
            print(f"- Strategy: {data['ann_return']:.2%} ann, {data['sharpe']:.3f} Sharpe, {data['max_drawdown']:.2%} DD")
            print(f"- Benchmark: {data['benchmark_ann_return']:.2%} ann")
            print()
"""))

    nb.cells.append(new_markdown_cell("""
### Exposure Diagnostics
"""))

    nb.cells.append(new_code_cell("""
if "exposure_diagnostics" in summary and summary["exposure_diagnostics"]:
    exp = summary["exposure_diagnostics"]
    print(f"Beta to NIFTY: {exp['beta_to_benchmark']:.3f}")
    print(f"Avg Abs Net Sector Weight: {exp['avg_abs_net_sector_weight']:.3f}")
    print(f"Avg Gross Exposure: {exp['avg_gross_exposure']:.3f}")
    print("\\nSector Exposures:")
    for sector, val in exp.get("sector_exposure", {}).items():
        print(f"  {sector}: {val:.3f}")
"""))

    # ============================================================
    # Section 7: Embedded Charts
    # ============================================================
    nb.cells.append(new_markdown_cell("""
## 7. Embedded Charts
"""))

    nb.cells.append(new_code_cell("""
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

charts = [
    ("equity_curves.png", "Equity Curves & Drawdown"),
    ("alpha_correlation_heatmap.png", "Alpha Correlation Heatmap"),
    ("ic_decay.png", "IC Decay by Horizon"),
    ("cost_sensitivity.png", "Cost Sensitivity"),
]

for fname, title in charts:
    fpath = ARTIFACTS / fname
    if fpath.exists():
        img = mpimg.imread(fpath)
        plt.figure(figsize=(14, 8))
        plt.imshow(img)
        plt.axis('off')
        plt.title(title, fontsize=14)
        plt.show()
    else:
        print(f"Chart not found: {fname}")
"""))

    # Save notebook
    output_path = root / "notebooks" / "research_report.ipynb"
    with open(output_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"Notebook saved to {output_path}")


if __name__ == "__main__":
    generate_notebook()
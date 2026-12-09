# NSE Cross-Sectional Alpha Research Engine

> **Research Philosophy**: Hypothesis-driven alphas, anti-leakage guarantees, freeze rule, negative results reported honestly.

## Overview

- **Universe**: 110 NSE large/mid-cap tickers across 10 sectors
- **Data**: Yahoo Finance daily OHLCV, 2018-01-01 to 2026-12-07 (pinned)
- **IS Window**: 2018-01-01 to 2022-12-31 (fixed holdout, not walk-forward)
- **OOS Window**: 2023-01-01 to 2026-12-07
- **Cost Assumption**: 10.0 bps **per side** (STT, stamp duty, exchange/SEBI charges, brokerage, slippage)
- **Execution Convention**: MOC at signal price (`exec_lag=1`); `exec_lag=2` reported as robustness
- **Max Weight**: 5.0% per name
- **Min Names**: 30 eligible, 10 per leg
- **Liquidity Filter**: Trailing 20-day median traded value ≥ ₹20 crore
- **Validated Result**: No (diagnostic only)
- **Extra Trials (DSR)**: 0

## Architecture & Pipeline
```
data_loader.py  →  Fetch & clean Yahoo data, cache as Parquet
alphas.py       →  8 formulaic alphas (pure vectorized, no ML)
backtester.py   →  Cross-sectional backtester (water-filling caps, zero lookahead)
validation.py   →  Rank IC, ICIR, Newey-West, Deflated Sharpe Ratio (DSR)
blending.py     →  3 signal-level blends (Equal, Inverse-Vol, Rolling Ridge)
run_research.py →  Orchestrates pipeline, writes JSON + 4 PNG charts
build_notebook.py → Generates executed research_report.ipynb
build_readme.py → Generates this README from JSON
```

## Results

### Per-Alpha Performance (IS vs OOS)

| Alpha | IS Gross Sharpe | IS Net Sharpe (10bps) | OOS Net Sharpe (10bps) | Turnover % | Breakeven bps | Rank IC 1d | ICIR 1d | NW t-stat 1d | IS DSR | Status |
|-------|----------------:|----------------------:|-----------------------:|-----------:|--------------:|-----------:|--------:|-------------:|-------:|--------|
| 01 Vol Conditioned Reversal | 0.637 | -1.571 | -1.868 | 39.58 | 2.9 | 0.0000 | 0.000 | 0.00 | 0.000 | Rejected (IS) |
| 02 Overnight Vs Intraday | 0.942 | -0.756 | -1.012 | 22.78 | 5.5 | 0.0000 | 0.000 | 0.00 | 0.000 | Rejected (IS) |
| 03 Sharpe Momentum | -0.080 | -0.844 | -1.115 | 11.65 | -1.0 | 0.0000 | 0.000 | 0.00 | 0.000 | Rejected (IS) |
| 04 Amihud Illiquidity Reversion | 1.015 | -2.133 | -2.177 | 38.22 | 3.2 | 0.0000 | 0.000 | 0.00 | 0.000 | Rejected (IS) |
| 05 Clv Accumulation | -1.124 | -3.081 | -2.657 | 23.12 | -5.7 | 0.0000 | 0.000 | 0.00 | 0.000 | Rejected (IS) |
| 06 Idiosyncratic Vol Anomaly | 0.032 | -0.642 | -1.749 | 10.38 | 0.5 | 0.0000 | 0.000 | 0.00 | 0.000 | Rejected (IS) |
| 07 Quiet Volume Accumulation | 0.411 | -2.519 | -3.524 | 32.36 | 1.4 | 0.0000 | 0.000 | 0.00 | 0.000 | Rejected (IS) |
| 08 Parkinson Vol Breakout | -0.212 | -2.430 | -3.426 | 27.33 | -1.0 | 0.0000 | 0.000 | 0.00 | 0.000 | Rejected (IS) |

### Combined Portfolio Blends

| Blend | IS Net Sharpe | IS Gross Sharpe | IS Ann Return | IS Max DD | IS Turnover % | OOS Net Sharpe | OOS Ann Return | Validated |
|-------|--------------:|----------------:|--------------:|----------:|--------------:|---------------:|---------------:|-----------|
| Equal_Weight_Blend | -0.741 | 0.581 | -5.15% | -24.78% | 18.24 | -1.782 | -7.77% | No |
| Inverse_Vol_Blend | -0.731 | 0.625 | -5.03% | -24.81% | 18.54 | -1.556 | -6.89% | No |
| Rolling_Ridge_Blend | -1.070 | 0.123 | -8.07% | -33.26% | 17.85 | -1.699 | -8.23% | No |

### Cost Sensitivity (Best Blend)

| Cost (bps) | Net Sharpe | Ann Return | Ann Vol | Max DD | Turnover % | Breakeven bps |
|-----------:|-----------:|-----------:|--------:|-------:|-----------:|--------------:|
| 0 | 0.529 | 3.12% | 5.90% | -12.03% | 17.86 | 3.5 |
| 5 | -0.234 | -1.38% | 5.90% | -26.55% | 17.86 | 3.5 |
| 10 | -0.997 | -5.88% | 5.90% | -43.10% | 17.86 | 3.5 |
| 15 | -1.760 | -10.38% | 5.90% | -60.01% | 17.86 | 3.5 |
| 20 | -2.523 | -14.88% | 5.90% | -72.43% | 17.86 | 3.5 |

### Execution Lag Comparison (Best Blend)

| Exec Lag | Net Sharpe | Ann Return | Ann Vol | Max DD |
|---------:|-----------:|-----------:|--------:|-------:|
| 1 | -0.997 | -5.88% | 5.90% | -43.10% |
| 2 | -1.275 | -7.41% | 5.81% | -48.62% |

### Regime Stress Tests

| Regime | Period | In IS/OOS | Strategy Ann Return | Strategy Sharpe | Strategy Max DD | Benchmark Ann Return |
|--------|--------|-----------|--------------------:|----------------:|----------------:|---------------------:|
| COVID_Crash | 2020-02-01 to 2020-04-30 | IS | 47.83% | 4.209 | -3.30% | 255530021.79% |
| Rate_Hike_Cycle | 2022-01-01 to 2022-12-31 | IS | -6.35% | -1.306 | -8.41% | 434584847.67% |
| Recent_Regime | 2024-01-01 to 2026-12-07 | OOS | -6.47% | -1.434 | -21.85% | 607166525.60% |

### Exposure Diagnostics (Best Blend)

- **Beta to NIFTY 50**: 0.000
- **Avg Absolute Net Sector Weight**: 0.044
- **Avg Gross Exposure**: 0.962

**Sector Exposures**:
- IT: 0.054
- Financials: 0.064
- Auto: 0.041
- Pharma: 0.049
- FMCG: 0.058
- Energy: 0.041
- Metals: 0.041
- CapitalGoods: 0.046
- Telecom: 0.024
- Consumer: 0.020

## Reproducibility
```bash
# Install dependencies
pip install -r requirements.txt

# Run tests
pytest

# Full research run (IS + OOS)
python run_research.py

# IS-only run (development, no OOS leakage)
python run_research.py --is-only

# Execute notebook
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=python3 \
  --ExecutePreprocessor.timeout=600 \
  notebooks/research_report.ipynb
```

## Real-World Indian Market Caveats

1. **Survivorship Bias**: Current index constituents used retrospectively. The full-sample universe filters (missing >15%, minimum 750 trading days) also use full-sample information, introducing minor lookahead.

2. **Short Positions**: In the Indian cash segment, short positions cannot be carried overnight. Shorts require NSE stock futures or SLB (Securities Lending & Borrowing), which introduce: carry costs, roll costs, lot size constraints, borrow availability, and F&O ban periods.

3. **Execution**: MOC/closing-auction execution at the signal price vs. VWAP slippage. Market impact for mid-caps at scale is non-trivial.

4. **Transaction Costs**: STT and charge schedules differ between delivery and F&O and have changed over time. The 10 bps per-side assumption is a rough proxy.

5. **Data Quality**: Yahoo Finance adjustments may not perfectly reflect corporate actions, splits, dividends, or F&O-specific price behavior.
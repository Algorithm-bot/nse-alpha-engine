# NSE Cross-Sectional Alpha Research Engine — Architecture Document

> **Version**: 1.0 (as of 2026-12-09)  
> **Status**: Active Research (Diagnostic Only — No Validated Result)

---

## 1. Executive Summary

The NSE Cross-Sectional Alpha Research Engine is a **hypothesis-driven, anti-leakage quantitative research framework** for Indian equities (NSE). It tests 8 formulaic alpha signals on a 110-stock universe (10 sectors, large/mid-cap) using daily OHLCV from Yahoo Finance (2018–2026, pinned). The pipeline enforces strict in-sample/out-of-sample (IS/OOS) separation, zero-lookahead guarantees, and statistical validation via Deflated Sharpe Ratio (DSR).

**Key Philosophy**: *No ML, no data mining, no multiple-testing p-hacking. Negative results are reported honestly.*

---

## 2. System Architecture

### 2.1 Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         RESEARCH PIPELINE (run_research.py)                │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        ▼                           ▼                           ▼
┌───────────────┐           ┌───────────────┐           ┌───────────────┐
│  data_loader  │──────────▶│   alphas.py   │──────────▶│  backtester   │
│  (fetch/clean)│  OHLCV    │  (8 signals)  │  signals  │  (cross-sec)  │
└───────────────┘           └───────────────┘           └───────┬───────┘
                                                                 │
        ┌────────────────────────────────────────────────────────┼────────┐
        ▼                                                        ▼        ▼
┌───────────────┐                                       ┌────────────┐ ┌─────────┐
│ validation.py │                                       │ blending.py│ │ outputs │
│ (IC, DSR,     │                                       │ (3 blends) │ │ JSON+PNG│
│  exposure)    │                                       └────────────┘ └─────────┘
└───────────────┘
```

### 2.2 Module Responsibilities

| Module | Role | Key Classes/Functions |
|--------|------|----------------------|
| `data_loader.py` | Fetch, clean, cache Yahoo Finance OHLCV; derive returns, traded value; align benchmark | `load_data()`, `fetch_all_data()`, `clean_data()`, `compute_derived_fields()` |
| `alphas.py` | 8 pure-vectorized formulaic alphas; cross-sectional rank/winsorize helpers | `ALPHA_REGISTRY`, `ALPHA_CONFIGS`, `compute_all_alphas()` |
| `backtester.py` | Zero-lookahead cross-sectional backtester; water-filling cap enforcement; exec_lag convention | `CrossSectionalBacktester`, `BacktestConfig`, `BacktestResult` |
| `validation.py` | Rank IC, ICIR, Newey-West t-stat, Deflated Sharpe Ratio, correlation, exposure, regime tests | `compute_all_ic()`, `deflated_sharpe_ratio()`, `compute_dsr_for_alpha()` |
| `blending.py` | 3 signal-level combination methods (Equal, Inverse-Vol, Rolling Ridge) | `EqualWeightBlend`, `InverseVolBlend`, `RollingRidgeBlend`, `run_all_blends()` |
| `run_research.py` | Orchestrates pipeline; alpha selection gates; generates JSON + 4 PNG charts | `run_pipeline()`, `generate_charts()` |
| `config.py` | All constants, thresholds, paths, IS/OOS dates, regime definitions | — |

---

## 3. Data Flow

### 3.1 Universe Definition
- **Source**: `config/universe.yaml` — 10 sectors × ~11 tickers each = 110 tickers
- **Sectors**: IT, Financials, Auto, Pharma, FMCG, Energy, Metals, CapitalGoods, Telecom, Consumer
- **Benchmark**: NIFTY 50 (`^NSEI` on Yahoo Finance)

### 3.2 Data Fetching & Cleaning (`data_loader.py`)

| Step | Operation | Rationale |
|------|-----------|-----------|
| 1. Chunked download | 25 tickers per batch, 3 retries with exponential backoff | Yahoo rate limits |
| 2. Zero/negative prices → NaN | `price ≤ 0` → NaN | Data quality |
| 3. Zero volume → NaN | Never forward-filled | Illiquid = untradable |
| 4. Flag |ret₁| > 30% | Suspected bad ticks (corporate action errors) |
| 5. Drop low-coverage dates | Keep only dates with ≥80% tickers having close | Cross-sectional reliability |
| 6. Forward-fill prices | Max 2 consecutive days (limit=2) | Handle holidays/weekends |
| 7. Drop tickers | >15% missing history OR <750 valid trading days | Survivorship & data depth |
| 8. Minimum universe | ≥80 tickers required after cleaning | Portfolio diversification |

**⚠️ Known Biases**:
- **Survivorship bias**: Current index constituents used retrospectively
- **Universe-selection lookahead**: The >15% missing and 750-day filters use full-sample information (minor)
- **Yahoo adjustments**: May not perfectly reflect splits, dividends, F&O behavior

### 3.3 Derived Fields
```python
returns_cc   = close.pct_change()           # Close-to-close
returns_oc   = close / open - 1             # Open-to-close (intraday)
traded_value = close * volume               # INR (used for liquidity filter)
```

### 3.4 IS/OOS Split (Fixed Holdout)
| Window | Period | Purpose |
|--------|--------|---------|
| **IS** | 2018-01-01 → 2022-12-31 | Alpha selection, parameter tuning, DSR calibration |
| **OOS** | 2023-01-01 → DATA_END_DATE (pinned) | Final validation, never used for selection |

**Not walk-forward** — single fixed split by design.

---

## 4. Alpha Signals (alphas.py)

All signals are **cross-sectional**, **vectorized**, **no ML**, **no shift(-k)**. Each outputs a `DataFrame[dates × tickers]` of raw signals.

| Alpha | Formula | Economic Rationale | Pre-Transform |
|-------|---------|-------------------|---------------|
| **α01** Vol-Conditioned Reversal | `-ret₅ × rel_vol₂₀` | High-vol sell-offs/rallies mean-revert as order flow normalizes | none |
| **α02** Overnight vs Intraday | `Σ₁₀(overnight) - Σ₁₀(intraday)` | Overnight = informed flow; Intraday = noise-driven reversals | none |
| **α03** Sharpe Momentum | `(ret₆₀/vol₆₀).shift(5)` | Risk-adjusted medium-term trends persist; 5-day skip avoids ST reversal | none |
| **α04** Amihud Illiquidity Reversion | `MA₂₀(|ret|/dollar_vol) × (-ret₃)` | Sharp moves in illiquid names embed liquidity premium (heavy-tailed → rank) | **rank** |
| **α05** CLV Accumulation | `MA₁₀(CLV × rel_vol₂₀)` | Persistent closes near highs on volume → institutional accumulation | none |
| **α06** Idiosyncratic Vol Anomaly | `-rolling_std(ret₁ - β×mkt_ret, 20)` | Low idio-vol stocks outperform lottery-demand names | none |
| **α07** Quiet Volume Accumulation | `rank(rel_vol₁₀) - rank(|ret₁₀|)` | High relative volume WITHOUT price move → stealth accumulation | none |
| **α08** Parkinson Vol Breakout | `(PV₅/PV₃₀) × sign(ret₁₀)` | Range expansion out of compression aligned with trend | none |

**Helper Definitions**:
- `rel_vol_w = volume / rolling_mean(volume, w)` (zero volume → NaN)
- `parkinson_vol_w = sqrt( rolling_mean(ln(high/low)², w) / (4·ln2) )`
- `βᵢ = rolling 60-day OLS cov(retᵢ, mkt_ret) / var(mkt_ret)`
- `mkt_ret = equal-weighted cross-sectional mean of ret₁`
- `cross_sectional_rank = percentile rank per date over non-NaN names`

---

## 5. Cross-Sectional Backtester (backtester.py)

### 5.1 Execution Timing Convention

| `exec_lag` | Signal Formation | Execution | Return Attribution |
|------------|-----------------|-----------|-------------------|
| **1 (default)** | Close of day *t* | MOC at day-*t* close | Held on *t+1*, earns `ret_cc[t+1]` |
| **2 (robustness)** | Close of day *t* | MOC at day-*t+1* close | Held on *t+2*, earns `ret_cc[t+2]` |

**Zero-lookahead guarantee**: Weights at *t* use only data through close of *t*.

### 5.2 Portfolio Construction (Per-Day)

```
Raw Signal (per date cross-section)
        │
        ▼
┌───────────────────┐
│ Pre-Transform     │  "none" or "rank" (percentile)
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ Winsorize (1,99)  │  Cross-sectional percentile clip
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ Demean            │  signal - mean(signal) → zero net exposure
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ Split Legs        │  Long: signal>0 → normalize to +0.5
│                   │  Short: signal<0 → normalize to -0.5
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ Water-Fill Cap    │  Iterative: clip >5%, freeze, redistribute
│ (max_weight=5%)   │  excess to unfrozen names proportionally
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ Tradable Universe │  Signal finite ∧ Close finite ∧
│ Filter            │  trailing-20-day median traded_value ≥ ₹20 Cr
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ Min Names Check   │  ≥30 eligible, ≥10 per leg (ceil(0.5/0.05))
└─────────┬─────────┘
          ▼
    Target Weights (held = weights.shift(exec_lag))
```

### 5.3 Returns & Costs

| Metric | Formula |
|--------|---------|
| **Gross Daily Return** | `r_gross[t] = Σᵢ heldᵢ[t] × ret_ccᵢ[t]` |
| **L1 Turnover** | `L1[t] = Σᵢ \|heldᵢ[t] - heldᵢ[t-1]\|` |
| **One-Way Turnover** | `TO[t] = 0.5 × L1[t]` |
| **Transaction Cost** | `cost[t] = (cost_bps/10000) × L1[t]` |
| **Net Daily Return** | `r_net[t] = r_gross[t] - cost[t]` |
| **Short Borrow** (optional) | `borrow = (short_bps/10000/252) × Σᵢ max(-heldᵢ[t], 0)` |

**Default**: `cost_bps = 10` per side (STT, stamp duty, exchange/SEBI, brokerage, slippage).

---

## 6. Statistical Validation (validation.py)

### 6.1 Information Coefficient (IC) Analysis

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **Rank IC (horizon h)** | `ρₜ = Spearman(signalₜ, forward_retₜ₊ₕ)` | Daily cross-sectional rank correlation |
| **ICIR** | `mean(IC) / std(IC)` | Information Ratio of the signal |
| **Newey-West t-stat** | `t_NW = α̂ / SE_HAC(α̂)` | HAC standard errors, `lags = h-1` |
| **Forward Return** | `fwd_retₕ = close[t+h] / close[t] - 1` | *Note: uses `shift(-h)` — only for IC analysis, not backtesting* |

**Horizons tested**: 1, 2, 5, 10 days. Minimum 30 names per date.

### 6.2 Deflated Sharpe Ratio (DSR) — Bailey & López de Prado (2014)

**Purpose**: Adjust Sharpe Ratio for multiple testing (8 alphas + any extra trials during development).

**Inputs**:
- `sr_list`: Daily Sharpe ratios (non-annualized) for all *M* trials
- `skew`, `kurt`: Sample skewness & raw kurtosis (Pearson, not excess) of selected strategy
- `T`: Number of observations (days in IS window)
- `N_eff`: Effective number of independent trials

**Formula**:
```
V       = var(sr_list, ddof=1)                          # Variance across trials
g       = 0.5772156649                                  # Euler-Mascheroni constant
z₁      = Φ⁻¹(1 - 1/N_eff)
z₂      = Φ⁻¹(1 - 1/(N_eff·e))
SR₀     = √V · [(1-g)·z₁ + g·z₂]                        # Expected max SR under null
denom   = √[1 - skew·SR + (kurt-1)/4 · SR²]             # Non-normality correction
z       = (SR - SR₀) · √(T-1) / denom
DSR     = Φ(z)                                          # Probability SR > SR₀
```

**Effective Trials**:
```
ρ̄ = mean pairwise correlation of net returns (upper triangle)
N_eff = ρ̄ + (1 - ρ̄) · M
M = DSR_BASE_TRIALS + extra_trials  (default: 8 + 0)
N_eff ≥ DSR_MIN_EFFECTIVE_TRIALS (default: 2)
```

**Output**: DSR ∈ [0, 1]. DSR > 0.85 required for selection (configurable).

### 6.3 Alpha Selection Gates (IS Only)

| Gate | Threshold | Config Constant |
|------|-----------|-----------------|
| **Net Sharpe** | > 0.40 | `IS_NET_SHARPE_GATE` |
| **DSR** | > 0.85 | `IS_DSR_GATE` |

**Greedy Selection** (after passing both gates):
1. Sort by IS Net Sharpe descending
2. Add to portfolio if `|corr| < 0.45` with all already-selected
3. Stop at 4 alphas max (`MAX_SELECTED_ALPHAS`)

### 6.4 Correlation Matrices
- **Full sample**: All available dates
- **IS**: Up to 2022-12-31
- **OOS**: From 2023-01-01
- Computed on **net returns** (10 bps)

### 6.5 Exposure Diagnostics
| Metric | Formula |
|--------|---------|
| **Beta to NIFTY 50** | `cov(portfolio, bench) / var(bench)` |
| **Avg Abs Net Sector Weight** | `mean_t(|Σᵢ∈sector wᵢ[t]|)` |
| **Avg Gross Exposure** | `mean_t(Σᵢ |wᵢ[t]|)` |

### 6.6 Regime Stress Tests
Pre-defined periods evaluated on best blend:
- **COVID_Crash**: 2020-02-01 → 2020-04-30 (IS)
- **Rate_Hike_Cycle**: 2022-01-01 → 2022-12-31 (IS)
- **Recent_Regime**: 2024-01-01 → DATA_END_DATE (OOS)

---

## 7. Alpha Blending (blending.py)

All blends operate on **prepared signals** (z-scored, winsorized ±3, rank-transformed where configured), not return streams.

### 7.1 Equal Weight Blend
```
w_k = 1/K  for all k=1..K
```

### 7.2 Inverse Volatility Blend
```
vol_k[t] = trailing 60-day std of standalone net returns (lagged 1 extra day)
w_k[t] ∝ 1 / vol_k[t-1]
Normalized: Σ w_k[t] = 1  each day
```
*Logic: Down-weight noisier alphas dynamically.*

### 7.3 Rolling Ridge Blend (Britten-Jones Style)
**Optimization** (monthly rebalance, 252-day lookback):
```
min_w  ‖1 - R w‖² + λ‖w‖²   s.t. w ≥ 0
```
Where:
- `R` = trailing 252 days of **standalone net returns**, each scaled by its std
- `1` = vector of ones (Britten-Jones target: max Sharpe portfolio)
- `λ` ∈ {0.1, 1.0, 10.0} selected on IS data
- `Ridge(alpha=λ, positive=True, fit_intercept=False)`

**Rebalance**: Month-end (frequency `'M'`), weights forward-filled daily.

---

## 8. Performance Metrics (backtester.py)

### 8.1 Annualization
```
TRADING_DAYS_PER_YEAR = 252
SQRT_252 = √252 ≈ 15.8745

ann_return = mean(daily_ret) × 252
ann_vol    = std(daily_ret, ddof=1) × √252
sharpe     = ann_return / ann_vol
```

### 8.2 Drawdown & CAGR
```
equity[t]      = ∏(1 + r_net[1:t])
running_max[t] = max(equity[1:t])
drawdown[t]    = (equity[t] - running_max[t]) / running_max[t]
max_DD         = min(drawdown)

n_years        = n_days / 252
CAGR           = equity[-1]^(1/n_years) - 1
Calmar         = CAGR / |max_DD|
```

### 8.3 Breakeven Cost
```
breakeven_bps = mean(r_gross) / mean(L1) × 10000
```
*The transaction cost (bps per side) at which net Sharpe = 0.*

### 8.4 Cost Sensitivity & Exec Lag
Swept automatically on best blend:
- Costs: 0, 5, 10, 15, 20 bps
- Exec lag: 1 vs 2

---

## 9. Outputs & Artifacts

### 9.1 JSON: `artifacts/data/summary_metrics.json`
Complete reproducible record including:
- Per-alpha metrics (IS/OOS, IC, DSR, calendar years)
- Blend metrics (IS/OOS, validated flag)
- Correlation matrices (full/IS/OOS)
- Cost sweep table
- Exec lag comparison
- Regime breakdown
- Exposure diagnostics
- Metadata (thresholds, tickers, versions, timestamps)

### 9.2 Charts (PNG, 150 DPI)
| Chart | Description |
|-------|-------------|
| `equity_curves.png` | Gross, Net(10bps), Net(20bps), NIFTY 50 + underwater drawdown |
| `alpha_correlation_heatmap.png` | Full-sample correlation of net returns (8 alphas) |
| `ic_decay.png` | Mean Rank IC vs horizon (1,2,5,10d) for IS & OOS |
| `cost_sensitivity.png` | Net Sharpe & Ann Return vs cost (0–20 bps) |

### 9.3 Notebook
`notebooks/research_report.ipynb` — Executed via `build_notebook.py` for interactive exploration.

---

## 10. Real-World Indian Market Caveats

| Issue | Impact | Mitigation in Engine |
|-------|--------|---------------------|
| **Survivorship bias** | Overstates returns | Acknowledged; cannot fix without delisted data |
| **No overnight shorts (cash)** | Short leg unrealistic | Requires F&O/SLB: carry costs, roll, lot sizes, bans |
| **MOC execution** | Assumes closing auction fill | VWAP slippage & market impact not modeled |
| **Transaction costs** | STT/charges differ delivery vs F&O; changed over time | 10 bps/side rough proxy; cost sweep shows sensitivity |
| **Yahoo data quality** | Corporate actions, F&O behavior may be off | Flag |ret|>30%; forward-fill ≤2 days |

---

## 11. Reproducibility & Configuration

### 11.1 Key Config Constants (`config.py`)

```python
# Universe & Data
DATA_START_DATE = "2018-01-01"
IS_END_DATE = "2022-12-31"
OOS_START_DATE = "2023-01-01"
MIN_LIQUIDITY_INR = 2e8        # ₹20 Cr trailing 20-day median
MAX_MISSING_HISTORY_PCT = 0.15
MIN_TRADING_DAYS = 750
MIN_UNIVERSE_SIZE = 80

# Backtester
DEFAULT_COST_BPS = 10.0
DEFAULT_MAX_WEIGHT = 0.05
DEFAULT_MIN_NAMES = 30
DEFAULT_EXEC_LAG = 1

# Selection Gates
IS_NET_SHARPE_GATE = 0.40
IS_DSR_GATE = 0.85
MAX_SELECTED_ALPHAS = 4
MAX_PAIRWISE_CORR = 0.45

# DSR
DSR_BASE_TRIALS = 8
DSR_MIN_EFFECTIVE_TRIALS = 2
EXTRA_TRIALS = 0  # dev only
```

### 11.2 Running the Pipeline
```bash
# Full run (IS + OOS)
python run_research.py

# IS-only (development, no OOS leakage)
python run_research.py --is-only

# Refetch data
python run_research.py --refresh

# With extra DSR trials (dev only)
python run_research.py --extra-trials 5
```

### 11.3 Tests
```bash
pytest                    # All tests
pytest -k no_lookahead    # Anti-leakage verification
pytest -k validation      # DSR, IC, correlation tests
```

---

## 12. Mathematical Appendix

### 12.1 Parkinson Volatility
```
PV_w = √[ (1/w) Σₜ₌₁ʷ ln(highₜ/lowₜ)² / (4·ln2) ]
```
*More efficient than close-to-close vol; uses high-low range.*

### 12.2 Rolling OLS Beta
```
βᵢ[t] = cov₆₀(retᵢ, mkt_ret) / var₆₀(mkt_ret)
       = [E₆₀(retᵢ·mkt_ret) - E₆₀(retᵢ)E₆₀(mkt_ret)] / [E₆₀(mkt_ret²) - E₆₀(mkt_ret)²]
```
*Computed per-stock via rolling cov/var (vectorized apply).*

### 12.3 Water-Filling Cap Algorithm
```
Input: leg weights (sum = 0.5), cap = 0.05
Repeat:
  1. Find unfrozen names with |wᵢ| > cap
  2. Clip them to ±cap, mark frozen
  3. excess = target_sum - current_sum
  4. Redistribute excess ∝ unfrozen weights
Until no excess names or all frozen
```

### 12.4 Newey-West HAC Variance
For regression `y = α + ε` (IC series):
```
Var_HAC(α̂) = (X'X)⁻¹ [ Σₜ xₜxₜ'εₜ² + Σₗ₌₁ᴸ wₗ Σₜ₌ₗ₊₁ᵀ (xₜxₜ₋ₗ' + xₜ₋ₗxₜ')εₜεₜ₋ₗ ] (X'X)⁻¹
wₗ = 1 - l/(L+1)  (Bartlett kernel)
L = h-1  (lags = horizon - 1)
```
*Implemented via `statsmodels.OLS(..., cov_type="HAC", cov_kwds={"maxlags": L})`.*

### 12.5 Britten-Jones Ridge Objective
```
min_w  ‖1 - R w‖² + λ‖w‖²   s.t. w ≥ 0
R = [r₁/σ₁, r₂/σ₂, ..., r_K/σ_K]  (T×K matrix of scaled returns)
```
*Solution: `Ridge(alpha=λ, positive=True).fit(R, ones).coef_` then normalize to sum=1.*

---

## 13. Version History & Change Log

| Date | Version | Changes |
|------|---------|---------|
| 2026-12-08 | 1.0 | Initial architecture; 8 alphas, 3 blends, DSR validation |
| 2026-12-09 | 1.0 | Documentation update (this file) |

---

## 14. Future Work (If Validated)

1. **Walk-forward IS/OOS** — replace fixed split with expanding/rolling windows
2. **F&O integration** — model short-leg realistic costs (carry, roll, lot sizes, bans)
3. **Market impact model** — square-root or linear impact for mid-cap scale
4. **Alternative data** — order flow, holdings, alternative signals
5. **Live paper trading** — out-of-sample monitoring before capital allocation

---

*End of Architecture Document*
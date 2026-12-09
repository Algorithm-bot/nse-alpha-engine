"""Paths, dates, constants, and thresholds for the NSE alpha engine."""
from pathlib import Path
from datetime import date, datetime
import json

# Project root
ROOT = Path(__file__).resolve().parents[1]

# Data directories
CONFIG_DIR = ROOT / "config"
ARTIFACTS_DIR = ROOT / "artifacts"
DATA_DIR = ARTIFACTS_DIR / "data"
META_FILE = DATA_DIR / "meta.json"

# Universe config
UNIVERSE_FILE = CONFIG_DIR / "universe.yaml"
BENCHMARK_TICKER = "^NSEI"

# Date constants
DATA_START_DATE = "2018-01-01"
# DATA_END_DATE is pinned at first fetch and stored in meta.json
# Default fallback if no cache exists
DEFAULT_DATA_END_DATE = date.today().isoformat()

# IS/OOS split
IS_END_DATE = "2022-12-31"
OOS_START_DATE = "2023-01-01"

# Data fetching
FETCH_CHUNK_SIZE = 25
FETCH_MAX_RETRIES = 3
FETCH_BACKOFF_BASE = 2.0  # seconds

# Cleaning thresholds
MAX_DAILY_RETURN_PCT = 0.30  # flag |ret_1d| > 30%
MIN_TICKER_CLOSE_PCT = 0.80  # keep dates with >= 80% tickers having close
MAX_FFILL_DAYS = 2  # forward-fill prices for at most 2 consecutive days
MAX_MISSING_HISTORY_PCT = 0.15  # drop tickers with >15% missing
MIN_TRADING_DAYS = 750  # minimum valid trading days per ticker
MIN_UNIVERSE_SIZE = 80  # minimum tickers required after filtering

# Liquidity
MIN_LIQUIDITY_INR = 2e8  # ₹20 crore trailing-20-day median traded value

# Backtester defaults
DEFAULT_COST_BPS = 10.0
DEFAULT_MAX_WEIGHT = 0.05
DEFAULT_WINSORIZE_PCT = (1, 99)
DEFAULT_MIN_NAMES = 30
DEFAULT_PRE_TRANSFORM = "none"
DEFAULT_EXEC_LAG = 1
DEFAULT_SHORT_BORROW_BPS_ANNUAL = 0.0

# Cost sweep
COST_SWEEP_BPS = [0, 5, 10, 15, 20]

# Alpha parameters
ALPHA_WARMUP_DAYS = 60  # longest window used (60-day for beta, vol, etc.)
RIDGE_LOOKBACK = 252  # days for rolling ridge
RIDGE_LAMBDA_CANDIDATES = [0.1, 1.0, 10.0]
RIDGE_REBALANCE_FREQ = "M"  # month-end

# Validation
IC_HORIZONS = [1, 2, 5, 10]
MIN_NAMES_FOR_IC = 30
DSR_BASE_TRIALS = 8  # number of alphas
DSR_MIN_EFFECTIVE_TRIALS = 2
IS_NET_SHARPE_GATE = 0.40
IS_DSR_GATE = 0.85
MAX_SELECTED_ALPHAS = 4
MAX_PAIRWISE_CORR = 0.45

# Regime definitions
REGIMES = {
    "COVID_Crash": ("2020-02-01", "2020-04-30"),
    "Rate_Hike_Cycle": ("2022-01-01", "2022-12-31"),
    "Recent_Regime": ("2024-01-01", None),  # None means up to DATA_END_DATE
}

# Annualization
TRADING_DAYS_PER_YEAR = 252
SQRT_252 = TRADING_DAYS_PER_YEAR ** 0.5

# Numerical tolerances
WEIGHT_TOL = 1e-10
GROSS_TOL = 1e-10
CAP_TOL = 1e-10

# Chart settings
CHART_DPI = 150
CHART_FIGSIZE = (12, 8)


def load_meta() -> dict:
    """Load metadata from cache."""
    if META_FILE.exists():
        with open(META_FILE, "r") as f:
            return json.load(f)
    return {}


def save_meta(meta: dict) -> None:
    """Save metadata to cache."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(META_FILE, "w") as f:
        json.dump(meta, f, indent=2, default=str)


def get_data_end_date() -> str:
    """Get the pinned data end date from cache, or default."""
    meta = load_meta()
    return meta.get("data_end_date", DEFAULT_DATA_END_DATE)


def set_data_end_date(end_date: str) -> None:
    """Set the pinned data end date in cache."""
    meta = load_meta()
    meta["data_end_date"] = end_date
    save_meta(meta)
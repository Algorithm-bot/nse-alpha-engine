"""Seeded synthetic OHLCV generator for testing (no network)."""
import numpy as np
import pandas as pd
from typing import Dict


def generate_synthetic_ohlcv(
    n_tickers: int = 60,
    n_days: int = 400,
    seed: int = 42,
    start_date: str = "2018-01-01",
) -> Dict[str, pd.DataFrame]:
    """
    Generate plausible synthetic OHLCV data for testing.

    Ensures low <= open, close <= high, positive volumes.
    Returns dict with keys: open, high, low, close, volume.
    Each is a DataFrame with DatetimeIndex (business days) and ticker columns.
    """
    np.random.seed(seed)

    # Generate business day dates
    dates = pd.bdate_range(start=start_date, periods=n_days)
    tickers = [f"TICK{i:03d}" for i in range(n_tickers)]

    # Base returns with slight positive drift and cross-sectional structure
    # Factor model: market factor + idiosyncratic
    market_returns = np.random.normal(0.0002, 0.01, n_days)  # ~5% annual drift, 16% vol
    beta = np.random.uniform(0.5, 1.5, n_tickers)
    idio_returns = np.random.normal(0, 0.015, (n_days, n_tickers))
    returns = market_returns[:, np.newaxis] * beta + idio_returns

    # Build close prices from returns
    close_0 = np.random.uniform(50, 500, n_tickers)
    close = np.zeros((n_days, n_tickers))
    close[0] = close_0
    for t in range(1, n_days):
        close[t] = close[t - 1] * (1 + returns[t])

    # Generate intraday: open, high, low around close
    # Open near previous close with gap
    gap = np.random.normal(0, 0.005, (n_days, n_tickers))
    open_ = np.zeros((n_days, n_tickers))
    open_[0] = close_0 * (1 + gap[0])
    for t in range(1, n_days):
        open_[t] = close[t - 1] * (1 + gap[t])

    # Intraday range
    intraday_vol = np.abs(np.random.normal(0, 0.01, (n_days, n_tickers)))
    high = np.maximum(open_, close) * (1 + intraday_vol)
    low = np.minimum(open_, close) * (1 - intraday_vol)

    # Ensure low <= open, close <= high
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))

    # Volume: log-normal with cross-sectional variation
    base_vol = np.random.lognormal(15, 0.5, n_tickers)  # ~3M shares median
    volume = np.random.lognormal(np.log(base_vol), 0.3, (n_days, n_tickers))
    volume = volume.astype(float)

    # Create DataFrames
    dfs = {}
    for name, arr in [
        ("open", open_),
        ("high", high),
        ("low", low),
        ("close", close),
        ("volume", volume),
    ]:
        dfs[name] = pd.DataFrame(arr, index=dates, columns=tickers)
        dfs[name].index.name = "Date"

    return dfs


def mutate_data_at_split(
    data: Dict[str, pd.DataFrame],
    split_idx: int,
    factor: float = 1.5,
    noise_std: float = 0.01,
) -> Dict[str, pd.DataFrame]:
    """
    Mutate data at and after split_idx to test lookahead.
    Returns a deep copy with mutations applied.
    """
    mutated = {}
    for key, df in data.items():
        mutated[key] = df.copy()
        if key == "volume":
            mutated[key].iloc[split_idx:] = mutated[key].iloc[split_idx:] * factor
        else:
            mutated[key].iloc[split_idx:] = mutated[key].iloc[split_idx:] * factor + np.random.normal(0, noise_std, mutated[key].iloc[split_idx:].shape)
    return mutated
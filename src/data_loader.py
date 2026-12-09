"""
Data loader for NSE equity data from Yahoo Finance.

Survivorship bias: Current index constituents are used retrospectively.
The >15% missing and minimum-history filters use full-sample information,
introducing minor universe-selection lookahead.
Volume and adjustment caveats from yfinance apply (may not reflect
corporate actions perfectly, STT/charge schedules differ delivery vs F&O).
"""
import json
import time
import warnings
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import yfinance as yf
import yaml

from src.config import (
    UNIVERSE_FILE,
    DATA_DIR,
    META_FILE,
    BENCHMARK_TICKER,
    DATA_START_DATE,
    FETCH_CHUNK_SIZE,
    FETCH_MAX_RETRIES,
    FETCH_BACKOFF_BASE,
    MAX_DAILY_RETURN_PCT,
    MIN_TICKER_CLOSE_PCT,
    MAX_FFILL_DAYS,
    MAX_MISSING_HISTORY_PCT,
    MIN_TRADING_DAYS,
    MIN_UNIVERSE_SIZE,
    MIN_LIQUIDITY_INR,
    get_data_end_date,
    set_data_end_date,
    save_meta,
    load_meta,
)

warnings.filterwarnings("ignore", category=FutureWarning)


def load_universe() -> Tuple[List[str], Dict[str, str]]:
    """Load tickers and sector map from universe.yaml."""
    with open(UNIVERSE_FILE, "r") as f:
        sector_map_raw = yaml.safe_load(f)

    tickers = []
    sector_map = {}
    for sector, symbols in sector_map_raw.items():
        for sym in symbols:
            tickers.append(sym)
            sector_map[sym] = sector
    return tickers, sector_map


def _to_yf_ticker(ticker: str) -> str:
    """Convert NSE ticker to Yahoo Finance format (add .NS suffix)."""
    return f"{ticker}.NS"


def _from_yf_ticker(ticker: str) -> str:
    """Convert Yahoo Finance ticker back to NSE format (remove .NS suffix)."""
    return ticker.replace(".NS", "")


def fetch_chunk(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """Fetch OHLCV for a chunk of tickers with retries."""
    # Convert to Yahoo Finance format
    yf_tickers = [_to_yf_ticker(t) for t in tickers]
    last_err = None
    for attempt in range(FETCH_MAX_RETRIES):
        try:
            df = yf.download(
                yf_tickers,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
                group_by="ticker",
                threads=True,
            )
            return df
        except Exception as e:
            last_err = e
            if attempt < FETCH_MAX_RETRIES - 1:
                time.sleep(FETCH_BACKOFF_BASE * (attempt + 1))
    raise last_err


def fetch_all_data(
    tickers: List[str],
    start: str,
    end: str,
    benchmark: str = BENCHMARK_TICKER,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, List[str], List[Tuple[str, str]]]:
    """
    Fetch OHLCV for all tickers in chunks.
    Returns (dict of field->DataFrame, benchmark DataFrame, kept_tickers, dropped_tickers).
    """
    all_fields = ["Open", "High", "Low", "Close", "Volume"]
    field_dfs = {f: [] for f in all_fields}
    kept_tickers = []
    dropped_tickers = []

    for i in range(0, len(tickers), FETCH_CHUNK_SIZE):
        chunk = tickers[i : i + FETCH_CHUNK_SIZE]
        print(f"Fetching chunk {i//FETCH_CHUNK_SIZE + 1}: {chunk}")
        try:
            df = fetch_chunk(chunk, start, end)
            if df.empty:
                dropped_tickers.extend([(t, "empty download") for t in chunk])
                continue

            # Handle MultiIndex columns (ticker, field) - ticker will be in YF format (.NS)
            if isinstance(df.columns, pd.MultiIndex):
                for ticker in chunk:
                    yf_ticker = _to_yf_ticker(ticker)
                    if yf_ticker not in df.columns.get_level_values(0):
                        dropped_tickers.append((ticker, "missing in download"))
                        continue
                    ticker_df = df[yf_ticker].copy()
                    if ticker_df.isna().all().all():
                        dropped_tickers.append((ticker, "all NaN"))
                        continue
                    for field in all_fields:
                        if field in ticker_df.columns:
                            field_dfs[field].append(ticker_df[field].rename(ticker))
                        else:
                            # Create NaN series if field missing
                            field_dfs[field].append(pd.Series(np.nan, index=ticker_df.index, name=ticker))
                    kept_tickers.append(ticker)
            else:
                # Single ticker case
                ticker = chunk[0]
                yf_ticker = _to_yf_ticker(ticker)
                for field in all_fields:
                    if field in df.columns:
                        field_dfs[field].append(df[field].rename(ticker))
                    else:
                        field_dfs[field].append(pd.Series(np.nan, index=df.index, name=ticker))
                kept_tickers.append(ticker)
        except Exception as e:
            dropped_tickers.extend([(t, f"exception: {e}") for t in chunk])

    # Concatenate fields
    result = {}
    for field in all_fields:
        if field_dfs[field]:
            result[field.lower()] = pd.concat(field_dfs[field], axis=1)
        else:
            result[field.lower()] = pd.DataFrame()

    # Fetch benchmark (NIFTY 50 = ^NSEI on Yahoo Finance)
    try:
        bench_df = yf.download(
            "^NSEI",
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
        )
        if not bench_df.empty:
            bench_df = bench_df[["Close"]].rename(columns={"Close": "benchmark"})
        else:
            bench_df = pd.DataFrame()
    except Exception:
        bench_df = pd.DataFrame()

    return result, bench_df, kept_tickers, dropped_tickers


def clean_data(
    ohlcv: Dict[str, pd.DataFrame],
    kept_tickers: List[str],
    dropped_tickers: List[Tuple[str, str]],
) -> Tuple[Dict[str, pd.DataFrame], List[Tuple[str, str]], Dict]:
    """
    Apply cleaning rules to OHLCV data.
    Returns cleaned data, updated dropped_tickers, and cleaning_log.
    """
    close = ohlcv["close"].copy()
    volume = ohlcv["volume"].copy()
    open_ = ohlcv["open"].copy()
    high = ohlcv["high"].copy()
    low = ohlcv["low"].copy()

    cleaning_log = {
        "zero_negative_price": [],
        "zero_volume": [],
        "flagged_large_returns": [],
        "dates_dropped_low_coverage": [],
        "forward_filled": [],
        "tickers_dropped_missing": [],
        "tickers_dropped_short_history": [],
    }

    # 1. Zero or negative prices -> NaN
    for field_name, df in [("open", open_), ("high", high), ("low", low), ("close", close)]:
        mask = df <= 0
        if mask.any().any():
            bad = mask.stack()
            bad = bad[bad].index.tolist()
            cleaning_log["zero_negative_price"].extend([f"{d.date()}:{t}" for d, t in bad])
            df[mask] = np.nan

    # 2. Zero volume -> NaN (never forward-filled)
    mask = volume <= 0
    if mask.any().any():
        bad = mask.stack()
        bad = bad[bad].index.tolist()
        cleaning_log["zero_volume"].extend([f"{d.date()}:{t}" for d, t in bad])
        volume[mask] = np.nan

    # 3. Flag |ret_1d| > 30% as suspected bad ticks
    ret_1d = close.pct_change(fill_method=None)
    flagged = ret_1d.abs() > MAX_DAILY_RETURN_PCT
    if flagged.any().any():
        bad = flagged.stack()
        bad = bad[bad].index.tolist()
        cleaning_log["flagged_large_returns"].extend([f"{d.date()}:{t}={ret_1d.loc[d, t]:.4f}" for d, t in bad])

    # 4. Keep only dates with >= 80% tickers having close
    close_pct = close.notna().mean(axis=1)
    good_dates = close_pct >= MIN_TICKER_CLOSE_PCT
    dropped_dates = close_pct[~good_dates].index.tolist()
    cleaning_log["dates_dropped_low_coverage"] = [d.date().isoformat() for d in dropped_dates]

    for df in [open_, high, low, close, volume]:
        df.drop(index=dropped_dates, inplace=True)

    ret_1d = ret_1d.loc[good_dates]

    # 5. Forward-fill prices for at most 2 consecutive days
    for field_name, df in [("open", open_), ("high", high), ("low", low), ("close", close)]:
        # Only forward-fill where we have at most 2 consecutive NaNs
        # Use limit parameter
        filled = df.ffill(limit=MAX_FFILL_DAYS)
        n_filled = filled.notna().sum().sum() - df.notna().sum().sum()
        if n_filled > 0:
            cleaning_log["forward_filled"].append(f"{field_name}: {int(n_filled)} values")
        df.update(filled)

    # 6. Drop tickers with >15% missing history or < 750 valid days
    for ticker in list(close.columns):
        valid_pct = close[ticker].notna().mean()
        valid_days = close[ticker].notna().sum()
        if valid_pct < (1 - MAX_MISSING_HISTORY_PCT):
            cleaning_log["tickers_dropped_missing"].append(f"{ticker}: {valid_pct:.2%} valid")
            dropped_tickers.append((ticker, f"missing >{MAX_MISSING_HISTORY_PCT:.0%}"))
            for df in [open_, high, low, close, volume]:
                df.drop(columns=[ticker], inplace=True, errors="ignore")
        elif valid_days < MIN_TRADING_DAYS:
            cleaning_log["tickers_dropped_short_history"].append(f"{ticker}: {valid_days} days")
            dropped_tickers.append((ticker, f"<{MIN_TRADING_DAYS} trading days"))
            for df in [open_, high, low, close, volume]:
                df.drop(columns=[ticker], inplace=True, errors="ignore")

    # Update kept_tickers
    kept_tickers = [t for t in kept_tickers if t in close.columns]

    cleaned = {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }

    return cleaned, dropped_tickers, cleaning_log


def compute_derived_fields(ohlcv: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Compute returns_cc, returns_oc, traded_value."""
    close = ohlcv["close"]
    open_ = ohlcv["open"]
    volume = ohlcv["volume"]

    returns_cc = close.pct_change(fill_method=None)
    returns_oc = close / open_ - 1
    traded_value = close * volume  # INR

    ohlcv["returns_cc"] = returns_cc
    ohlcv["returns_oc"] = returns_oc
    ohlcv["traded_value"] = traded_value

    return ohlcv


def align_benchmark(bench_df: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """Align benchmark to data dates, fallback to equal-weighted universe return."""
    if bench_df.empty or "benchmark" not in bench_df.columns:
        # Fallback: equal-weighted universe return
        ret = close.pct_change(fill_method=None).mean(axis=1)
        return ret.to_frame("benchmark")

    bench = bench_df[["benchmark"]].copy()
    bench.index = pd.to_datetime(bench.index).tz_localize(None)

    # Reindex to match close dates
    bench = bench.reindex(close.index)

    # Forward fill any missing benchmark values (max 2 days)
    bench = bench.ffill(limit=2)

    return bench


def save_cache(ohlcv: Dict[str, pd.DataFrame], benchmark: pd.DataFrame) -> None:
    """Save all fields as parquet files."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for field, df in ohlcv.items():
        df.to_parquet(DATA_DIR / f"{field}.parquet")
    benchmark.to_parquet(DATA_DIR / "benchmark.parquet")


def load_cache() -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Load all fields from parquet cache."""
    fields = ["open", "high", "low", "close", "volume", "returns_cc", "returns_oc", "traded_value"]
    ohlcv = {}
    for field in fields:
        path = DATA_DIR / f"{field}.parquet"
        if path.exists():
            ohlcv[field] = pd.read_parquet(path)
        else:
            ohlcv[field] = pd.DataFrame()

    bench_path = DATA_DIR / "benchmark.parquet"
    if bench_path.exists():
        benchmark = pd.read_parquet(bench_path)
    else:
        benchmark = pd.DataFrame()

    return ohlcv, benchmark


def load_data(refresh: bool = False) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, Dict[str, str]]:
    """
    Main entry point: load or fetch data.
    Returns (ohlcv_dict, benchmark_series, sector_map).
    """
    tickers, sector_map = load_universe()

    if not refresh and META_FILE.exists():
        print("Loading from cache...")
        ohlcv, benchmark = load_cache()
        meta = load_meta()
        data_end_date = meta.get("data_end_date")
        print(f"Loaded {len(ohlcv['close'].columns)} tickers, {len(ohlcv['close'])} days")
        print(f"Data end date (pinned): {data_end_date}")
        return ohlcv, benchmark["benchmark"], sector_map

    print("Fetching fresh data from Yahoo Finance...")
    start = DATA_START_DATE
    end = date.today().isoformat()  # fetch up to today, will pin last complete day

    raw_ohlcv, bench_df, kept_tickers, dropped_tickers = fetch_all_data(tickers, start, end)

    if not kept_tickers:
        raise RuntimeError("No tickers successfully fetched")

    cleaned_ohlcv, dropped_tickers, cleaning_log = clean_data(raw_ohlcv, kept_tickers, dropped_tickers)

    # Check minimum universe
    n_tickers = len(cleaned_ohlcv["close"].columns)
    if n_tickers < MIN_UNIVERSE_SIZE:
        raise RuntimeError(f"Only {n_tickers} tickers remain after cleaning, minimum is {MIN_UNIVERSE_SIZE}")

    # Pin end date to last date in data (last complete trading day)
    data_end_date = cleaned_ohlcv["close"].index[-1].date().isoformat()
    set_data_end_date(data_end_date)

    # Compute derived fields
    cleaned_ohlcv = compute_derived_fields(cleaned_ohlcv)

    # Align benchmark
    benchmark = align_benchmark(bench_df, cleaned_ohlcv["close"])

    # Save cache
    save_cache(cleaned_ohlcv, benchmark)

    # Save metadata
    meta = {
        "data_end_date": data_end_date,
        "fetch_timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "yfinance_version": yf.__version__,
        "requested_tickers": tickers,
        "kept_tickers": list(cleaned_ohlcv["close"].columns),
        "dropped_tickers": dropped_tickers,
        "cleaning_log": cleaning_log,
        "date_range": {
            "start": cleaned_ohlcv["close"].index[0].date().isoformat(),
            "end": data_end_date,
        },
        "n_tickers": n_tickers,
        "n_days": len(cleaned_ohlcv["close"]),
    }
    save_meta(meta)

    print(f"Fetched and cached {n_tickers} tickers, {len(cleaned_ohlcv['close'])} days")
    print(f"Data end date: {data_end_date}")
    print(f"Flagged large returns: {len(cleaning_log['flagged_large_returns'])}")

    return cleaned_ohlcv, benchmark["benchmark"], sector_map


if __name__ == "__main__":
    import sys
    refresh = "--refresh" in sys.argv
    ohlcv, benchmark, sector_map = load_data(refresh=refresh)
    print(f"Tickers: {list(ohlcv['close'].columns)}")
    print(f"Benchmark shape: {benchmark.shape}")
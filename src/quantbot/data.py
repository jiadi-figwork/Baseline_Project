from __future__ import annotations

import os
from typing import Any

import pandas as pd
import yfinance as yf
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit


REQUIRED_COLS = ["Open", "High", "Low", "Close", "Volume"]
EXCHANGE_TZ = "America/New_York"

YF_INTERVAL_MAP = {
    "1Min": "1m",
    "2Min": "2m",
    "5Min": "5m",
    "15Min": "15m",
    "30Min": "30m",
    "1Hour": "60m",
    "1Day": "1d",
}

ALPACA_TIMEFRAME_MAP = {
    "1Min": TimeFrame(1, TimeFrameUnit.Minute),
    "5Min": TimeFrame(5, TimeFrameUnit.Minute),
    "15Min": TimeFrame(15, TimeFrameUnit.Minute),
    "30Min": TimeFrame(30, TimeFrameUnit.Minute),
    "1Hour": TimeFrame(1, TimeFrameUnit.Hour),
    "1Day": TimeFrame(1, TimeFrameUnit.Day),
}


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Downloaded data is missing columns: {missing}")
    df = df[REQUIRED_COLS].copy()
    df = df.dropna().sort_index()
    df.index = pd.to_datetime(df.index)
    return df


def _to_exchange_naive(ts_like: str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(ts_like)
    if ts.tzinfo is None:
        return ts
    return ts.tz_convert(EXCHANGE_TZ).tz_localize(None)


def _to_alpaca_utc(ts_like: str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(ts_like)
    if ts.tzinfo is None:
        ts = ts.tz_localize(EXCHANGE_TZ)
    else:
        ts = ts.tz_convert(EXCHANGE_TZ)
    return ts.tz_convert("UTC")


def _download_yfinance(symbol: str, start: str, end: str, interval: str) -> pd.DataFrame:
    yf_interval = YF_INTERVAL_MAP.get(interval)
    if yf_interval is None:
        raise ValueError(
            f"Unsupported yfinance interval: {interval}. Supported: {sorted(YF_INTERVAL_MAP)}"
        )

    # Keep yfinance inputs in exchange-local naive time.
    start_ts = _to_exchange_naive(start)
    end_ts = _to_exchange_naive(end)

    df = yf.download(
        symbol,
        start=start_ts.to_pydatetime(),
        end=end_ts.to_pydatetime(),
        interval=yf_interval,
        auto_adjust=False,
        progress=False,
        prepost=False,
    )
    if df.empty:
        raise ValueError(
            f"No data returned for {symbol} between {start_ts} and {end_ts} at interval {interval}"
        )
    return _normalize_ohlcv(df)


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value


def _download_alpaca(
        symbol: str,
        start: str,
        end: str,
        interval: str,
        feed: str = "iex",
) -> pd.DataFrame:
    api_key = _require_env("ALPACA_API_KEY")
    secret_key = _require_env("ALPACA_SECRET_KEY")

    tf = ALPACA_TIMEFRAME_MAP.get(interval)
    if tf is None:
        raise ValueError(
            f"Unsupported Alpaca interval: {interval}. Supported: {sorted(ALPACA_TIMEFRAME_MAP)}"
        )

    start_utc = _to_alpaca_utc(start)
    end_utc = _to_alpaca_utc(end)

    client = StockHistoricalDataClient(api_key, secret_key)
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=tf,
        start=start_utc.to_pydatetime(),
        end=end_utc.to_pydatetime(),
        feed=feed,
    )

    print(f"[alpaca] request NY : {_to_exchange_naive(start)} -> {_to_exchange_naive(end)}")
    print(f"[alpaca] request UTC: {start_utc} -> {end_utc}")

    bars = client.get_stock_bars(request).df
    if bars.empty:
        raise ValueError(
            f"No Alpaca data returned for {symbol} between {start} and {end} at interval {interval}"
        )

    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.xs(symbol)

    bars = bars.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    )

    return _normalize_ohlcv(bars)


def download_ohlcv(
        symbol: str,
        start: str,
        end: str,
        interval: str = "1Day",
        provider: str = "yfinance",
        provider_kwargs: dict[str, Any] | None = None,
) -> pd.DataFrame:
    provider_kwargs = provider_kwargs or {}
    provider = provider.lower()

    if provider == "yfinance":
        return _download_yfinance(symbol, start, end, interval)

    if provider == "alpaca":
        return _download_alpaca(
            symbol,
            start,
            end,
            interval,
            feed=str(provider_kwargs.get("alpaca_feed", "iex")),
        )

    raise ValueError("provider must be 'yfinance' or 'alpaca'")
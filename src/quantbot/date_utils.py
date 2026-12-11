from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
import pandas as pd


def parse_date(value: str | None) -> pd.Timestamp | None:
    if value is None:
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts


def resolve_backtest_dates(
        backtest_cfg: dict[str, Any],
        cli_start: str | None = None,
        cli_end: str | None = None,
        cli_date: str | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    if cli_date is not None and (cli_start is not None or cli_end is not None):
        raise ValueError("Use either --date or --start-date/--end-date, not both")

    interval = str(backtest_cfg.get("interval", "1Day"))

    if cli_date is not None:
        target = pd.Timestamp(cli_date).normalize()

        if interval != "1Day":
            session_start = target + pd.Timedelta(hours=9, minutes=30)
            session_end = target + pd.Timedelta(hours=16)
            return session_start, session_end

        return target, target + pd.Timedelta(days=1)

    start = parse_date(cli_start) or parse_date(str(backtest_cfg["start"]))
    end = parse_date(cli_end) or parse_date(str(backtest_cfg["end"]))

    if start is None or end is None:
        raise ValueError("Could not resolve backtest start/end dates")
    if end < start:
        raise ValueError("Backtest end date must be on or after start date")

    return start, end


def compute_history_start(
        execution_start: pd.Timestamp,
        strategy_cfg: dict[str, Any],
        interval: str = "1Day",
        extra_buffer_days: int = 30,
) -> pd.Timestamp:
    # Derive warmup bars from whichever indicator windows are present.
    # Works for both the MA-crossover strategy (short/long_window) and
    # MACD-based strategies (macd_slow + macd_signal).
    macd_warmup = int(strategy_cfg.get("macd_slow", 0)) + int(strategy_cfg.get("macd_signal", 0))
    lookback_bars = max(
        int(strategy_cfg.get("long_window", 0)),
        int(strategy_cfg.get("rsi_window", 14)),
        int(strategy_cfg.get("short_window", 0)),
        macd_warmup,
        20,  # absolute minimum
    )

    interval = str(interval)

    if interval == "1Min":
        return execution_start - pd.Timedelta(minutes=lookback_bars * 8)
    if interval == "5Min":
        return execution_start - pd.Timedelta(minutes=lookback_bars * 5 * 8)
    if interval == "15Min":
        return execution_start - pd.Timedelta(minutes=lookback_bars * 15 * 8)
    if interval == "30Min":
        return execution_start - pd.Timedelta(minutes=lookback_bars * 30 * 8)
    if interval == "1Hour":
        return execution_start - pd.Timedelta(hours=lookback_bars * 3)

    calendar_days = max(lookback_bars * 3, 90) + int(extra_buffer_days)
    return execution_start - pd.Timedelta(days=calendar_days)


def filter_execution_window(data: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    df = data.copy()
    idx = pd.to_datetime(df.index)

    # If source data is timezone-aware (e.g. UTC from Alpaca), convert to New York time.
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)

    df.index = idx
    return df.loc[(df.index >= start) & (df.index <= end)].copy()


def resolve_trade_date(cli_date: str | None = None, cfg_date: str | None = None) -> pd.Timestamp:
    resolved = parse_date(cli_date) or parse_date(cfg_date)
    if resolved is None:
        now_utc = datetime.now(timezone.utc)
        return pd.Timestamp(now_utc).tz_convert(None).normalize()
    return resolved.normalize()
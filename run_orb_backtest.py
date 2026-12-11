"""run_orb_backtest.py — Opening Range Breakout backtest on 2025 + 2026 data.

Philosophy
----------
Mark the high/low of the first N minutes of the regular session.  When the
price subsequently closes above the range high, go long; stop is just below
the range low (the opposite side of the opening range).  Exit at a fixed
cutoff time (default 15:55 ET) if neither stop nor target trips.

This is a direct expression of the hypothesis that the morning session
(pre-11:00) carries the cross-sectional edge our MA-crossover sweep
uncovered.  Rather than filtering out afternoon MA-crossover noise with
`entry_cutoff_bars`, ORB refuses to trade the afternoon by construction,
and anchors to a specific microstructure event (the resolution of
overnight information through opening price discovery) rather than a
lagging indicator.

Portfolio construction
----------------------
Equal-weighted across the 6-sym universe (XLK, XLE, XLV, XLY, GLD, TLT).
Each symbol runs an independent book of (initial_cash / N); the daily
portfolio return is the mean of per-symbol daily returns.  This makes
each day's return comparable to the existing scanner driver's return
(also measured against `initial_cash`), so the combined-year compound
numbers drop into the same decision table.

Variants
--------
* vanilla            -- ORB with 15-min opening range, first break wins
* vanilla30          -- 30-min opening range
* volume_confirmed   -- vanilla + require breakout bar volume >= 1.5x the
                        trailing 20-bar volume SMA
* rr2                -- vanilla + 2R fixed profit target (exit early when
                        (close - entry) >= 2 * (entry - stop))

Usage
-----
    python3 run_orb_backtest.py                   # runs all variants
    python3 run_orb_backtest.py --variant vanilla # just one
    python3 run_orb_backtest.py --orb-minutes 30  # override window
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from run_ytd_universe_scanner import (  # noqa: E402
    _find_csv,
    _load_symbol_data,
    RECOMMENDED_UNIVERSE,
)


DATA_DIRS = {
    "2020": Path("data/market_data_2020"),
    "2021": Path("data/market_data_2021"),
    "2022": Path("data/market_data_2022"),
    "2023": Path("data/market_data_2023"),
    "2024": Path("data/market_data_2024"),
    "2025": Path("data/market_data_2025"),
    "2026": Path("data/market_data_2026_ytd"),
}
# 14-symbol expanded ETF universe — used as the new default.  Override with
# --symbols if you want to test a subset.
EXPANDED_UNIVERSE_14 = [
    "XLK", "XLE", "XLV", "XLY",
    "XLF", "XLI", "XLB", "XLU",
    "XLP", "XLRE", "XLC",
    "GLD", "SPY", "QQQ",
]
# Top-50 single-name US equities by approximate ADV (matches the
# stocks50 preset in pull_history_minute_bars.py).  Run ORB on these
# with `--universe stocks50`.
STOCKS_50_BY_ADV = [
    "NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "AVGO", "AMD", "NFLX",
    "TSM", "INTC", "MU", "QCOM", "ADBE", "CRM", "ORCL", "CSCO",
    "PLTR", "COIN",
    "JPM", "BAC", "WFC", "C", "GS", "MS", "V", "BLK",
    "LLY", "UNH", "JNJ", "PFE", "MRK", "ABBV",
    "WMT", "COST", "HD", "MCD", "NKE", "SBUX", "DIS",
    "XOM", "CVX", "COP",
    "BA", "CAT", "UBER", "F", "T", "VZ",
]
UNIVERSE_PRESETS: dict[str, list[str]] = {
    "etfs":     EXPANDED_UNIVERSE_14,
    "stocks50": STOCKS_50_BY_ADV,
    "all":      EXPANDED_UNIVERSE_14 + STOCKS_50_BY_ADV,
}
RTH_START = pd.Timedelta(hours=9, minutes=30)
RTH_END = pd.Timedelta(hours=16)

# Matches the defaults in config.yaml so comparison is apples-to-apples.
DEFAULT_INITIAL_CASH = 10_000.0
DEFAULT_POSITION_SIZE_PCT = 0.95
DEFAULT_COMMISSION_PCT = 0.00005


@dataclass
class Variant:
    label: str
    orb_minutes: int = 15
    exit_minute_of_day: int = 15 * 60 + 55  # 15:55 ET

    # ----- Volume confirmation (filter #3) ------------------------------
    # Require breakout bar volume >= volume_mult * trailing_vol_lookback SMA
    require_volume_confirm: bool = False
    volume_mult: float = 1.5
    volume_lookback: int = 20

    # ----- Profit target (existing) -------------------------------------
    rr_target: float = 0.0   # 0 = no target, exit at time cutoff or stop

    # ----- Range-quality band (filter #1) -------------------------------
    # Skip days where the opening-range size (high-low / low, measured at the
    # close of the ORB window) falls outside [min, max].  Diagnostic showed
    # avg ORB range on shock days = 0.80% vs 0.35-0.45% on flat days.  Values
    # like (0.5, 3.0) reject both no-volatility and chaos-day breakouts.
    min_orb_range_pct: float = 0.0
    max_orb_range_pct: float = 0.0   # 0 = no upper bound

    # ----- Top-K daily ranking (filter #2) ------------------------------
    # When >0, only the top-K candidates per day (by `rank_by` score) are
    # actually traded; the rest contribute 0%.  When 0, behavior is the
    # original equal-weight-over-all-symbols.
    top_k: int = 0
    # Rank score: "range_pct" | "gap_x_range" | "gap_abs_pct" | "vol_x_range"
    rank_by: str = "range_pct"

    # ----- Earnings-day blackout (filter #4) ----------------------------
    # If overnight gap (today open vs yesterday close) magnitude exceeds
    # this %, skip the day for that symbol.  Acts as a heuristic earnings
    # blackout when no calendar CSV is provided.  0 = no gate.
    gap_blackout_pct: float = 0.0

    # ----- Trend filter (filter #5) -------------------------------------
    # Require the previous day's close to be above an N-day SMA of closes
    # (computed on T-1).  0 = disabled.
    trend_ma_window: int = 0

    # ----- ATR-normalized stop (filter #6) ------------------------------
    # If atr_stop_mult > 0, stop = min(range_low, entry - atr_stop_mult * ATR).
    # Uses ATR(atr_window) on daily bars computed up to T-1.
    atr_window: int = 14
    atr_stop_mult: float = 0.0

    # ----- Volatility-weighted sizing (filter #7) -----------------------
    # If True, the per-day weights across symbols traded are proportional to
    # 1/ATR_pct, normalized to sum to 1 across the K traded names.  Otherwise
    # equal weights.
    vol_weighted_sizing: bool = False

    # ----- Tuning knobs (added during the volconfirm15 tuning pass) -----
    # entry_cutoff_minute_of_day: latest minute-of-day at which we'll
    # accept a fresh breakout entry.  0 = no cutoff (use exit_minute_of_day
    # as the implicit boundary, i.e. entries allowed until time-exit).
    # Late-day breakouts are usually thin / mean-reverting; cutting them
    # off should compress the tail at minimal cost to gross.
    entry_cutoff_minute_of_day: int = 0

    # breakeven_trail_at_r: once the trade's high reaches entry + r * risk,
    # move the stop to entry_price (breakeven).  0 = disabled.  Hard rule:
    # `r` is measured in initial-risk multiples.  Implementation walks the
    # post-entry bars; on the first bar whose `high >= entry + r * risk`
    # the stop tightens to entry.
    breakeven_trail_at_r: float = 0.0

    # No-progress time-stop: if `no_progress_minutes` minutes have elapsed
    # since entry and the trade has not yet reached
    # `entry + no_progress_threshold_R * risk` (intra-bar high check), exit
    # at-market on that bar.  0 disables.  Threshold of 0 means "exit any
    # trade that is not net-positive by that minute"; 0.5 means "must have
    # touched +0.5R or be flattened".  Designed to cut the bleed-out tail.
    no_progress_minutes: int = 0
    no_progress_threshold_R: float = 0.0


@dataclass
class Trade:
    year: str
    date: str
    symbol: str
    variant: str
    entry_time: pd.Timestamp
    entry_price: float
    stop_price: float
    target_price: float
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: str
    range_high: float
    range_low: float
    gross_pnl_pct: float
    net_pnl_pct: float    # after both-sides commission
    rank_score: float = 0.0  # used by top-K filter; ignored otherwise
    atr_pct: float = 0.0     # used by vol-weighted sizing; ignored otherwise
    weight: float = 1.0      # final book-weight applied to this trade's day P&L


def _load_universe(data_dir: Path, symbols: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for s in symbols:
        try:
            path = _find_csv(data_dir, s)
        except FileNotFoundError:
            continue
        out[s] = _load_symbol_data(path)
    # Trim every symbol's bars to the *intersection* of available calendar
    # days so a partially-stale cache (e.g. SPY pulled today but XLK pulled
    # 4 days ago) doesn't silently dilute the equal-weight portfolio on the
    # extra days.  Keeps comparisons apples-to-apples.
    if out:
        last_dates = [df.index.max().normalize() for df in out.values()]
        common_end = min(last_dates) + pd.Timedelta(hours=23, minutes=59, seconds=59)
        out = {s: df.loc[df.index <= common_end] for s, df in out.items()}
    return out


def _slice_rth(df: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Return the regular-trading-hours slice of `df` for calendar day `day`."""
    day = day.normalize()
    start = day + RTH_START
    end = day + RTH_END
    return df.loc[(df.index >= start) & (df.index <= end)]


def _build_daily_context(
    symbol_data: dict[str, pd.DataFrame],
    atr_window: int = 14,
    ma_window: int = 50,
) -> dict[str, pd.DataFrame]:
    """Pre-compute per-symbol daily series used by the new filters.

    Returns a dict {symbol -> DataFrame indexed by normalized day} with cols:
        open, high, low, close,
        prev_close,
        gap_pct       = (today_open / prev_close - 1) * 100
        atr           = Wilder ATR over `atr_window` days
        atr_pct       = atr / prev_close * 100
        ma            = SMA of close over `ma_window` days
        trend_ok_T_1  = bool: (close T-1 > MA T-1).  Used at lookup time
                       by indexing on day T (we shift everything one day so
                       we never peek into T's data).
    All ATR/MA/gap fields are SHIFTED so that looking up day T returns the
    value computed strictly through the close of T-1 (no look-ahead).
    """
    out: dict[str, pd.DataFrame] = {}
    for symbol, intraday in symbol_data.items():
        if intraday.empty:
            continue
        # Build daily OHLC from minute bars: first/last via groupby on date.
        idx_day = intraday.index.normalize()
        g = intraday.groupby(idx_day)
        daily = pd.DataFrame({
            "open":  g["Open"].first(),
            "high":  g["High"].max(),
            "low":   g["Low"].min(),
            "close": g["Close"].last(),
        })
        daily = daily.sort_index()

        prev_close = daily["close"].shift(1)
        # True range components (ATR uses prev close)
        tr = pd.concat([
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"]  - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr = tr.rolling(atr_window, min_periods=max(1, atr_window // 2)).mean()
        ma = daily["close"].rolling(ma_window, min_periods=max(1, ma_window // 4)).mean()

        # Gap pct uses today's open vs prev close (no look-ahead — we know
        # both at the open print).
        gap_pct = (daily["open"] / prev_close - 1.0) * 100.0

        # Trend filter is "yesterday's close vs yesterday's MA", which is
        # *known* by the time we trade today.  Shift by 1 so a lookup at
        # day T returns the comparison computed through T-1.  We compare
        # the *shifted* series so dtype stays bool throughout.
        trend_ok = (daily["close"].shift(1) > ma.shift(1)).fillna(False)

        # ATR_pct as of T-1 (no look-ahead).  Same shift logic.
        atr_pct_lag = (atr / prev_close * 100.0).shift(1)

        ctx = pd.DataFrame({
            "open":         daily["open"],
            "high":         daily["high"],
            "low":          daily["low"],
            "close":        daily["close"],
            "prev_close":   prev_close,
            "gap_pct":      gap_pct,
            "atr":          atr.shift(1),
            "atr_pct":      atr_pct_lag,
            "ma":           ma.shift(1),
            "trend_ok":     trend_ok,
        })
        out[symbol] = ctx
    return out


def _ctx_lookup(ctx: dict[str, pd.DataFrame], symbol: str, day: pd.Timestamp) -> dict[str, float] | None:
    """Return the daily-context row for (symbol, day) or None if missing."""
    df = ctx.get(symbol)
    if df is None:
        return None
    d = day.normalize()
    if d not in df.index:
        return None
    row = df.loc[d]
    # Convert NaN -> 0.0 for safe numerical use; callers check explicit
    # disable conditions before relying on these.
    out = {}
    for k in ("open", "high", "low", "close", "prev_close",
              "gap_pct", "atr", "atr_pct", "ma"):
        v = row.get(k)
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = 0.0
        out[k] = 0.0 if pd.isna(v) else v
    out["trend_ok"] = bool(row.get("trend_ok", False))
    return out


def _run_day(
    day: pd.Timestamp,
    symbol: str,
    bars: pd.DataFrame,
    variant: Variant,
    commission_pct: float,
    ctx_row: dict[str, float] | None = None,
) -> Trade | None:
    """Apply ORB logic to one (symbol, day).  Returns a Trade or None.

    Returns at most one trade per day (first clean break wins, no re-entry).
    """
    if bars.empty:
        return None

    # Sanity: need enough bars for the range plus *some* post-range exec.
    if len(bars) < variant.orb_minutes + 5:
        return None

    day = day.normalize()
    range_end = day + RTH_START + pd.Timedelta(minutes=variant.orb_minutes)

    range_bars = bars.loc[bars.index < range_end]
    post_range = bars.loc[bars.index >= range_end]
    if range_bars.empty or post_range.empty:
        return None

    range_high = float(range_bars["High"].max())
    range_low = float(range_bars["Low"].min())
    if range_high <= range_low:
        return None  # degenerate / no movement

    range_pct = (range_high - range_low) / range_low * 100.0

    # Filter #1: range-quality band — skip if outside [min, max].
    if variant.min_orb_range_pct > 0 and range_pct < variant.min_orb_range_pct:
        return None
    if variant.max_orb_range_pct > 0 and range_pct > variant.max_orb_range_pct:
        return None

    # Filter #4: earnings-day blackout — skip if overnight gap magnitude
    # exceeds threshold.  Heuristic only (real earnings calendar would be
    # better; if a CSV is later wired in, this stays as a safety net).
    if variant.gap_blackout_pct > 0 and ctx_row is not None:
        if abs(ctx_row.get("gap_pct", 0.0)) > variant.gap_blackout_pct:
            return None

    # Filter #5: trend filter — require T-1 close > T-1 MA.
    if variant.trend_ma_window > 0 and ctx_row is not None:
        # Note: ma column is already shifted by 1 day inside the context.
        if not ctx_row.get("trend_ok", False):
            return None

    exit_ts_cutoff = day + pd.Timedelta(minutes=variant.exit_minute_of_day)

    # Volume confirmation lookup: trailing SMA on the whole intraday series so
    # we can sanity-check breakout bars below without re-slicing inside the loop.
    vol_sma = bars["Volume"].rolling(variant.volume_lookback, min_periods=1).mean()

    # Compute the latest entry timestamp.  When entry_cutoff_minute_of_day is
    # set, that's a tighter ceiling than the time-exit cutoff.
    entry_cutoff_ts = exit_ts_cutoff
    if variant.entry_cutoff_minute_of_day > 0:
        entry_cutoff_ts = day + pd.Timedelta(minutes=variant.entry_cutoff_minute_of_day)

    entry_ts: pd.Timestamp | None = None
    entry_price: float | None = None
    for ts, row in post_range.iterrows():
        if ts > exit_ts_cutoff:
            break
        if ts > entry_cutoff_ts:
            break
        close = float(row["Close"])
        if close <= range_high:
            continue
        if variant.require_volume_confirm:
            bar_vol = float(row["Volume"])
            avg_vol = float(vol_sma.loc[ts])
            if avg_vol <= 0 or bar_vol < variant.volume_mult * avg_vol:
                continue
        entry_ts = ts
        entry_price = close
        break

    if entry_ts is None or entry_price is None:
        return None

    # Filter #6: ATR-normalized stop.  Default stop is range_low; when
    # atr_stop_mult > 0 use the *deeper* (lower) of (range_low) and
    # (entry - k*ATR).  This widens the stop on names whose normal noise
    # is wider than today's opening range, reducing premature stop-outs.
    stop_price = range_low
    if variant.atr_stop_mult > 0 and ctx_row is not None:
        atr_abs = ctx_row.get("atr", 0.0)
        if atr_abs > 0:
            atr_stop = entry_price - variant.atr_stop_mult * atr_abs
            stop_price = min(stop_price, atr_stop)

    risk = entry_price - stop_price
    if risk <= 0:
        return None
    target_price = entry_price + variant.rr_target * risk if variant.rr_target > 0 else float("inf")

    # Walk forward from the bar AFTER entry (we entered on close of entry_ts).
    tail = bars.loc[bars.index > entry_ts]
    exit_ts = None
    exit_price = None
    exit_reason = None
    breakeven_armed = False
    breakeven_threshold = (entry_price + variant.breakeven_trail_at_r * risk
                           if variant.breakeven_trail_at_r > 0 else float("inf"))
    # No-progress: did the running-high (since entry) ever reach the threshold?
    np_threshold = (entry_price + variant.no_progress_threshold_R * risk
                    if variant.no_progress_minutes > 0 else float("inf"))
    np_deadline_ts = (entry_ts + pd.Timedelta(minutes=variant.no_progress_minutes)
                      if variant.no_progress_minutes > 0 else None)
    np_high_so_far = entry_price
    for ts, row in tail.iterrows():
        low = float(row["Low"])
        high = float(row["High"])
        close = float(row["Close"])

        # Stop priority: if the bar trades through the stop, assume fill at stop.
        if low <= stop_price:
            exit_ts, exit_price, exit_reason = ts, stop_price, "stop"
            break
        # Target priority next.
        if variant.rr_target > 0 and high >= target_price:
            exit_ts, exit_price, exit_reason = ts, target_price, "target"
            break
        # Breakeven trail: once price tags +r*risk, tighten the stop to
        # entry_price for the rest of the trade.  This rule is checked
        # AFTER the stop / target so a single bar can't trigger both
        # the trail and a flush — the trail arms going forward only.
        if (not breakeven_armed and variant.breakeven_trail_at_r > 0
                and high >= breakeven_threshold):
            stop_price = max(stop_price, entry_price)
            breakeven_armed = True
        # No-progress time-stop: if the deadline has passed and the highest
        # tick since entry never reached the threshold, exit at this bar's
        # close.  Using the running high (not just this bar) makes the rule
        # forgiving — we only flatten trades that genuinely went nowhere.
        if np_deadline_ts is not None and high > np_high_so_far:
            np_high_so_far = high
        if (np_deadline_ts is not None and ts >= np_deadline_ts
                and np_high_so_far < np_threshold):
            exit_ts, exit_price, exit_reason = ts, close, "no_progress"
            break
        # Time cutoff.
        if ts >= exit_ts_cutoff:
            exit_ts, exit_price, exit_reason = ts, close, "time_cutoff"
            break

    if exit_ts is None:
        # Ran out of bars without hitting anything — exit at last available close.
        last_ts = tail.index[-1] if not tail.empty else entry_ts
        last_close = float(bars.loc[last_ts, "Close"])
        exit_ts, exit_price, exit_reason = last_ts, last_close, "session_end"

    gross = (exit_price - entry_price) / entry_price
    # Commission charged on both sides as a fraction of gross notional.
    net = gross - 2.0 * commission_pct

    # Compute rank score for filter #2 (top-K) using the requested metric.
    gap_pct = ctx_row.get("gap_pct", 0.0) if ctx_row is not None else 0.0
    atr_pct = ctx_row.get("atr_pct", 0.0) if ctx_row is not None else 0.0
    breakout_vol = float(post_range.loc[entry_ts, "Volume"]) if entry_ts in post_range.index else 0.0
    rank_score = 0.0
    rb = (variant.rank_by or "range_pct").lower()
    if rb == "range_pct":
        rank_score = range_pct
    elif rb == "gap_x_range":
        rank_score = abs(gap_pct) * range_pct
    elif rb == "gap_abs_pct":
        rank_score = abs(gap_pct)
    elif rb == "vol_x_range":
        # Use the breakout-bar volume as a proxy for momentum strength.
        rank_score = breakout_vol * range_pct
    else:
        rank_score = range_pct

    return Trade(
        year="",  # filled in by caller
        date=day.strftime("%Y-%m-%d"),
        symbol=symbol,
        variant=variant.label,
        entry_time=entry_ts,
        entry_price=entry_price,
        stop_price=stop_price,
        target_price=target_price if variant.rr_target > 0 else float("nan"),
        exit_time=exit_ts,
        exit_price=exit_price,
        exit_reason=exit_reason,
        range_high=range_high,
        range_low=range_low,
        gross_pnl_pct=gross * 100.0,
        net_pnl_pct=net * 100.0,
        rank_score=float(rank_score),
        atr_pct=float(atr_pct),
        weight=1.0,
    )


def _run_one_year(
    year: str,
    data_dir: Path,
    symbols: list[str],
    variant: Variant,
    commission_pct: float,
) -> tuple[list[Trade], list[dict[str, Any]]]:
    """Return (per-trade list, per-day portfolio return rows) for one year.

    When `variant.top_k > 0`, only the top-K candidate trades per day are
    actually allocated capital; the rest contribute 0% (their candidate is
    *not* recorded as a real Trade — we treat them as "passed").  When
    `variant.vol_weighted_sizing` is True, the K traded names are sized
    inversely-proportional to their ATR_pct so each contributes roughly
    equal *risk* to the portfolio.
    """
    symbol_data = _load_universe(data_dir, symbols)
    if not symbol_data:
        return [], []

    # Pre-compute daily context (gap, ATR, MA, trend ok).  Done once per
    # year, used as look-ups inside _run_day.
    ctx = _build_daily_context(
        symbol_data,
        atr_window=max(2, variant.atr_window),
        ma_window=max(2, variant.trend_ma_window) if variant.trend_ma_window > 0 else 50,
    )

    all_dates = sorted({d for df in symbol_data.values() for d in df.index.normalize().unique()})
    trades: list[Trade] = []
    day_rows: list[dict[str, Any]] = []

    for day in all_dates:
        # Pass 1: collect candidate trades for every symbol.
        candidates: list[Trade] = []
        for symbol in symbols:
            if symbol not in symbol_data:
                continue
            bars = _slice_rth(symbol_data[symbol], day)
            ctx_row = _ctx_lookup(ctx, symbol, day)
            t = _run_day(day, symbol, bars, variant, commission_pct, ctx_row=ctx_row)
            if t is None:
                continue
            t.year = year
            candidates.append(t)

        # Pass 2: top-K filter (filter #2).  When top_k <= 0 the legacy
        # "every breakout trades" behavior is preserved.
        if variant.top_k > 0 and len(candidates) > variant.top_k:
            candidates.sort(key=lambda x: x.rank_score, reverse=True)
            traded = candidates[: variant.top_k]
        else:
            traded = candidates

        # Pass 3: weighting.
        if variant.vol_weighted_sizing and traded:
            # Inverse-ATR weights, normalized to sum to 1.  Names with
            # missing ATR fall back to 1.0 so they don't blow up the sum.
            inv = []
            for t in traded:
                ap = t.atr_pct if t.atr_pct and t.atr_pct > 0 else 1.0
                inv.append(1.0 / ap)
            total = sum(inv)
            if total > 0:
                weights = [w / total for w in inv]
            else:
                weights = [1.0 / len(traded)] * len(traded)
        else:
            # Backward-compat default:
            #   * top_k > 0: equal-weight across the K traded names
            #   * top_k = 0: equal-weight across ALL N symbols (matches the
            #     original "no-trade contributes 0%" math).
            if variant.top_k > 0 and traded:
                weights = [1.0 / len(traded)] * len(traded)
            elif traded:
                weights = [1.0 / float(len(symbols))] * len(traded)
            else:
                weights = []

        # Apply weights, finalize, accumulate.
        per_symbol_ret: dict[str, float] = {s: 0.0 for s in symbols}
        portfolio_ret_pct = 0.0
        for t, w in zip(traded, weights):
            t.weight = w
            trades.append(t)
            per_symbol_ret[t.symbol] = t.net_pnl_pct
            # Portfolio contribution: weight * trade return.  Note that
            # for the legacy path (no top-K, no vol-weight) weights sum to
            # K/N — the remaining (N-K)/N contributes 0% — which exactly
            # reproduces the prior `sum(per_symbol_ret) / N` math.
            portfolio_ret_pct += w * t.net_pnl_pct

        day_rows.append({
            "year": year,
            "date": day.strftime("%Y-%m-%d"),
            "variant": variant.label,
            "portfolio_return_pct": round(portfolio_ret_pct, 4),
            "trades_today": len(traded),
            "candidates_today": len(candidates),
            **{f"{s}_ret_pct": round(per_symbol_ret.get(s, 0.0), 4) for s in symbols},
        })

    return trades, day_rows


def _compound(returns_pct: list[float]) -> float:
    eq = 1.0
    for r in returns_pct:
        eq *= 1.0 + float(r) / 100.0
    return (eq - 1.0) * 100.0


@dataclass
class YearStats:
    year: str
    variant: str
    days: int = 0
    trade_count: int = 0
    win_trades: int = 0
    loss_trades: int = 0
    compound_pct: float = 0.0
    avg_trade_pct: float = 0.0
    best_day_pct: float = 0.0
    worst_day_pct: float = 0.0
    win_days: int = 0
    loss_days: int = 0
    flat_days: int = 0

    def to_row(self) -> dict[str, Any]:
        return {
            "year": self.year,
            "variant": self.variant,
            "days": self.days,
            "trade_count": self.trade_count,
            "win_trades": self.win_trades,
            "loss_trades": self.loss_trades,
            "win_rate_pct": round(100.0 * self.win_trades / self.trade_count, 2)
                if self.trade_count else 0.0,
            "compound_pct": round(self.compound_pct, 3),
            "avg_trade_pct": round(self.avg_trade_pct, 4),
            "best_day_pct": round(self.best_day_pct, 3),
            "worst_day_pct": round(self.worst_day_pct, 3),
            "win_days": self.win_days,
            "loss_days": self.loss_days,
            "flat_days": self.flat_days,
        }


def _summarize(year: str, variant: str, trades: list[Trade], day_rows: list[dict[str, Any]]) -> YearStats:
    s = YearStats(year=year, variant=variant)
    s.days = len(day_rows)
    returns = [float(r["portfolio_return_pct"]) for r in day_rows]
    if returns:
        s.compound_pct = _compound(returns)
        s.best_day_pct = max(returns)
        s.worst_day_pct = min(returns)
        s.win_days = sum(1 for r in returns if r > 0)
        s.loss_days = sum(1 for r in returns if r < 0)
        s.flat_days = sum(1 for r in returns if r == 0)

    year_trades = [t for t in trades if t.year == year]
    s.trade_count = len(year_trades)
    s.win_trades = sum(1 for t in year_trades if t.net_pnl_pct > 0)
    s.loss_trades = sum(1 for t in year_trades if t.net_pnl_pct < 0)
    if year_trades:
        s.avg_trade_pct = sum(t.net_pnl_pct for t in year_trades) / float(len(year_trades))
    return s


def _write_trades_csv(path: Path, trades: list[Trade]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "year", "date", "symbol", "variant",
        "entry_time", "entry_price", "stop_price", "target_price",
        "exit_time", "exit_price", "exit_reason",
        "range_high", "range_low",
        "gross_pnl_pct", "net_pnl_pct",
        "rank_score", "atr_pct", "weight",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for t in trades:
            w.writerow({k: getattr(t, k) for k in fields})


def _write_days_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                fields.append(k); seen.add(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------
def _equity_series(day_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Return a DataFrame with [date, return_pct, equity, drawdown_pct]."""
    df = pd.DataFrame(day_rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["equity"] = (1.0 + df["portfolio_return_pct"] / 100.0).cumprod()
    running_peak = df["equity"].cummax()
    df["drawdown_pct"] = (df["equity"] / running_peak - 1.0) * 100.0
    return df


def _plot_equity_curves(
    out_root: Path,
    per_variant_days: dict[str, list[dict[str, Any]]],
    per_variant_year_stats: dict[str, list["YearStats"]],
) -> Path:
    """4-panel diagnostic PNG (saved as equity_curve.png).

    Layout
    ------
        ┌────────────────────────────────────────────┐
        │  Panel A — cumulative equity (full width)  │
        ├──────────────────────┬─────────────────────┤
        │  Panel B             │  Panel C            │
        │  per-year compound   │  risk/return scatter│
        │  bars (per variant)  │  (worst-day vs cmp) │
        ├──────────────────────┴─────────────────────┤
        │  Panel D — drawdown curves (full width)    │
        └────────────────────────────────────────────┘
    """
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = out_root / "equity_curve.png"
    if not per_variant_days:
        return out_path

    # Pre-compute the per-variant equity / drawdown series.  Skip variants
    # whose daily ledger came back empty.
    series: dict[str, pd.DataFrame] = {}
    for label, rows in per_variant_days.items():
        df = _equity_series(rows)
        if not df.empty:
            series[label] = df

    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[2.4, 1.5, 1.5], hspace=0.35, wspace=0.22)
    ax_eq = fig.add_subplot(gs[0, :])
    ax_yr = fig.add_subplot(gs[1, 0])
    ax_rr = fig.add_subplot(gs[1, 1])
    ax_dd = fig.add_subplot(gs[2, :])

    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_for = {label: color_cycle[i % len(color_cycle)]
                 for i, label in enumerate(series.keys())}

    # ---- Panel A: cumulative equity ----------------------------------------
    for label, df in series.items():
        ax_eq.plot(df["date"], df["equity"],
                   label=label, linewidth=1.6, color=color_for[label])
    ax_eq.axhline(1.0, color="#888", linewidth=0.7, linestyle="--")
    ax_eq.set_title("ORB sleeve — cumulative equity (start = 1.00)", fontsize=12)
    ax_eq.set_ylabel("Equity index")
    ax_eq.legend(loc="best", fontsize=8, ncol=min(4, len(series)))
    ax_eq.grid(True, alpha=0.3)

    # ---- Panel B: per-year compound bars -----------------------------------
    variants = list(per_variant_year_stats.keys())
    years = sorted({s.year for v in variants for s in per_variant_year_stats[v]})
    width = 0.8 / max(1, len(variants))
    x_base = np.arange(len(years))
    for i, label in enumerate(variants):
        stats_list = per_variant_year_stats[label]
        by_year = {s.year: s.compound_pct for s in stats_list}
        ys = [by_year.get(y, 0.0) for y in years]
        ax_yr.bar(x_base + i * width - 0.4 + width / 2, ys,
                  width=width, label=label, color=color_for.get(label, "#888"))
    ax_yr.axhline(0.0, color="#444", linewidth=0.7)
    ax_yr.set_xticks(x_base)
    ax_yr.set_xticklabels(years)
    ax_yr.set_title("Per-year compound (%)", fontsize=11)
    ax_yr.set_ylabel("Compound return (%)")
    ax_yr.legend(loc="best", fontsize=7, ncol=min(3, len(variants)))
    ax_yr.grid(True, alpha=0.3, axis="y")

    # ---- Panel C: risk/return scatter --------------------------------------
    # x = worst day (more negative = higher tail risk, plotted on the left).
    # y = combined compound %.
    # bubble size ∝ trade count (more trades = more confidence).
    rr_x: list[float] = []
    rr_y: list[float] = []
    rr_s: list[float] = []
    rr_c: list[Any] = []
    rr_label: list[str] = []
    for label in variants:
        stats = per_variant_year_stats[label]
        if not stats:
            continue
        # Combined compound = product of yearly factors.
        eq = 1.0
        for s in stats:
            eq *= 1.0 + s.compound_pct / 100.0
        compound = (eq - 1.0) * 100.0
        worst_day = min(s.worst_day_pct for s in stats)
        trades = sum(s.trade_count for s in stats)
        rr_x.append(worst_day)
        rr_y.append(compound)
        rr_s.append(max(40.0, min(450.0, trades / 80.0)))
        rr_c.append(color_for.get(label, "#888"))
        rr_label.append(label)

    if rr_x:
        ax_rr.scatter(rr_x, rr_y, s=rr_s, c=rr_c, alpha=0.75, edgecolors="black", linewidths=0.6)
        for x, y, lab in zip(rr_x, rr_y, rr_label):
            ax_rr.annotate(lab, (x, y), fontsize=7,
                           xytext=(4, 4), textcoords="offset points")
    ax_rr.axhline(0.0, color="#444", linewidth=0.7)
    ax_rr.axvline(0.0, color="#444", linewidth=0.7, linestyle=":")
    ax_rr.set_title("Risk / return  (NW quadrant = best)", fontsize=11)
    ax_rr.set_xlabel("Worst day (%)")
    ax_rr.set_ylabel("Combined compound (%)")
    ax_rr.grid(True, alpha=0.3)

    # ---- Panel D: drawdown curves ------------------------------------------
    for label, df in series.items():
        ax_dd.fill_between(df["date"], df["drawdown_pct"], 0.0,
                           color=color_for[label], alpha=0.15)
        ax_dd.plot(df["date"], df["drawdown_pct"],
                   label=label, linewidth=1.2, color=color_for[label])
    ax_dd.axhline(0.0, color="#444", linewidth=0.7)
    ax_dd.set_title("Drawdown from running peak (%)", fontsize=11)
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.legend(loc="lower left", fontsize=7, ncol=min(4, len(series)))
    ax_dd.grid(True, alpha=0.3)

    fig.suptitle(f"ORB diagnostic report  ({len(series)} variants, "
                 f"{sum(len(rows) for rows in per_variant_days.values()):,} variant-days)",
                 fontsize=13, y=0.995)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_per_symbol_contribution(
    out_root: Path,
    per_variant_days: dict[str, list[dict[str, Any]]],
    universe: list[str],
    top_n_variants: int = 6,
) -> Path | None:
    """Bar chart: per-symbol total return contribution for the top variants.

    Reads the `<SYMBOL>_ret_pct` columns in the daily ledger, sums them, and
    shows which symbols carry the strategy vs which drag it down.  Helps
    spot single-name liabilities that may justify a watchlist exclusion.
    """
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = out_root / "per_symbol_contribution.png"
    if not per_variant_days:
        return None

    # Compute per-variant compound to pick the top-N variants to chart.
    contributions: dict[str, dict[str, float]] = {}
    variant_compound: dict[str, float] = {}
    for label, rows in per_variant_days.items():
        if not rows:
            continue
        df = pd.DataFrame(rows)
        # Compound across the daily ledger.
        eq = (1.0 + df["portfolio_return_pct"] / 100.0).prod()
        variant_compound[label] = (eq - 1.0) * 100.0
        # Per-symbol attribution: sum of daily contributions / N_universe.
        # Note: for top_k=0 variants, each symbol contributes its raw
        # daily % / N to the portfolio.  For top_k>0 variants the daily
        # `<sym>_ret_pct` column is the *gross* trade return on a day the
        # symbol was selected, and 0 otherwise — so sum/N still reflects
        # the true contribution proportionally.  We approximate by summing
        # the per-symbol daily column (which is the trade's net %).
        contrib: dict[str, float] = {}
        n_uni = float(len(universe)) if universe else 1.0
        for s in universe:
            col = f"{s}_ret_pct"
            if col in df.columns:
                contrib[s] = float(df[col].sum()) / n_uni
            else:
                contrib[s] = 0.0
        contributions[label] = contrib

    if not contributions:
        return None

    top_labels = sorted(variant_compound.keys(),
                        key=lambda k: variant_compound[k],
                        reverse=True)[:top_n_variants]

    n_panels = len(top_labels)
    fig, axes = plt.subplots(n_panels, 1, figsize=(13, 2.6 * n_panels), sharex=True)
    if n_panels == 1:
        axes = [axes]

    for ax, label in zip(axes, top_labels):
        contrib = contributions[label]
        symbols_sorted = sorted(universe, key=lambda s: contrib.get(s, 0.0))
        vals = [contrib.get(s, 0.0) for s in symbols_sorted]
        colors = ["#1f8a3d" if v >= 0 else "#c0392b" for v in vals]
        ax.bar(symbols_sorted, vals, color=colors, edgecolor="black", linewidth=0.4)
        ax.axhline(0.0, color="#444", linewidth=0.7)
        ax.set_title(f"{label}  (combined {variant_compound[label]:+.2f}%)", fontsize=10)
        ax.set_ylabel("Total contribution (%)")
        ax.grid(True, alpha=0.3, axis="y")
        # Rotate x labels at the bottom plot only.
    axes[-1].tick_params(axis="x", rotation=70, labelsize=7)
    for ax in axes[:-1]:
        ax.tick_params(axis="x", labelbottom=False)

    fig.suptitle(f"Per-symbol contribution  (top {n_panels} variants by compound)",
                 fontsize=12, y=1.00)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


# Variant tiers
# ------------
# CORE_VARIANTS    — the 6 that survive the 50-name × 4-year stocks50 cut.
#                    These are the "live candidates" for paper trading and
#                    for the 3-sleeve blend.  Run with --variants-set core
#                    (the default) when you want a clean comparison.
# EXPERIMENTAL_VARIANTS — single-filter showcases / failed combos.  Useful
#                    for ablation but they pollute the equity-curve plot.
#                    Run with --variants-set experimental.
# ALL_VARIANTS    — every built-in variant.  Run with --variants-set all.
CORE_VARIANTS = [
    Variant(label="vanilla15",     orb_minutes=15),
    Variant(label="vanilla30",     orb_minutes=30),
    Variant(label="volconfirm15",  orb_minutes=15, require_volume_confirm=True),
    Variant(label="vol2x",         orb_minutes=15,
            require_volume_confirm=True, volume_mult=2.0),
    Variant(label="gapblackout3",  orb_minutes=15, gap_blackout_pct=3.0),
    Variant(label="atrstop1x",     orb_minutes=15,
            atr_window=14, atr_stop_mult=1.0),
]

EXPERIMENTAL_VARIANTS = [
    Variant(label="rr2_vanilla15", orb_minutes=15, rr_target=2.0),
    Variant(label="rangeband",     orb_minutes=15,
            min_orb_range_pct=0.5, max_orb_range_pct=3.0),
    Variant(label="topk5_byrange",   orb_minutes=15,
            top_k=5, rank_by="range_pct"),
    Variant(label="topk5_gapxrange", orb_minutes=15,
            top_k=5, rank_by="gap_x_range"),
    Variant(label="trend50",       orb_minutes=15, trend_ma_window=50),
    Variant(label="volsize_topk8", orb_minutes=15,
            top_k=8, rank_by="range_pct", vol_weighted_sizing=True),
    Variant(label="combo_kitchensink", orb_minutes=15,
            min_orb_range_pct=0.4, max_orb_range_pct=4.0,
            top_k=5, rank_by="gap_x_range",
            require_volume_confirm=True, volume_mult=1.5,
            gap_blackout_pct=4.0,
            trend_ma_window=50,
            atr_window=14, atr_stop_mult=1.0,
            vol_weighted_sizing=True),
]

ALL_VARIANTS = CORE_VARIANTS + EXPERIMENTAL_VARIANTS

# TUNING_VARIANTS — a focused sweep around the volconfirm15 anchor.
# Four axes, one knob varied at a time:
#   1. Volume multiplier:  {1.25, 1.75, 2.25, 2.5}     (anchors 1.5/2.0 already in CORE)
#   2. ORB window length:  {5, 10, 20} minutes          (anchors 15/30 already in CORE)
#   3. Entry cutoff time:  {11:00, 12:00, 13:00}        (volconfirm15 has no cutoff)
#   4. Breakeven trail:    {1.0R, 1.5R, 2.0R}           (volconfirm15 has none)
# All variants inherit volconfirm15's defaults except the knob being swept.
TUNING_VARIANTS = [
    # --- Axis 1: volume multiplier (anchor = 1.5x) ----------------------
    Variant(label="vc_vm125",  orb_minutes=15,
            require_volume_confirm=True, volume_mult=1.25),
    Variant(label="vc_vm175",  orb_minutes=15,
            require_volume_confirm=True, volume_mult=1.75),
    Variant(label="vc_vm225",  orb_minutes=15,
            require_volume_confirm=True, volume_mult=2.25),
    Variant(label="vc_vm25",   orb_minutes=15,
            require_volume_confirm=True, volume_mult=2.50),

    # --- Axis 2: ORB window length (anchor = 15min) ---------------------
    Variant(label="vc_orb5",   orb_minutes=5,
            require_volume_confirm=True, volume_mult=1.5),
    Variant(label="vc_orb10",  orb_minutes=10,
            require_volume_confirm=True, volume_mult=1.5),
    Variant(label="vc_orb20",  orb_minutes=20,
            require_volume_confirm=True, volume_mult=1.5),

    # --- Axis 3: entry cutoff (anchor = no cutoff / 15:55) --------------
    # 11:00 = minute 660 of day.  12:00 = 720.  13:00 = 780.
    Variant(label="vc_cutoff11", orb_minutes=15,
            require_volume_confirm=True, volume_mult=1.5,
            entry_cutoff_minute_of_day=11 * 60),
    Variant(label="vc_cutoff12", orb_minutes=15,
            require_volume_confirm=True, volume_mult=1.5,
            entry_cutoff_minute_of_day=12 * 60),
    Variant(label="vc_cutoff13", orb_minutes=15,
            require_volume_confirm=True, volume_mult=1.5,
            entry_cutoff_minute_of_day=13 * 60),

    # --- Axis 4: breakeven trail (anchor = none) ------------------------
    Variant(label="vc_be1r",   orb_minutes=15,
            require_volume_confirm=True, volume_mult=1.5,
            breakeven_trail_at_r=1.0),
    Variant(label="vc_be15r",  orb_minutes=15,
            require_volume_confirm=True, volume_mult=1.5,
            breakeven_trail_at_r=1.5),
    Variant(label="vc_be2r",   orb_minutes=15,
            require_volume_confirm=True, volume_mult=1.5,
            breakeven_trail_at_r=2.0),
]

# NOPROG_VARIANTS — focused 4-variant sweep on top of vc_orb20 to test
# the no-progress time-stop hypothesis from the R-multiple diagnostic.
# All inherit vc_orb20 (orb_minutes=20, require_volume_confirm=True,
# volume_mult=1.5).  Knob: (no_progress_minutes, no_progress_threshold_R).
NOPROG_VARIANTS = [
    # Aggressive: kill anything not at +0.25R by 30 min.
    Variant(label="vc_orb20_np30_t25", orb_minutes=20,
            require_volume_confirm=True, volume_mult=1.5,
            no_progress_minutes=30, no_progress_threshold_R=0.25),
    # Moderate: 60 min for +0.25R.
    Variant(label="vc_orb20_np60_t25", orb_minutes=20,
            require_volume_confirm=True, volume_mult=1.5,
            no_progress_minutes=60, no_progress_threshold_R=0.25),
    # Stricter target: 60 min for +0.5R (must be halfway to a "good" winner).
    Variant(label="vc_orb20_np60_t5",  orb_minutes=20,
            require_volume_confirm=True, volume_mult=1.5,
            no_progress_minutes=60, no_progress_threshold_R=0.5),
    # Patient: 90 min for +0.25R (only kills truly stuck trades).
    Variant(label="vc_orb20_np90_t25", orb_minutes=20,
            require_volume_confirm=True, volume_mult=1.5,
            no_progress_minutes=90, no_progress_threshold_R=0.25),
]

VARIANT_SETS: dict[str, list[Variant]] = {
    "core":         CORE_VARIANTS,
    "experimental": EXPERIMENTAL_VARIANTS,
    "tuning":       TUNING_VARIANTS,
    "noprog":       NOPROG_VARIANTS,
    "all":          ALL_VARIANTS,
}

# Back-compat alias used by older code paths and one-shot scripts.
DEFAULT_VARIANTS = CORE_VARIANTS


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--universe", default=None,
                   choices=sorted(UNIVERSE_PRESETS.keys()),
                   help=("Convenience preset: " + ", ".join(sorted(UNIVERSE_PRESETS.keys()))
                         + ".  Mutually exclusive with --symbols."))
    p.add_argument("--symbols", nargs="+", default=None,
                   help=f"Explicit ticker list (overrides --universe). Default 14 ETFs: "
                        f"{' '.join(EXPANDED_UNIVERSE_14)}")
    p.add_argument("--years", nargs="+", default=None,
                   help="Years to run (e.g. --years 2023 2024 2025 2026). "
                        "Default: all years where data is present.")
    p.add_argument("--variant", default=None,
                   help="Run a single named variant (overrides --variants-set)")
    p.add_argument("--variants-set", default="core",
                   choices=sorted(VARIANT_SETS.keys()),
                   help=("Which built-in variant tier to run.  "
                         "core = 6 proven variants (default).  "
                         "experimental = 7 ablation/failed combos.  "
                         "all = both."))
    p.add_argument("--orb-minutes", type=int, default=None,
                   help="Override opening range length for the single-variant run")
    p.add_argument("--rr", type=float, default=None,
                   help="Override RR target (0 = none) for the single-variant run")
    p.add_argument("--volume-confirm", action="store_true",
                   help="Enable volume-confirmation for the single-variant run")
    p.add_argument("--exit-minute", type=int, default=15 * 60 + 55,
                   help="Minute-of-day cutoff for time exit (default 955 = 15:55)")
    p.add_argument("--min-orb-range-pct", type=float, default=0.0,
                   help="Skip days where ORB range size < this %% (default 0 = no gate)")
    p.add_argument("--max-orb-range-pct", type=float, default=0.0,
                   help="Skip days where ORB range size > this %% (default 0 = no upper gate)")
    p.add_argument("--top-k", type=int, default=0,
                   help="Trade only the top K candidates per day (default 0 = trade all)")
    p.add_argument("--rank-by", default="range_pct",
                   choices=["range_pct", "gap_x_range", "gap_abs_pct", "vol_x_range"],
                   help="Score used to rank candidates when --top-k > 0")
    p.add_argument("--volume-mult", type=float, default=1.5,
                   help="Volume-confirmation multiplier (only used with --volume-confirm)")
    p.add_argument("--gap-blackout-pct", type=float, default=0.0,
                   help="Skip days where |overnight gap| > this %% (default 0 = off)")
    p.add_argument("--trend-ma-window", type=int, default=0,
                   help="Require T-1 close > N-day SMA T-1 (default 0 = off)")
    p.add_argument("--atr-window", type=int, default=14,
                   help="ATR lookback in days (default 14)")
    p.add_argument("--atr-stop-mult", type=float, default=0.0,
                   help="If >0, stop = min(OR_low, entry - k*ATR) (default 0 = off)")
    p.add_argument("--vol-weighted-sizing", action="store_true",
                   help="Use inverse-ATR weights across the traded names")
    p.add_argument("--entry-cutoff-minute", type=int, default=0,
                   help="Latest minute-of-day to take a fresh breakout entry (0=disabled). "
                        "660=11:00, 720=12:00, 780=13:00, 840=14:00")
    p.add_argument("--breakeven-trail-at-r", type=float, default=0.0,
                   help="Move stop to entry once price reaches +R*risk (0=disabled)")
    p.add_argument("--commission-pct", type=float, default=DEFAULT_COMMISSION_PCT)
    p.add_argument("--out-dir", default="results_orb",
                   help="Output directory for per-variant CSVs")
    p.add_argument("--no-plot", action="store_true",
                   help="Skip equity_curve.png generation")
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    # Resolve symbols: --symbols beats --universe; if neither, default to ETFs.
    if args.symbols is not None:
        args.symbols = list(args.symbols)
    elif args.universe is not None:
        args.symbols = list(UNIVERSE_PRESETS[args.universe])
    else:
        args.symbols = list(EXPANDED_UNIVERSE_14)

    # Decide which variants to run.
    if args.variant is not None:
        v = Variant(
            label=args.variant,
            orb_minutes=args.orb_minutes if args.orb_minutes is not None else 15,
            exit_minute_of_day=args.exit_minute,
            require_volume_confirm=bool(args.volume_confirm),
            volume_mult=float(args.volume_mult),
            rr_target=float(args.rr) if args.rr is not None else 0.0,
            min_orb_range_pct=float(args.min_orb_range_pct),
            max_orb_range_pct=float(args.max_orb_range_pct),
            top_k=int(args.top_k),
            rank_by=args.rank_by,
            gap_blackout_pct=float(args.gap_blackout_pct),
            trend_ma_window=int(args.trend_ma_window),
            atr_window=int(args.atr_window),
            atr_stop_mult=float(args.atr_stop_mult),
            vol_weighted_sizing=bool(args.vol_weighted_sizing),
            entry_cutoff_minute_of_day=int(args.entry_cutoff_minute),
            breakeven_trail_at_r=float(args.breakeven_trail_at_r),
        )
        variants = [v]
    else:
        variants = list(VARIANT_SETS.get(args.variants_set, CORE_VARIANTS))

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Resolve which years actually run.  Either user-supplied via --years, or
    # auto-detected by checking which DATA_DIRS folders exist on disk.
    if args.years is not None:
        active_years = {y: DATA_DIRS[y] for y in args.years if y in DATA_DIRS}
        missing = [y for y in args.years if y not in DATA_DIRS]
        if missing:
            print(f"WARN: requested years not in DATA_DIRS catalog: {missing}")
    else:
        active_years = {y: d for y, d in DATA_DIRS.items() if d.exists()}

    print("=" * 76)
    print(f" ORB backtest  universe={args.symbols}  N={len(args.symbols)}")
    print(f" years={list(active_years.keys())}  commission={args.commission_pct}")
    print(f" variants={[v.label for v in variants]}")
    print("=" * 76)

    all_stats_rows: list[dict[str, Any]] = []
    per_variant_days: dict[str, list[dict[str, Any]]] = {}
    per_variant_year_stats: dict[str, list[YearStats]] = {}

    for variant in variants:
        cfg_bits = [f"orb={variant.orb_minutes}m"]
        if variant.require_volume_confirm:
            cfg_bits.append(f"vol_conf={variant.volume_mult:.1f}x")
        if variant.rr_target > 0:
            cfg_bits.append(f"rr={variant.rr_target}")
        if variant.min_orb_range_pct > 0 or variant.max_orb_range_pct > 0:
            cfg_bits.append(f"range=[{variant.min_orb_range_pct},{variant.max_orb_range_pct}]%")
        if variant.top_k > 0:
            cfg_bits.append(f"topK={variant.top_k}@{variant.rank_by}")
        if variant.gap_blackout_pct > 0:
            cfg_bits.append(f"gapBO={variant.gap_blackout_pct}%")
        if variant.trend_ma_window > 0:
            cfg_bits.append(f"trendMA={variant.trend_ma_window}")
        if variant.atr_stop_mult > 0:
            cfg_bits.append(f"atrStop={variant.atr_stop_mult}x{variant.atr_window}")
        if variant.vol_weighted_sizing:
            cfg_bits.append("volSize")
        print(f"\n--- variant: {variant.label}  ({'  '.join(cfg_bits)})")
        all_trades: list[Trade] = []
        all_days: list[dict[str, Any]] = []
        per_year_stats: list[YearStats] = []
        for year, data_dir in active_years.items():
            trades, day_rows = _run_one_year(
                year=year, data_dir=data_dir, symbols=args.symbols,
                variant=variant, commission_pct=args.commission_pct,
            )
            all_trades.extend(trades)
            all_days.extend(day_rows)
            stats = _summarize(year, variant.label, trades, day_rows)
            per_year_stats.append(stats)
            print(f"  {year}: days={stats.days:>4d}  trades={stats.trade_count:>4d}  "
                  f"win%={100.0*stats.win_trades/stats.trade_count if stats.trade_count else 0:>5.1f}  "
                  f"compound={stats.compound_pct:+.2f}%  "
                  f"worst_day={stats.worst_day_pct:+.2f}%  best_day={stats.best_day_pct:+.2f}%")

        # Combined compound is product of year factors (same convention as sweep).
        combined_eq = 1.0
        for s in per_year_stats:
            combined_eq *= 1.0 + s.compound_pct / 100.0
        combined = (combined_eq - 1.0) * 100.0
        worst_yr = min(s.compound_pct for s in per_year_stats)
        best_yr = max(s.compound_pct for s in per_year_stats)
        print(f"  combined: {combined:+.2f}%   worst_year={worst_yr:+.2f}%   best_year={best_yr:+.2f}%")

        # Persist per-variant artefacts
        _write_trades_csv(out_root / f"trades_{variant.label}.csv", all_trades)
        _write_days_csv(out_root / f"daily_{variant.label}.csv", all_days)
        per_variant_days[variant.label] = all_days
        per_variant_year_stats[variant.label] = per_year_stats

        for s in per_year_stats:
            row = s.to_row()
            row["orb_minutes"] = variant.orb_minutes
            row["volume_confirm"] = variant.require_volume_confirm
            row["rr_target"] = variant.rr_target
            all_stats_rows.append(row)
        all_stats_rows.append({
            "year": "combined",
            "variant": variant.label,
            "days": sum(s.days for s in per_year_stats),
            "trade_count": sum(s.trade_count for s in per_year_stats),
            "win_trades": sum(s.win_trades for s in per_year_stats),
            "loss_trades": sum(s.loss_trades for s in per_year_stats),
            "win_rate_pct": round(100.0 * sum(s.win_trades for s in per_year_stats)
                                  / max(1, sum(s.trade_count for s in per_year_stats)), 2),
            "compound_pct": round(combined, 3),
            "avg_trade_pct": round(
                sum(s.avg_trade_pct * s.trade_count for s in per_year_stats)
                / max(1, sum(s.trade_count for s in per_year_stats)), 4),
            "best_day_pct": round(max(s.best_day_pct for s in per_year_stats), 3),
            "worst_day_pct": round(min(s.worst_day_pct for s in per_year_stats), 3),
            "win_days": sum(s.win_days for s in per_year_stats),
            "loss_days": sum(s.loss_days for s in per_year_stats),
            "flat_days": sum(s.flat_days for s in per_year_stats),
            "orb_minutes": variant.orb_minutes,
            "volume_confirm": variant.require_volume_confirm,
            "rr_target": variant.rr_target,
        })

    # Write headline stats CSV
    _write_days_csv(out_root / "summary.csv", all_stats_rows)
    print(f"\nOutputs: {out_root.resolve()}")

    print("\n" + "=" * 76)
    print(" Summary (ranked by combined compound):")
    combined_rows = [r for r in all_stats_rows if r["year"] == "combined"]
    combined_rows.sort(key=lambda r: r["compound_pct"], reverse=True)
    for r in combined_rows:
        print(f"  {r['variant']:<18s}  combined={r['compound_pct']:+6.2f}%  "
              f"worst_day={r['worst_day_pct']:+.2f}%  trades={r['trade_count']:>4d}  "
              f"win%={r['win_rate_pct']:>5.1f}")

    if not args.no_plot:
        png = _plot_equity_curves(out_root, per_variant_days, per_variant_year_stats)
        print(f"\nDiagnostic PNG: {png}")
        psym = _plot_per_symbol_contribution(out_root, per_variant_days, args.symbols)
        if psym is not None:
            print(f"Per-symbol PNG: {psym}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

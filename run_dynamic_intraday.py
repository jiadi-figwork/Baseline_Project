"""run_dynamic_intraday.py — Compare five dynamic intraday strategies.

Strategies (all long-only, multi-flip per symbol per day, 1/50 equal-weight):
  ma_cross:    EMA(fast)/EMA(slow) crossover (default 9/21).  Enter long on
               fast-crosses-above-slow; exit on opposite cross / stop / EOD.
  donchian:    N-bar Donchian channel breakout (default 60-min).  Enter long
               on close > Donchian-N high; exit on close < Donchian-N low /
               stop / EOD.
  vwap_break:  Intraday cumulative VWAP.  Enter when close > VWAP with a
               volume-confirmation bar (vol > k * trailing avg, default 1.5x).
               Exit on close < VWAP / stop / EOD.
  vwap_rev:    z = (close - VWAP) / rolling_std.  Enter long when z drops
               below entry_z (default -2.0); exit when z rises back through
               exit_z (default -0.5) / stop / EOD.
  ma_donch:    Confluence: MA-cross trend filter + Donchian breakout.
               Enter long on a fresh Donchian-N upper-band break that occurs
               while EMA(fast) > EMA(slow).  Exit on close < Donchian-N low
               OR EMA(fast) <= EMA(slow), whichever fires first.

Conventions (match ORB / VWAP-rev for clean comparison):
  * Universe: stocks50 (50 large-cap US equities by ADV) by default.
  * 1-minute bars, RTH only (9:30 - 16:00 ET).
  * Multi-flip allowed: after a position closes, the same symbol can re-enter
    on the next signal that fires.  Only ONE open position per symbol at a
    time (no pyramiding).
  * 1/50 portfolio weight per symbol per day.  Per-symbol day return = sum
    of all closed-trade net P&L %s on that symbol that day.  Portfolio day
    return = mean of all 50 symbol day returns (no-trade names contribute 0).
  * EOD flatten: any position still open at 15:55 ET is closed at that bar's
    close (exit_reason="time_cutoff").
  * Hard stop: close < entry * (1 - stop_pct/100) → exit_reason="stop".

Outputs (under --out-dir, default results/results_dynamic_intraday):
  * trades_<strategy>.csv  — one row per trade
  * daily_<strategy>.csv   — one row per (year, date) with portfolio_return_pct
                              and per-symbol day P&L sums
  * summary.csv            — one row per (year, strategy)
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from run_ytd_universe_scanner import _find_csv, _load_symbol_data  # noqa: E402

DATA_DIRS = {
    "2023": Path("data/market_data_2023"),
    "2024": Path("data/market_data_2024"),
    "2025": Path("data/market_data_2025"),
    "2026": Path("data/market_data_2026_ytd"),
}

RTH_START = pd.Timedelta(hours=9, minutes=30)
RTH_END = pd.Timedelta(hours=16)
DEFAULT_COMMISSION_PCT = 0.00005
TRADING_DAYS_PER_YEAR = 252

# Stocks50 universe (matches run_orb_backtest.STOCKS_50_BY_ADV).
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


# ---------------------------------------------------------------------------
# Strategy config
# ---------------------------------------------------------------------------
@dataclass
class StrategyConfig:
    """Per-strategy parameters.  Each strategy reads only the fields it needs."""
    name: str                         # one of: ma_cross, donchian, vwap_break, vwap_rev
    label: str                        # output filename suffix
    # Universal knobs
    stop_pct: float = 0.5             # hard stop in %
    exit_minute_of_day: int = 15 * 60 + 55  # 15:55 ET
    warmup_minutes: int = 30
    # MA crossover knobs
    ma_fast: int = 9
    ma_slow: int = 21
    # Donchian knobs
    donchian_window: int = 60
    # VWAP breakout knobs
    vwap_break_volume_mult: float = 1.5
    vwap_break_volume_lookback: int = 20
    # VWAP-rev knobs
    vwap_rev_entry_z: float = -2.0
    vwap_rev_exit_z: float = -0.5
    vwap_rev_band_window: int = 30


@dataclass
class Trade:
    year: str
    date: str
    symbol: str
    strategy: str
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: str
    indicator_at_entry: float          # strategy-specific marker (e.g. cross delta, z)
    gross_pnl_pct: float
    net_pnl_pct: float                 # after both-sides commission


# ---------------------------------------------------------------------------
# Data loading (mirrors ORB / VWAP-rev)
# ---------------------------------------------------------------------------
def _load_universe(data_dir: Path, symbols: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for s in symbols:
        try:
            path = _find_csv(data_dir, s)
        except FileNotFoundError:
            continue
        out[s] = _load_symbol_data(path)
    if out:
        last_dates = [df.index.max().normalize() for df in out.values()]
        common_end = min(last_dates) + pd.Timedelta(hours=23, minutes=59, seconds=59)
        out = {s: df.loc[df.index <= common_end] for s, df in out.items()}
    return out


def _slice_rth(df: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    day = day.normalize()
    return df.loc[(df.index >= day + RTH_START) & (df.index <= day + RTH_END)]


# ---------------------------------------------------------------------------
# Strategy signal builders.
#
# Each strategy returns a tuple (entry_long, exit_long, indicator_series).
#   entry_long: pd.Series[bool] indexed by bar timestamp.  True = a fresh
#     long-entry is signaled on that bar's close.
#   exit_long:  pd.Series[bool] indexed by bar timestamp.  True = an open
#     long position should be closed at that bar's close.
#   indicator_series: pd.Series[float] indexed by bar timestamp — strategy-
#     specific value that we record for diagnostic purposes (e.g. cross gap,
#     distance from VWAP, z-score) at the moment of entry.
#
# A "fresh" entry means the gate just turned on (rising edge), so a long-
# trending day doesn't fire entries on every bar.
# ---------------------------------------------------------------------------
def _signals_ma_cross(bars: pd.DataFrame, cfg: StrategyConfig
                      ) -> tuple[pd.Series, pd.Series, pd.Series]:
    close = bars["Close"].astype(float)
    ema_fast = close.ewm(span=cfg.ma_fast, adjust=False).mean()
    ema_slow = close.ewm(span=cfg.ma_slow, adjust=False).mean()
    above = ema_fast > ema_slow
    # Fresh edges (use shift fill_value to avoid bool->object downcast warning)
    above_prev = above.shift(1, fill_value=False)
    entry = above & ~above_prev    # rising edge: cross above
    exit_ = ~above & above_prev    # falling edge: cross below
    indicator = (ema_fast - ema_slow) / close * 100.0  # gap in %
    return entry, exit_, indicator


def _signals_donchian(bars: pd.DataFrame, cfg: StrategyConfig
                      ) -> tuple[pd.Series, pd.Series, pd.Series]:
    close = bars["Close"].astype(float)
    high = bars["High"].astype(float)
    low = bars["Low"].astype(float)
    n = cfg.donchian_window
    # Channel uses lookback bars STRICTLY before current (shift(1)) so we
    # don't peek at the current bar's high/low.
    ch_high = high.rolling(n, min_periods=n).max().shift(1)
    ch_low = low.rolling(n, min_periods=n).min().shift(1)
    above = close > ch_high
    below = close < ch_low
    above_prev = above.shift(1, fill_value=False)
    entry = above & ~above_prev
    exit_ = below
    # indicator = how far above the prior high (in %)
    indicator = (close - ch_high) / ch_high * 100.0
    return entry, exit_, indicator


def _signals_vwap_break(bars: pd.DataFrame, cfg: StrategyConfig
                        ) -> tuple[pd.Series, pd.Series, pd.Series]:
    close = bars["Close"].astype(float)
    vol = bars["Volume"].astype(float)
    tp = (bars["High"] + bars["Low"] + bars["Close"]) / 3.0
    cum_pv = (tp * vol).cumsum()
    cum_v = vol.cumsum().replace(0.0, np.nan)
    vwap = cum_pv / cum_v
    above = close > vwap
    above_prev = above.shift(1, fill_value=False)
    fresh_break = above & ~above_prev
    # Volume confirmation: bar volume > k * trailing average
    vol_avg = vol.rolling(cfg.vwap_break_volume_lookback, min_periods=1).mean()
    vol_ok = vol >= cfg.vwap_break_volume_mult * vol_avg
    entry = fresh_break & vol_ok
    exit_ = ~above & above_prev    # close drops back below VWAP
    indicator = (close - vwap) / vwap * 100.0
    return entry, exit_, indicator


def _signals_vwap_rev(bars: pd.DataFrame, cfg: StrategyConfig
                      ) -> tuple[pd.Series, pd.Series, pd.Series]:
    close = bars["Close"].astype(float)
    vol = bars["Volume"].astype(float)
    tp = (bars["High"] + bars["Low"] + bars["Close"]) / 3.0
    cum_pv = (tp * vol).cumsum()
    cum_v = vol.cumsum().replace(0.0, np.nan)
    vwap = cum_pv / cum_v
    dev = close - vwap
    sigma = dev.rolling(cfg.vwap_rev_band_window,
                        min_periods=max(5, cfg.warmup_minutes // 2)).std()
    z = dev / sigma.replace(0.0, np.nan)
    below_entry = z < cfg.vwap_rev_entry_z
    above_exit = z > cfg.vwap_rev_exit_z
    below_prev = below_entry.shift(1, fill_value=False)
    entry = below_entry & ~below_prev
    exit_ = above_exit
    return entry, exit_, z


def _signals_ma_donch(bars: pd.DataFrame, cfg: StrategyConfig
                      ) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Confluence strategy: MA-cross *trend filter* + Donchian *breakout*.

    Entry  = Donchian fresh upper-band break  AND  EMA(fast) > EMA(slow)
    Exit   = close < Donchian lower band      OR   EMA(fast) <= EMA(slow)
    """
    close = bars["Close"].astype(float)
    high = bars["High"].astype(float)
    low = bars["Low"].astype(float)
    # MA filter
    ema_fast = close.ewm(span=cfg.ma_fast, adjust=False).mean()
    ema_slow = close.ewm(span=cfg.ma_slow, adjust=False).mean()
    ma_above = ema_fast > ema_slow
    # Donchian channel (use lookback STRICTLY before current bar)
    n = cfg.donchian_window
    ch_high = high.rolling(n, min_periods=n).max().shift(1)
    ch_low = low.rolling(n, min_periods=n).min().shift(1)
    above_ch = close > ch_high
    below_ch = close < ch_low
    # Fresh-break edge on the Donchian high
    above_ch_prev = above_ch.shift(1, fill_value=False)
    fresh_break = above_ch & ~above_ch_prev
    # Confluence: fresh break must occur while MA filter is on
    entry = fresh_break & ma_above
    # Exit if EITHER condition flips
    exit_ = below_ch | (~ma_above)
    # Indicator = % above the channel high (when above), useful for diagnostics
    indicator = (close - ch_high) / ch_high * 100.0
    return entry, exit_, indicator


SIGNAL_BUILDERS: dict[str, Callable[[pd.DataFrame, StrategyConfig],
                                     tuple[pd.Series, pd.Series, pd.Series]]] = {
    "ma_cross":   _signals_ma_cross,
    "donchian":   _signals_donchian,
    "vwap_break": _signals_vwap_break,
    "vwap_rev":   _signals_vwap_rev,
    "ma_donch":   _signals_ma_donch,
}


# ---------------------------------------------------------------------------
# Per-day, per-symbol multi-flip walker
# ---------------------------------------------------------------------------
def _run_day_symbol(
    day: pd.Timestamp,
    symbol: str,
    bars: pd.DataFrame,
    cfg: StrategyConfig,
    commission_pct: float,
) -> list[Trade]:
    if bars.empty or len(bars) < cfg.warmup_minutes + 5:
        return []
    day = day.normalize()
    exit_ts_cutoff = day + pd.Timedelta(minutes=cfg.exit_minute_of_day)
    warmup_ts = day + RTH_START + pd.Timedelta(minutes=cfg.warmup_minutes)

    signal_fn = SIGNAL_BUILDERS.get(cfg.name)
    if signal_fn is None:
        return []
    entry_series, exit_series, indicator_series = signal_fn(bars, cfg)

    trades: list[Trade] = []
    in_position = False
    entry_ts: pd.Timestamp | None = None
    entry_price: float | None = None
    indicator_at_entry: float = float("nan")
    stop_price: float = 0.0

    # Single forward walk.  Each minute: if not in position check entry; if
    # in position check exits.  The dual-state machine produces multiple
    # disjoint trades per day, no pyramiding.
    for ts, row in bars.iterrows():
        bar_close = float(row["Close"])
        bar_low = float(row["Low"])

        if not in_position:
            if ts < warmup_ts:
                continue
            if ts >= exit_ts_cutoff:
                break
            if bool(entry_series.loc[ts]) and pd.notna(bar_close) and bar_close > 0:
                in_position = True
                entry_ts = ts
                entry_price = bar_close
                stop_price = bar_close * (1.0 - cfg.stop_pct / 100.0)
                ind_val = indicator_series.loc[ts] if ts in indicator_series.index else np.nan
                indicator_at_entry = float(ind_val) if pd.notna(ind_val) else float("nan")
            continue

        # In position: priority is stop -> signal-exit -> time cutoff.
        exit_reason: str | None = None
        exit_price: float | None = None
        if bar_low <= stop_price:
            exit_reason = "stop"
            exit_price = stop_price
        elif bool(exit_series.loc[ts]):
            exit_reason = "signal"
            exit_price = bar_close
        elif ts >= exit_ts_cutoff:
            exit_reason = "time_cutoff"
            exit_price = bar_close

        if exit_reason is None:
            continue

        gross = (exit_price - entry_price) / entry_price
        net = gross - 2.0 * commission_pct
        trades.append(Trade(
            year="",
            date=day.strftime("%Y-%m-%d"),
            symbol=symbol,
            strategy=cfg.label,
            entry_time=entry_ts,
            entry_price=float(entry_price),
            exit_time=ts,
            exit_price=float(exit_price),
            exit_reason=exit_reason,
            indicator_at_entry=indicator_at_entry,
            gross_pnl_pct=gross * 100.0,
            net_pnl_pct=net * 100.0,
        ))
        in_position = False
        entry_ts = None
        entry_price = None
        if exit_reason == "time_cutoff":
            break

    # Catch-all: position still open at end of bars (rare — should be caught by cutoff)
    if in_position and entry_ts is not None and entry_price is not None:
        last_ts = bars.index[-1]
        last_close = float(bars.loc[last_ts, "Close"])
        gross = (last_close - entry_price) / entry_price
        net = gross - 2.0 * commission_pct
        trades.append(Trade(
            year="", date=day.strftime("%Y-%m-%d"), symbol=symbol, strategy=cfg.label,
            entry_time=entry_ts, entry_price=float(entry_price),
            exit_time=last_ts, exit_price=last_close, exit_reason="session_end",
            indicator_at_entry=indicator_at_entry,
            gross_pnl_pct=gross * 100.0, net_pnl_pct=net * 100.0,
        ))
    return trades


# ---------------------------------------------------------------------------
# Per-year runner
# ---------------------------------------------------------------------------
def _run_one_year(
    year: str,
    data_dir: Path,
    symbols: list[str],
    cfg: StrategyConfig,
    commission_pct: float,
) -> tuple[list[Trade], list[dict[str, Any]]]:
    symbol_data = _load_universe(data_dir, symbols)
    if not symbol_data:
        return [], []

    all_dates = sorted({d for df in symbol_data.values() for d in df.index.normalize().unique()})
    trades: list[Trade] = []
    day_rows: list[dict[str, Any]] = []

    for day in all_dates:
        per_symbol_ret: dict[str, float] = {s: 0.0 for s in symbols}
        for symbol in symbols:
            if symbol not in symbol_data:
                continue
            bars = _slice_rth(symbol_data[symbol], day)
            day_trades = _run_day_symbol(day, symbol, bars, cfg, commission_pct)
            for t in day_trades:
                t.year = year
                trades.append(t)
            per_symbol_ret[symbol] = sum(t.net_pnl_pct for t in day_trades)

        ret_pct = sum(per_symbol_ret.values()) / float(len(symbols)) if symbols else 0.0
        n_trades_today = sum(
            1 for t in trades if t.date == day.strftime("%Y-%m-%d") and t.year == year
        )
        day_rows.append({
            "year": year,
            "date": day.strftime("%Y-%m-%d"),
            "strategy": cfg.label,
            "portfolio_return_pct": round(ret_pct, 4),
            "trades_today": n_trades_today,
            **{f"{s}_ret_pct": round(per_symbol_ret.get(s, 0.0), 4) for s in symbols},
        })

    return trades, day_rows


# ---------------------------------------------------------------------------
# Summary stats
# ---------------------------------------------------------------------------
def _compound(returns_pct: list[float]) -> float:
    eq = 1.0
    for r in returns_pct:
        eq *= 1.0 + float(r) / 100.0
    return (eq - 1.0) * 100.0


def _ann_sharpe(returns_pct: list[float]) -> float:
    if len(returns_pct) < 2:
        return 0.0
    arr = pd.Series(returns_pct) / 100.0
    mu, sd = arr.mean(), arr.std(ddof=1)
    return float(mu / sd) * math.sqrt(TRADING_DAYS_PER_YEAR) if sd != 0 else 0.0


@dataclass
class YearStats:
    year: str
    strategy: str
    days: int = 0
    trade_count: int = 0
    win_trades: int = 0
    loss_trades: int = 0
    compound_pct: float = 0.0
    sharpe: float = 0.0
    avg_trade_pct: float = 0.0
    best_day_pct: float = 0.0
    worst_day_pct: float = 0.0
    win_days: int = 0
    loss_days: int = 0
    flat_days: int = 0


def _summarize(year: str, strategy_label: str,
               trades: list[Trade], day_rows: list[dict[str, Any]]) -> YearStats:
    s = YearStats(year=year, strategy=strategy_label, days=len(day_rows))
    rets = [float(r["portfolio_return_pct"]) for r in day_rows]
    if rets:
        s.compound_pct = _compound(rets)
        s.sharpe = _ann_sharpe(rets)
        s.best_day_pct = max(rets)
        s.worst_day_pct = min(rets)
        s.win_days = sum(1 for r in rets if r > 0)
        s.loss_days = sum(1 for r in rets if r < 0)
        s.flat_days = sum(1 for r in rets if r == 0)
    yr_trades = [t for t in trades if t.year == year]
    s.trade_count = len(yr_trades)
    s.win_trades = sum(1 for t in yr_trades if t.net_pnl_pct > 0)
    s.loss_trades = sum(1 for t in yr_trades if t.net_pnl_pct < 0)
    if yr_trades:
        s.avg_trade_pct = sum(t.net_pnl_pct for t in yr_trades) / float(len(yr_trades))
    return s


def _stats_to_row(s: YearStats) -> dict[str, Any]:
    return {
        "year": s.year, "strategy": s.strategy, "days": s.days,
        "trade_count": s.trade_count, "win_trades": s.win_trades, "loss_trades": s.loss_trades,
        "win_rate_pct": round(100.0 * s.win_trades / s.trade_count, 2)
            if s.trade_count else 0.0,
        "compound_pct": round(s.compound_pct, 3),
        "sharpe": round(s.sharpe, 3),
        "avg_trade_pct": round(s.avg_trade_pct, 4),
        "best_day_pct": round(s.best_day_pct, 3),
        "worst_day_pct": round(s.worst_day_pct, 3),
        "win_days": s.win_days, "loss_days": s.loss_days, "flat_days": s.flat_days,
    }


# ---------------------------------------------------------------------------
# CSV writers
# ---------------------------------------------------------------------------
def _write_trades_csv(path: Path, trades: list[Trade]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["year", "date", "symbol", "strategy", "entry_time", "entry_price",
              "exit_time", "exit_price", "exit_reason", "indicator_at_entry",
              "gross_pnl_pct", "net_pnl_pct"]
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
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                fields.append(k); seen.add(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Default strategies (vanilla parameter choices)
# ---------------------------------------------------------------------------
DEFAULT_STRATEGIES: list[StrategyConfig] = [
    StrategyConfig(name="ma_cross",   label="ma9x21",
                   warmup_minutes=30, ma_fast=9,  ma_slow=21),
    StrategyConfig(name="donchian",   label="donch60",
                   warmup_minutes=60, donchian_window=60),
    StrategyConfig(name="vwap_break", label="vwapbreak",
                   warmup_minutes=15,
                   vwap_break_volume_mult=1.5,
                   vwap_break_volume_lookback=20),
    StrategyConfig(name="vwap_rev",   label="vwaprev_z20",
                   warmup_minutes=15,
                   vwap_rev_entry_z=-2.0, vwap_rev_exit_z=-0.5,
                   vwap_rev_band_window=30),
    # MA-cross trend filter + Donchian breakout confluence.
    # Warmup must cover both the slow EMA and the Donchian window.
    StrategyConfig(name="ma_donch",   label="madonch9_60",
                   warmup_minutes=60,
                   ma_fast=9, ma_slow=21, donchian_window=60),
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=None,
                   help=f"Symbols to trade (default stocks50: 50 large-caps)")
    p.add_argument("--years", nargs="+", default=None)
    p.add_argument("--strategies", nargs="+", default=None,
                   choices=[s.label for s in DEFAULT_STRATEGIES],
                   help="Subset of strategy labels to run; default all 4.")
    p.add_argument("--commission-pct", type=float, default=DEFAULT_COMMISSION_PCT)
    p.add_argument("--out-dir", default="results/results_dynamic_intraday")
    p.add_argument("--no-plot", action="store_true",
                   help="Skip equity_curve.png generation")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    symbols = args.symbols or list(STOCKS_50_BY_ADV)

    if args.years is not None:
        active_years = {y: DATA_DIRS[y] for y in args.years if y in DATA_DIRS}
    else:
        active_years = {y: d for y, d in DATA_DIRS.items() if d.exists()}

    if args.strategies is not None:
        run_strategies = [s for s in DEFAULT_STRATEGIES if s.label in args.strategies]
    else:
        run_strategies = DEFAULT_STRATEGIES

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 86)
    print(f" Dynamic intraday backtest  N_universe={len(symbols)}  "
          f"years={list(active_years.keys())}  commission={args.commission_pct}")
    print(f" strategies={[s.label for s in run_strategies]}")
    print("=" * 86)

    all_stats_rows: list[dict[str, Any]] = []
    per_strategy_days: dict[str, list[dict[str, Any]]] = {}
    per_strategy_year_stats: dict[str, list[YearStats]] = {}

    for cfg in run_strategies:
        print(f"\n--- strategy: {cfg.label}  ({cfg.name}, warmup={cfg.warmup_minutes}m, stop={cfg.stop_pct}%)")
        all_trades: list[Trade] = []
        all_days: list[dict[str, Any]] = []
        per_year_stats: list[YearStats] = []
        for year, data_dir in active_years.items():
            trades, day_rows = _run_one_year(
                year=year, data_dir=data_dir, symbols=symbols,
                cfg=cfg, commission_pct=args.commission_pct,
            )
            all_trades.extend(trades)
            all_days.extend(day_rows)
            stats = _summarize(year, cfg.label, trades, day_rows)
            per_year_stats.append(stats)
            print(f"  {year}: days={stats.days:>4d}  trades={stats.trade_count:>6d}  "
                  f"win%={100.0*stats.win_trades/stats.trade_count if stats.trade_count else 0:>5.1f}  "
                  f"compound={stats.compound_pct:+.2f}%  "
                  f"sharpe={stats.sharpe:+.2f}  "
                  f"worst={stats.worst_day_pct:+.2f}%  best={stats.best_day_pct:+.2f}%")

        combined_eq = 1.0
        for s in per_year_stats:
            combined_eq *= 1.0 + s.compound_pct / 100.0
        combined = (combined_eq - 1.0) * 100.0
        worst_yr = min((s.compound_pct for s in per_year_stats), default=0.0)
        best_yr = max((s.compound_pct for s in per_year_stats), default=0.0)
        print(f"  combined: {combined:+.2f}%   worst_year={worst_yr:+.2f}%   best_year={best_yr:+.2f}%")

        _write_trades_csv(out_root / f"trades_{cfg.label}.csv", all_trades)
        _write_days_csv(out_root / f"daily_{cfg.label}.csv", all_days)

        per_strategy_days[cfg.label] = all_days
        per_strategy_year_stats[cfg.label] = per_year_stats

        for s in per_year_stats:
            row = _stats_to_row(s)
            all_stats_rows.append(row)
        all_stats_rows.append({
            "year": "combined", "strategy": cfg.label,
            "days": sum(s.days for s in per_year_stats),
            "trade_count": sum(s.trade_count for s in per_year_stats),
            "win_trades": sum(s.win_trades for s in per_year_stats),
            "loss_trades": sum(s.loss_trades for s in per_year_stats),
            "win_rate_pct": round(100.0 * sum(s.win_trades for s in per_year_stats)
                                  / max(1, sum(s.trade_count for s in per_year_stats)), 2),
            "compound_pct": round(combined, 3),
            "sharpe": round(sum(s.sharpe for s in per_year_stats) / max(1, len(per_year_stats)), 3),
            "avg_trade_pct": round(
                sum(s.avg_trade_pct * s.trade_count for s in per_year_stats)
                / max(1, sum(s.trade_count for s in per_year_stats)), 4),
            "best_day_pct": round(max((s.best_day_pct for s in per_year_stats), default=0.0), 3),
            "worst_day_pct": round(min((s.worst_day_pct for s in per_year_stats), default=0.0), 3),
            "win_days": sum(s.win_days for s in per_year_stats),
            "loss_days": sum(s.loss_days for s in per_year_stats),
            "flat_days": sum(s.flat_days for s in per_year_stats),
        })

    _write_days_csv(out_root / "summary.csv", all_stats_rows)
    print(f"\nOutputs: {out_root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

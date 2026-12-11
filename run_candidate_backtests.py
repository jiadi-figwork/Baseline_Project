"""run_candidate_backtests.py — VWAP reversion, gap, and narrow-range breakout.

Three strategy *families* that complement the scanner (trend-follow) and
ORB (breakout) we already have.  Each is long-only, intraday, on the same
6-sym ETF universe, and emits per-day portfolio returns in the exact
format that run_correlation_analysis.py consumes.

    Family          Philosophy                  Best regime
    --------------  --------------------------  ---------------------
    vwap            Intraday mean-reversion     Choppy / range-bound
    gap             Overnight gap plays         Open-to-close drift
    nr              Narrow-range breakout       Vol-expansion days

Usage
-----
    # run every built-in variant across 2025 + 2026
    python3 run_candidate_backtests.py

    # one family, all variants
    python3 run_candidate_backtests.py --family vwap

    # one specific variant
    python3 run_candidate_backtests.py --variant vwap_z15

    # tweak the universe
    python3 run_candidate_backtests.py --symbols XLK XLE XLV

Outputs land in results_candidates/ with the same
daily_<variant>.csv / trades_<variant>.csv / summary.csv layout that
results_orb/ uses, so the correlation script can point at either folder.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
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
    "2025": Path("data/market_data_2025"),
    "2026": Path("data/market_data_2026_ytd"),
}
RTH_START = pd.Timedelta(hours=9, minutes=30)
RTH_END = pd.Timedelta(hours=16)

DEFAULT_COMMISSION_PCT = 0.00005  # matches config.yaml


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _load_universe(data_dir: Path, symbols: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for s in symbols:
        try:
            path = _find_csv(data_dir, s)
        except FileNotFoundError:
            continue
        out[s] = _load_symbol_data(path)
    return out


def _slice_rth(df: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    day = day.normalize()
    start = day + RTH_START
    end = day + RTH_END
    return df.loc[(df.index >= start) & (df.index <= end)]


@dataclass
class Trade:
    year: str
    date: str
    symbol: str
    variant: str
    entry_time: pd.Timestamp
    entry_price: float
    stop_price: float
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: str
    gross_pnl_pct: float
    net_pnl_pct: float


def _trade_pct(entry: float, exit_: float, commission_pct: float) -> tuple[float, float]:
    gross = (exit_ - entry) / entry
    net = gross - 2.0 * commission_pct
    return gross * 100.0, net * 100.0


# ---------------------------------------------------------------------------
# Family #3 — Intraday VWAP mean reversion
# ---------------------------------------------------------------------------
#
# Build session-anchored VWAP from 09:30 each day.  Use the trailing
# stdev of (Close - VWAP) over `sigma_window` bars as the scale.  When
# Close drops z_threshold stdevs below VWAP, go long at the close.  Exit
# when Close crosses back above VWAP (mean-reversion target), or at the
# time cutoff, or if price falls stop_pct further below entry.
# ---------------------------------------------------------------------------

@dataclass
class VwapVariant:
    label: str
    z_threshold: float = 1.5
    sigma_window: int = 30
    warmup_minutes: int = 30       # don't trade before 10:00 to let VWAP settle
    exit_minute_of_day: int = 15 * 60 + 55
    stop_pct: float = 0.006        # hard stop below entry
    use_typical_price: bool = True # VWAP uses (H+L+C)/3 if True, else Close


def _vwap_series(bars: pd.DataFrame, typical: bool) -> pd.Series:
    price = (bars["High"] + bars["Low"] + bars["Close"]) / 3.0 if typical else bars["Close"]
    vol = bars["Volume"].replace(0.0, np.nan)
    cum_pv = (price * vol).cumsum()
    cum_v = vol.cumsum()
    vwap = cum_pv / cum_v
    return vwap.ffill().bfill()


def _run_vwap_one(day: pd.Timestamp, symbol: str, bars: pd.DataFrame,
                  variant: VwapVariant, commission_pct: float) -> Trade | None:
    if bars.empty:
        return None
    day = day.normalize()
    exit_cutoff = day + pd.Timedelta(minutes=variant.exit_minute_of_day)
    warmup_end = day + RTH_START + pd.Timedelta(minutes=variant.warmup_minutes)

    vwap = _vwap_series(bars, variant.use_typical_price)
    close = bars["Close"].astype(float)
    resid = close - vwap
    sigma = resid.rolling(variant.sigma_window, min_periods=variant.sigma_window).std()
    z = (close - vwap) / sigma

    # Find first bar after warmup where z <= -z_threshold
    eligible = bars.loc[(bars.index >= warmup_end) & (bars.index <= exit_cutoff)]
    entry_ts = None
    entry_price = None
    for ts, _row in eligible.iterrows():
        zv = z.loc[ts]
        if pd.isna(zv):
            continue
        if zv <= -variant.z_threshold:
            entry_ts = ts
            entry_price = float(close.loc[ts])
            break
    if entry_ts is None or entry_price is None:
        return None

    vwap_target = float(vwap.loc[entry_ts])
    stop_price = entry_price * (1.0 - variant.stop_pct)

    # Exit: cross back to VWAP (close >= vwap_curr) OR stop OR time cutoff.
    tail = bars.loc[bars.index > entry_ts]
    exit_ts = None; exit_price = None; exit_reason = None
    for ts, row in tail.iterrows():
        low = float(row["Low"])
        cls = float(row["Close"])
        cur_vwap = float(vwap.loc[ts])
        if low <= stop_price:
            exit_ts, exit_price, exit_reason = ts, stop_price, "stop"
            break
        if cls >= cur_vwap:
            exit_ts, exit_price, exit_reason = ts, cls, "vwap_reversion"
            break
        if ts >= exit_cutoff:
            exit_ts, exit_price, exit_reason = ts, cls, "time_cutoff"
            break
    if exit_ts is None:
        last_ts = tail.index[-1] if not tail.empty else entry_ts
        exit_ts = last_ts
        exit_price = float(bars.loc[last_ts, "Close"])
        exit_reason = "session_end"

    gross_pct, net_pct = _trade_pct(entry_price, exit_price, commission_pct)
    return Trade(
        year="", date=day.strftime("%Y-%m-%d"), symbol=symbol, variant=variant.label,
        entry_time=entry_ts, entry_price=entry_price,
        stop_price=stop_price,
        exit_time=exit_ts, exit_price=exit_price, exit_reason=exit_reason,
        gross_pnl_pct=gross_pct, net_pnl_pct=net_pct,
    )


# ---------------------------------------------------------------------------
# Family #4 — Overnight gap
# ---------------------------------------------------------------------------
#
# `gap_fade`   : Open < PrevClose * (1 - threshold) → buy at open, target
#                 midpoint back up to PrevClose, stop below entry, time exit.
# `gap_cont`   : Open > PrevClose * (1 + threshold) → buy at open expecting
#                 continuation, exit at time cutoff or stop below entry.
# Only one trade per (symbol, day) — the open fires at most once.
# ---------------------------------------------------------------------------

@dataclass
class GapVariant:
    label: str
    mode: str = "fade"            # "fade" (buy down-gaps) or "cont" (buy up-gaps)
    gap_threshold: float = 0.004  # 0.4% minimum gap to trigger
    exit_minute_of_day: int = 15 * 60 + 55
    stop_pct: float = 0.008
    partial_fill_frac: float = 0.5  # fade: exit when gap has retraced this fraction


def _prev_close_map(full_df: pd.DataFrame) -> dict[pd.Timestamp, float]:
    """Per calendar-day, return the last Close of the *previous* trading day."""
    # Take end-of-day close (last bar per trading date)
    by_date = full_df.groupby(full_df.index.normalize()).tail(1)[["Close"]]
    by_date.index = by_date.index.normalize()
    # Shift to get "previous" trading day's close
    prev_close = by_date["Close"].shift(1)
    return prev_close.dropna().to_dict()


def _run_gap_one(day: pd.Timestamp, symbol: str, bars: pd.DataFrame,
                 prev_close: float | None, variant: GapVariant,
                 commission_pct: float) -> Trade | None:
    if bars.empty or prev_close is None or prev_close <= 0:
        return None
    day = day.normalize()
    exit_cutoff = day + pd.Timedelta(minutes=variant.exit_minute_of_day)

    # First bar of the session = Open
    first = bars.iloc[0]
    open_price = float(first["Open"])
    gap_pct = (open_price - prev_close) / prev_close

    take_trade = False
    if variant.mode == "fade" and gap_pct <= -variant.gap_threshold:
        take_trade = True
    elif variant.mode == "cont" and gap_pct >= variant.gap_threshold:
        take_trade = True
    if not take_trade:
        return None

    entry_ts = bars.index[0]
    entry_price = open_price
    stop_price = entry_price * (1.0 - variant.stop_pct)

    if variant.mode == "fade":
        gap_abs = prev_close - open_price           # positive for down-gap
        target_price = open_price + variant.partial_fill_frac * gap_abs
    else:  # continuation — no explicit target, just ride to cutoff
        target_price = float("inf")

    tail = bars.iloc[1:]
    exit_ts = None; exit_price = None; exit_reason = None
    for ts, row in tail.iterrows():
        low = float(row["Low"]); high = float(row["High"]); cls = float(row["Close"])
        if low <= stop_price:
            exit_ts, exit_price, exit_reason = ts, stop_price, "stop"
            break
        if high >= target_price:
            exit_ts, exit_price, exit_reason = ts, target_price, "target"
            break
        if ts >= exit_cutoff:
            exit_ts, exit_price, exit_reason = ts, cls, "time_cutoff"
            break
    if exit_ts is None:
        last_ts = tail.index[-1] if not tail.empty else entry_ts
        exit_ts = last_ts
        exit_price = float(bars.loc[last_ts, "Close"])
        exit_reason = "session_end"

    gross_pct, net_pct = _trade_pct(entry_price, exit_price, commission_pct)
    return Trade(
        year="", date=day.strftime("%Y-%m-%d"), symbol=symbol, variant=variant.label,
        entry_time=entry_ts, entry_price=entry_price,
        stop_price=stop_price,
        exit_time=exit_ts, exit_price=exit_price, exit_reason=exit_reason,
        gross_pnl_pct=gross_pct, net_pnl_pct=net_pct,
    )


# ---------------------------------------------------------------------------
# Family #5 — Narrow-range breakout (NR4 / NR7)
# ---------------------------------------------------------------------------
#
# A trading day is "NRx" if its daily range is the smallest of the last
# x days.  On the NEXT trading day, enter long on the first bar whose
# Close prints above yesterday's High; stop = yesterday's Low; exit at
# cutoff or stop.  Long-only: ignore downside breaks.
# ---------------------------------------------------------------------------

@dataclass
class NrVariant:
    label: str
    window: int = 4
    exit_minute_of_day: int = 15 * 60 + 55


def _daily_hl(full_df: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar date: High/Low/Range."""
    g = full_df.groupby(full_df.index.normalize())
    hl = pd.DataFrame({
        "High": g["High"].max(),
        "Low":  g["Low"].min(),
    })
    hl["Range"] = hl["High"] - hl["Low"]
    hl.index = hl.index.normalize()
    return hl


def _nr_flags(daily_hl: pd.DataFrame, window: int) -> pd.Series:
    """True on day T if T.Range == min(day T range, ..., T-(window-1) range)."""
    ranges = daily_hl["Range"]
    rolling_min = ranges.rolling(window, min_periods=window).min()
    # A day qualifies when its range equals the rolling-min AND the rolling
    # window has actually filled (so we don't mark the very first days True).
    flag = (ranges == rolling_min) & ~rolling_min.isna()
    return flag


def _run_nr_one(day: pd.Timestamp, symbol: str, bars: pd.DataFrame,
                prev_day_high: float | None, prev_day_low: float | None,
                variant: NrVariant, commission_pct: float) -> Trade | None:
    if bars.empty or prev_day_high is None or prev_day_low is None:
        return None
    if not (prev_day_high > prev_day_low):
        return None
    day = day.normalize()
    exit_cutoff = day + pd.Timedelta(minutes=variant.exit_minute_of_day)

    # Find first bar where Close > prev_day_high.  Entry = that Close.
    entry_ts = None; entry_price = None
    for ts, row in bars.iterrows():
        if ts > exit_cutoff:
            break
        cls = float(row["Close"])
        if cls > prev_day_high:
            entry_ts = ts
            entry_price = cls
            break
    if entry_ts is None:
        return None

    stop_price = prev_day_low

    tail = bars.loc[bars.index > entry_ts]
    exit_ts = None; exit_price = None; exit_reason = None
    for ts, row in tail.iterrows():
        low = float(row["Low"]); cls = float(row["Close"])
        if low <= stop_price:
            exit_ts, exit_price, exit_reason = ts, stop_price, "stop"
            break
        if ts >= exit_cutoff:
            exit_ts, exit_price, exit_reason = ts, cls, "time_cutoff"
            break
    if exit_ts is None:
        last_ts = tail.index[-1] if not tail.empty else entry_ts
        exit_ts = last_ts
        exit_price = float(bars.loc[last_ts, "Close"])
        exit_reason = "session_end"

    gross_pct, net_pct = _trade_pct(entry_price, exit_price, commission_pct)
    return Trade(
        year="", date=day.strftime("%Y-%m-%d"), symbol=symbol, variant=variant.label,
        entry_time=entry_ts, entry_price=entry_price,
        stop_price=stop_price,
        exit_time=exit_ts, exit_price=exit_price, exit_reason=exit_reason,
        gross_pnl_pct=gross_pct, net_pnl_pct=net_pct,
    )


# ---------------------------------------------------------------------------
# Family runners (each builds & returns per-year trade + daily lists)
# ---------------------------------------------------------------------------

def _run_year_vwap(year: str, data_dir: Path, symbols: list[str],
                   variant: VwapVariant, commission_pct: float
                  ) -> tuple[list[Trade], list[dict[str, Any]]]:
    symbol_data = _load_universe(data_dir, symbols)
    if not symbol_data:
        return [], []
    all_dates = sorted({d for df in symbol_data.values() for d in df.index.normalize().unique()})
    trades: list[Trade] = []; days: list[dict[str, Any]] = []
    for day in all_dates:
        per_sym: dict[str, float] = {s: 0.0 for s in symbols}
        for symbol in symbols:
            if symbol not in symbol_data:
                continue
            bars = _slice_rth(symbol_data[symbol], day)
            t = _run_vwap_one(day, symbol, bars, variant, commission_pct)
            if t is None:
                continue
            t.year = year; trades.append(t)
            per_sym[symbol] = t.net_pnl_pct
        ret = sum(per_sym.values()) / float(len(symbols)) if symbols else 0.0
        days.append({"year": year, "date": day.strftime("%Y-%m-%d"),
                     "variant": variant.label,
                     "portfolio_return_pct": round(ret, 4),
                     "trades_today": sum(1 for v in per_sym.values() if v != 0.0),
                     **{f"{s}_ret_pct": round(per_sym.get(s, 0.0), 4) for s in symbols}})
    return trades, days


def _run_year_gap(year: str, data_dir: Path, symbols: list[str],
                  variant: GapVariant, commission_pct: float
                 ) -> tuple[list[Trade], list[dict[str, Any]]]:
    symbol_data = _load_universe(data_dir, symbols)
    if not symbol_data:
        return [], []
    prev_close_maps = {s: _prev_close_map(symbol_data[s]) for s in symbol_data}
    all_dates = sorted({d for df in symbol_data.values() for d in df.index.normalize().unique()})
    trades: list[Trade] = []; days: list[dict[str, Any]] = []
    for day in all_dates:
        per_sym: dict[str, float] = {s: 0.0 for s in symbols}
        for symbol in symbols:
            if symbol not in symbol_data:
                continue
            bars = _slice_rth(symbol_data[symbol], day)
            pc = prev_close_maps[symbol].get(day.normalize())
            t = _run_gap_one(day, symbol, bars, pc, variant, commission_pct)
            if t is None:
                continue
            t.year = year; trades.append(t)
            per_sym[symbol] = t.net_pnl_pct
        ret = sum(per_sym.values()) / float(len(symbols)) if symbols else 0.0
        days.append({"year": year, "date": day.strftime("%Y-%m-%d"),
                     "variant": variant.label,
                     "portfolio_return_pct": round(ret, 4),
                     "trades_today": sum(1 for v in per_sym.values() if v != 0.0),
                     **{f"{s}_ret_pct": round(per_sym.get(s, 0.0), 4) for s in symbols}})
    return trades, days


def _run_year_nr(year: str, data_dir: Path, symbols: list[str],
                 variant: NrVariant, commission_pct: float
                ) -> tuple[list[Trade], list[dict[str, Any]]]:
    symbol_data = _load_universe(data_dir, symbols)
    if not symbol_data:
        return [], []

    # Per-symbol daily H/L and NR flags
    daily_by_sym: dict[str, pd.DataFrame] = {s: _daily_hl(symbol_data[s]) for s in symbol_data}
    nr_flags = {s: _nr_flags(daily_by_sym[s], variant.window) for s in symbol_data}

    all_dates = sorted({d for df in symbol_data.values() for d in df.index.normalize().unique()})
    trades: list[Trade] = []; days: list[dict[str, Any]] = []

    # Map each date to the *previous* trading date (per symbol) so we can look
    # up the prior day's NR flag + range.
    for day in all_dates:
        per_sym: dict[str, float] = {s: 0.0 for s in symbols}
        for symbol in symbols:
            if symbol not in symbol_data:
                continue
            bars = _slice_rth(symbol_data[symbol], day)
            sym_daily = daily_by_sym[symbol]
            sym_flags = nr_flags[symbol]
            prior_days = sym_daily.loc[sym_daily.index < day.normalize()]
            if prior_days.empty:
                continue
            prev_day = prior_days.index[-1]
            if not bool(sym_flags.get(prev_day, False)):
                continue
            prev_hi = float(sym_daily.loc[prev_day, "High"])
            prev_lo = float(sym_daily.loc[prev_day, "Low"])
            t = _run_nr_one(day, symbol, bars, prev_hi, prev_lo, variant, commission_pct)
            if t is None:
                continue
            t.year = year; trades.append(t)
            per_sym[symbol] = t.net_pnl_pct
        ret = sum(per_sym.values()) / float(len(symbols)) if symbols else 0.0
        days.append({"year": year, "date": day.strftime("%Y-%m-%d"),
                     "variant": variant.label,
                     "portfolio_return_pct": round(ret, 4),
                     "trades_today": sum(1 for v in per_sym.values() if v != 0.0),
                     **{f"{s}_ret_pct": round(per_sym.get(s, 0.0), 4) for s in symbols}})
    return trades, days


# ---------------------------------------------------------------------------
# Output / summary helpers
# ---------------------------------------------------------------------------

def _compound(returns_pct: list[float]) -> float:
    eq = 1.0
    for r in returns_pct:
        eq *= 1.0 + float(r) / 100.0
    return (eq - 1.0) * 100.0


@dataclass
class YearStats:
    year: str; variant: str
    days: int = 0; trade_count: int = 0
    win_trades: int = 0; loss_trades: int = 0
    compound_pct: float = 0.0; avg_trade_pct: float = 0.0
    best_day_pct: float = 0.0; worst_day_pct: float = 0.0
    win_days: int = 0; loss_days: int = 0; flat_days: int = 0

    def to_row(self) -> dict[str, Any]:
        return {
            "year": self.year, "variant": self.variant,
            "days": self.days, "trade_count": self.trade_count,
            "win_trades": self.win_trades, "loss_trades": self.loss_trades,
            "win_rate_pct": round(100.0 * self.win_trades / self.trade_count, 2)
                if self.trade_count else 0.0,
            "compound_pct": round(self.compound_pct, 3),
            "avg_trade_pct": round(self.avg_trade_pct, 4),
            "best_day_pct": round(self.best_day_pct, 3),
            "worst_day_pct": round(self.worst_day_pct, 3),
            "win_days": self.win_days, "loss_days": self.loss_days,
            "flat_days": self.flat_days,
        }


def _summarize(year: str, variant: str, trades: list[Trade],
               day_rows: list[dict[str, Any]]) -> YearStats:
    s = YearStats(year=year, variant=variant)
    s.days = len(day_rows)
    returns = [float(r["portfolio_return_pct"]) for r in day_rows]
    if returns:
        s.compound_pct = _compound(returns)
        s.best_day_pct = max(returns); s.worst_day_pct = min(returns)
        s.win_days = sum(1 for r in returns if r > 0)
        s.loss_days = sum(1 for r in returns if r < 0)
        s.flat_days = sum(1 for r in returns if r == 0)
    yt = [t for t in trades if t.year == year]
    s.trade_count = len(yt)
    s.win_trades = sum(1 for t in yt if t.net_pnl_pct > 0)
    s.loss_trades = sum(1 for t in yt if t.net_pnl_pct < 0)
    if yt:
        s.avg_trade_pct = sum(t.net_pnl_pct for t in yt) / float(len(yt))
    return s


def _write_trades_csv(path: Path, trades: list[Trade]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["year", "date", "symbol", "variant", "entry_time", "entry_price",
              "stop_price", "exit_time", "exit_price", "exit_reason",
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
    fields: list[str] = []; seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                fields.append(k); seen.add(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Variant registry
# ---------------------------------------------------------------------------

VWAP_VARIANTS = [
    VwapVariant(label="vwap_z15", z_threshold=1.5, sigma_window=30),
    VwapVariant(label="vwap_z20", z_threshold=2.0, sigma_window=30),
    VwapVariant(label="vwap_z15_w60", z_threshold=1.5, sigma_window=60),
]

GAP_VARIANTS = [
    GapVariant(label="gap_fade_040", mode="fade", gap_threshold=0.004),
    GapVariant(label="gap_fade_060", mode="fade", gap_threshold=0.006),
    GapVariant(label="gap_cont_040", mode="cont", gap_threshold=0.004),
    GapVariant(label="gap_cont_060", mode="cont", gap_threshold=0.006),
]

NR_VARIANTS = [
    NrVariant(label="nr4", window=4),
    NrVariant(label="nr7", window=7),
]


FAMILY_VARIANTS = {
    "vwap": VWAP_VARIANTS,
    "gap":  GAP_VARIANTS,
    "nr":   NR_VARIANTS,
}

FAMILY_RUNNERS: dict[str, Callable[..., tuple[list[Trade], list[dict[str, Any]]]]] = {
    "vwap": _run_year_vwap,
    "gap":  _run_year_gap,
    "nr":   _run_year_nr,
}


def _family_of(variant_label: str) -> str:
    for fam, variants in FAMILY_VARIANTS.items():
        for v in variants:
            if v.label == variant_label:
                return fam
    raise KeyError(f"Unknown variant label {variant_label!r}")


def _variants_to_run(args: argparse.Namespace) -> list[tuple[str, Any]]:
    """Return [(family, variant_obj), ...] respecting --family / --variant flags."""
    if args.variant is not None:
        fam = _family_of(args.variant)
        v = next(v for v in FAMILY_VARIANTS[fam] if v.label == args.variant)
        return [(fam, v)]
    if args.family is not None:
        fam = args.family
        return [(fam, v) for v in FAMILY_VARIANTS[fam]]
    return [(fam, v) for fam, vs in FAMILY_VARIANTS.items() for v in vs]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=RECOMMENDED_UNIVERSE)
    p.add_argument("--family", choices=list(FAMILY_VARIANTS.keys()), default=None,
                   help="Run only one family (vwap / gap / nr). Default: all.")
    p.add_argument("--variant", default=None,
                   help="Run one specific variant by label (e.g. vwap_z15)")
    p.add_argument("--commission-pct", type=float, default=DEFAULT_COMMISSION_PCT)
    p.add_argument("--out-dir", default="results_candidates")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    out_root = Path(args.out_dir); out_root.mkdir(parents=True, exist_ok=True)

    to_run = _variants_to_run(args)

    print("=" * 76)
    print(f" Candidate backtests  universe={args.symbols}")
    print(f" years={list(DATA_DIRS.keys())}  commission={args.commission_pct}")
    print(f" variants={[v.label for _, v in to_run]}")
    print("=" * 76)

    all_summary_rows: list[dict[str, Any]] = []

    for family, variant in to_run:
        runner = FAMILY_RUNNERS[family]
        print(f"\n--- family={family}  variant={variant.label}")
        all_trades: list[Trade] = []
        all_days: list[dict[str, Any]] = []
        per_year: list[YearStats] = []
        for year, dd in DATA_DIRS.items():
            trades, day_rows = runner(
                year=year, data_dir=dd, symbols=args.symbols,
                variant=variant, commission_pct=args.commission_pct,
            )
            all_trades.extend(trades); all_days.extend(day_rows)
            stats = _summarize(year, variant.label, trades, day_rows)
            per_year.append(stats)
            print(f"  {year}: days={stats.days:>4d}  trades={stats.trade_count:>4d}  "
                  f"win%={100.0*stats.win_trades/stats.trade_count if stats.trade_count else 0:>5.1f}  "
                  f"compound={stats.compound_pct:+.2f}%  "
                  f"worst_day={stats.worst_day_pct:+.2f}%  "
                  f"best_day={stats.best_day_pct:+.2f}%")
        combined_eq = 1.0
        for s in per_year:
            combined_eq *= 1.0 + s.compound_pct / 100.0
        combined_pct = (combined_eq - 1.0) * 100.0
        worst_yr = min(s.compound_pct for s in per_year)
        best_yr = max(s.compound_pct for s in per_year)
        print(f"  combined: {combined_pct:+.2f}%   worst_year={worst_yr:+.2f}%   "
              f"best_year={best_yr:+.2f}%")

        _write_trades_csv(out_root / f"trades_{variant.label}.csv", all_trades)
        _write_days_csv(out_root / f"daily_{variant.label}.csv", all_days)

        for s in per_year:
            row = s.to_row(); row["family"] = family
            all_summary_rows.append(row)
        all_summary_rows.append({
            "year": "combined", "variant": variant.label, "family": family,
            "days": sum(s.days for s in per_year),
            "trade_count": sum(s.trade_count for s in per_year),
            "win_trades": sum(s.win_trades for s in per_year),
            "loss_trades": sum(s.loss_trades for s in per_year),
            "win_rate_pct": round(100.0 * sum(s.win_trades for s in per_year)
                                  / max(1, sum(s.trade_count for s in per_year)), 2),
            "compound_pct": round(combined_pct, 3),
            "avg_trade_pct": round(
                sum(s.avg_trade_pct * s.trade_count for s in per_year)
                / max(1, sum(s.trade_count for s in per_year)), 4),
            "best_day_pct": round(max(s.best_day_pct for s in per_year), 3),
            "worst_day_pct": round(min(s.worst_day_pct for s in per_year), 3),
            "win_days": sum(s.win_days for s in per_year),
            "loss_days": sum(s.loss_days for s in per_year),
            "flat_days": sum(s.flat_days for s in per_year),
        })

    _write_days_csv(out_root / "summary.csv", all_summary_rows)

    print("\n" + "=" * 76)
    print(" Summary (combined-year rows, ranked by compound):")
    combined_rows = [r for r in all_summary_rows if r["year"] == "combined"]
    combined_rows.sort(key=lambda r: r["compound_pct"], reverse=True)
    for r in combined_rows:
        print(f"  {r['family']:<6s} {r['variant']:<16s}  combined={r['compound_pct']:+6.2f}%  "
              f"worst_day={r['worst_day_pct']:+.2f}%  trades={r['trade_count']:>4d}  "
              f"win%={r['win_rate_pct']:>5.1f}")
    print(f"\nOutputs: {out_root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

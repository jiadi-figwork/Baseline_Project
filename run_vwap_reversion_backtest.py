"""run_vwap_reversion_backtest.py — Intraday VWAP-reversion sleeve.

Idea
----
Compute the intraday cumulative VWAP starting at 9:30 ET each session.
When the close of a 1-minute bar drops a tunable number of std-devs below
the intraday VWAP, that's an "extension" event — institutional flow has
walked away and microstructure has overshot.  Empirically, ETF prices
revert toward VWAP within minutes-to-hours, especially on liquid sector
names where dealer hedging keeps the spread tight.

Trade construction
------------------
Per (symbol, day):
1. Start at 9:30:  cumulative VWAP_t = sum(P*V) / sum(V) running over RTH bars.
2. dev_t = close_t - VWAP_t.   sigma_t = rolling std of dev over the last
   `band_window` minutes (default 30).
3. z_t = dev_t / sigma_t.
4. Wait until at least `warmup_minutes` (default 15) have elapsed so VWAP
   and sigma are statistically meaningful.
5. The first bar where z_t < entry_z fires a long entry at that bar's
   close.  No re-entry — one trade per name per day.
6. Exit on whichever fires first:
   • z_t crosses back through `exit_z` (default -0.5)  → 'revert'
   • close drops below entry * (1 - stop_pct/100)       → 'stop'
   • clock reaches 15:55 ET                             → 'time_cutoff'
   • last available bar of the session                  → 'session_end'

This is the contrarian counterpart to ORB:  ORB rides momentum out of
the opening box, VWAP-rev fades the move once it has stretched too far
from the day's mean.  By construction, days where ORB succeeds (clean
trend continuation) should be days where VWAP-rev sees few entries (z
stays in [-2, +2]) — they trade non-overlapping intraday regimes.

Daily P&L convention (matches ORB exactly)
------------------------------------------
* Per-symbol daily return = trade net pnl pct (or 0% if no trade).
* Portfolio return = mean across the universe (so a no-trade name
  contributes 0%, identical to ORB equal-weighted convention).

Outputs (under `--out-dir`, default results_vwap_14sym)
-------------------------------------------------------
* trades_<variant>.csv             — one row per trade
* daily_<variant>.csv              — one row per (year, date) with
                                     portfolio_return_pct + per-symbol cols
* summary.csv                      — per (year, variant) headline stats
* equity_curve.png                 — visual: cumulative equity vs day,
                                     all variants stacked, with per-year
                                     compound annotations
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from run_ytd_universe_scanner import (  # noqa: E402
    _find_csv,
    _load_symbol_data,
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
RTH_START = pd.Timedelta(hours=9, minutes=30)
RTH_END = pd.Timedelta(hours=16)

DEFAULT_UNIVERSE_14 = [
    "XLK", "XLE", "XLV", "XLY",
    "XLF", "XLI", "XLB", "XLU",
    "XLP", "XLRE", "XLC",
    "GLD", "SPY", "QQQ",
]
DEFAULT_COMMISSION_PCT = 0.00005
TRADING_DAYS_PER_YEAR = 252


# ---------------------------------------------------------------------------
# Variant + Trade dataclasses
# ---------------------------------------------------------------------------
@dataclass
class Variant:
    label: str
    entry_z: float = -2.0           # buy when z drops below this
    exit_z:  float = -0.5           # exit when z rises back above this
    band_window: int = 30           # rolling std window in minutes
    warmup_minutes: int = 15        # don't enter before this many RTH minutes
    stop_pct: float = 0.5           # hard stop in %, from entry
    exit_minute_of_day: int = 15 * 60 + 55   # 15:55 ET = 955 min into session
    # Optional: only take entries whose dev / VWAP exceeds this %, in addition
    # to the z gate.  Filters out days where everything is so quiet that even
    # a -2σ extension is just noise.  0 = no gate.
    min_dev_pct: float = 0.0


@dataclass
class VwapTrade:
    year: str
    date: str
    symbol: str
    variant: str
    entry_time: pd.Timestamp
    entry_price: float
    entry_z: float
    entry_dev_pct: float
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: str
    gross_pnl_pct: float
    net_pnl_pct: float


# ---------------------------------------------------------------------------
# Data loading (mirrors ORB)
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
    start = day + RTH_START
    end = day + RTH_END
    return df.loc[(df.index >= start) & (df.index <= end)]


# ---------------------------------------------------------------------------
# Per-(symbol, day) signal + trade
# ---------------------------------------------------------------------------
def _run_day(
    day: pd.Timestamp,
    symbol: str,
    bars: pd.DataFrame,
    variant: Variant,
    commission_pct: float,
) -> VwapTrade | None:
    if bars.empty or len(bars) < variant.warmup_minutes + 5:
        return None

    day = day.normalize()
    exit_ts_cutoff = day + pd.Timedelta(minutes=variant.exit_minute_of_day)

    # Build typical price (OHLC mean is a fine proxy for the "price" used in
    # VWAP).  The textbook is (H+L+C)/3 — we use that.
    tp = (bars["High"] + bars["Low"] + bars["Close"]) / 3.0
    vol = bars["Volume"].astype(float)
    pv = tp * vol
    cum_pv = pv.cumsum()
    cum_v = vol.cumsum().replace(0.0, np.nan)
    vwap = cum_pv / cum_v

    close = bars["Close"].astype(float)
    dev = close - vwap

    # Rolling std (in price units) over the last `band_window` minutes.
    # min_periods = warmup so the first sigma reading has enough sample.
    sigma = dev.rolling(variant.band_window,
                        min_periods=max(5, variant.warmup_minutes // 2)).std()
    z = dev / sigma.replace(0.0, np.nan)

    # Find the first bar at or after warmup where z drops below entry_z.
    warmup_ts = day + RTH_START + pd.Timedelta(minutes=variant.warmup_minutes)
    candidate = bars.loc[bars.index >= warmup_ts]

    entry_ts: pd.Timestamp | None = None
    entry_price: float | None = None
    entry_z_val: float | None = None
    entry_dev_pct: float | None = None
    for ts, _row in candidate.iterrows():
        if ts > exit_ts_cutoff:
            break
        z_val = z.loc[ts]
        if pd.isna(z_val):
            continue
        if z_val >= variant.entry_z:
            continue
        # min_dev_pct gate
        dev_pct = (close.loc[ts] / vwap.loc[ts] - 1.0) * 100.0
        if abs(dev_pct) < variant.min_dev_pct:
            continue
        entry_ts = ts
        entry_price = float(close.loc[ts])
        entry_z_val = float(z_val)
        entry_dev_pct = float(dev_pct)
        break

    if entry_ts is None or entry_price is None:
        return None

    stop_price = entry_price * (1.0 - variant.stop_pct / 100.0)

    # Walk forward bar by bar after entry.
    tail = bars.loc[bars.index > entry_ts]
    exit_ts: pd.Timestamp | None = None
    exit_price: float | None = None
    exit_reason: str = ""
    for ts, row in tail.iterrows():
        bar_low = float(row["Low"])
        bar_close = float(row["Close"])
        if bar_low <= stop_price:
            exit_ts, exit_price, exit_reason = ts, stop_price, "stop"
            break
        z_val = z.loc[ts] if ts in z.index else np.nan
        if pd.notna(z_val) and z_val > variant.exit_z:
            exit_ts, exit_price, exit_reason = ts, bar_close, "revert"
            break
        if ts >= exit_ts_cutoff:
            exit_ts, exit_price, exit_reason = ts, bar_close, "time_cutoff"
            break

    if exit_ts is None:
        last_ts = tail.index[-1] if not tail.empty else entry_ts
        last_close = float(bars.loc[last_ts, "Close"])
        exit_ts, exit_price, exit_reason = last_ts, last_close, "session_end"

    gross = (exit_price - entry_price) / entry_price
    net = gross - 2.0 * commission_pct

    return VwapTrade(
        year="",
        date=day.strftime("%Y-%m-%d"),
        symbol=symbol,
        variant=variant.label,
        entry_time=entry_ts,
        entry_price=entry_price,
        entry_z=float(entry_z_val) if entry_z_val is not None else float("nan"),
        entry_dev_pct=float(entry_dev_pct) if entry_dev_pct is not None else float("nan"),
        exit_time=exit_ts,
        exit_price=exit_price,
        exit_reason=exit_reason,
        gross_pnl_pct=gross * 100.0,
        net_pnl_pct=net * 100.0,
    )


def _run_one_year(
    year: str,
    data_dir: Path,
    symbols: list[str],
    variant: Variant,
    commission_pct: float,
) -> tuple[list[VwapTrade], list[dict[str, Any]]]:
    symbol_data = _load_universe(data_dir, symbols)
    if not symbol_data:
        return [], []

    all_dates = sorted({d for df in symbol_data.values() for d in df.index.normalize().unique()})
    trades: list[VwapTrade] = []
    day_rows: list[dict[str, Any]] = []

    for day in all_dates:
        per_symbol_ret: dict[str, float] = {s: 0.0 for s in symbols}
        for symbol in symbols:
            if symbol not in symbol_data:
                continue
            bars = _slice_rth(symbol_data[symbol], day)
            t = _run_day(day, symbol, bars, variant, commission_pct)
            if t is None:
                continue
            t.year = year
            trades.append(t)
            per_symbol_ret[symbol] = t.net_pnl_pct

        if symbols:
            ret_pct = sum(per_symbol_ret.values()) / float(len(symbols))
        else:
            ret_pct = 0.0
        day_rows.append({
            "year": year,
            "date": day.strftime("%Y-%m-%d"),
            "variant": variant.label,
            "portfolio_return_pct": round(ret_pct, 4),
            "trades_today": sum(1 for v in per_symbol_ret.values() if v != 0.0),
            **{f"{s}_ret_pct": round(per_symbol_ret.get(s, 0.0), 4) for s in symbols},
        })

    return trades, day_rows


# ---------------------------------------------------------------------------
# Stats helpers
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
    if sd == 0:
        return 0.0
    return float(mu / sd) * math.sqrt(TRADING_DAYS_PER_YEAR)


@dataclass
class YearStats:
    year: str
    variant: str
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
            "sharpe": round(self.sharpe, 3),
            "avg_trade_pct": round(self.avg_trade_pct, 4),
            "best_day_pct": round(self.best_day_pct, 3),
            "worst_day_pct": round(self.worst_day_pct, 3),
            "win_days": self.win_days,
            "loss_days": self.loss_days,
            "flat_days": self.flat_days,
        }


def _summarize(year: str, variant: str, trades: list[VwapTrade], day_rows: list[dict[str, Any]]) -> YearStats:
    s = YearStats(year=year, variant=variant)
    s.days = len(day_rows)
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


# ---------------------------------------------------------------------------
# CSV writers
# ---------------------------------------------------------------------------
def _write_trades_csv(path: Path, trades: list[VwapTrade]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "year", "date", "symbol", "variant",
        "entry_time", "entry_price", "entry_z", "entry_dev_pct",
        "exit_time", "exit_price", "exit_reason",
        "gross_pnl_pct", "net_pnl_pct",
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
# Visualization
# ---------------------------------------------------------------------------
def _plot_equity_curves(out_root: Path,
                        per_variant_days: dict[str, list[dict[str, Any]]],
                        per_variant_year_stats: dict[str, list[YearStats]]) -> Path:
    """Build one PNG with 2 panels:
       (top)    cumulative equity over time, one line per variant
       (bottom) per-year compound bar chart, grouped by variant
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = out_root / "equity_curve.png"

    if not per_variant_days:
        return out_path

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9),
                                   gridspec_kw={"height_ratios": [3, 2]})

    # ---- Top panel: cumulative equity curves
    for variant_label, day_rows in per_variant_days.items():
        if not day_rows:
            continue
        df = pd.DataFrame(day_rows)
        df["date_dt"] = pd.to_datetime(df["date"])
        df = df.sort_values("date_dt").reset_index(drop=True)
        df["eq"] = (1.0 + df["portfolio_return_pct"] / 100.0).cumprod()
        ax1.plot(df["date_dt"], df["eq"], label=variant_label, linewidth=1.5)

    ax1.axhline(1.0, color="#888", linewidth=0.7, linestyle="--")
    ax1.set_title("VWAP-reversion sleeves — cumulative equity (start = 1.00)")
    ax1.set_ylabel("Equity index")
    ax1.legend(loc="best", fontsize=9, ncol=2)
    ax1.grid(True, alpha=0.3)

    # ---- Bottom panel: per-year compound bars
    variants = list(per_variant_year_stats.keys())
    years = sorted({s.year for v in variants for s in per_variant_year_stats[v]})
    width = 0.8 / max(1, len(variants))
    x_base = np.arange(len(years))
    for i, variant_label in enumerate(variants):
        stats_list = per_variant_year_stats[variant_label]
        by_year = {s.year: s.compound_pct for s in stats_list}
        ys = [by_year.get(y, 0.0) for y in years]
        ax2.bar(x_base + i * width - 0.4 + width / 2,
                ys, width=width, label=variant_label)

    ax2.axhline(0.0, color="#444", linewidth=0.7)
    ax2.set_xticks(x_base)
    ax2.set_xticklabels(years)
    ax2.set_title("Per-year compound return (%)")
    ax2.set_ylabel("Compound return (%)")
    ax2.legend(loc="best", fontsize=9, ncol=2)
    ax2.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Default variant set
# ---------------------------------------------------------------------------
DEFAULT_VARIANTS = [
    Variant(label="vwap_z20",         entry_z=-2.0, exit_z=-0.5, band_window=30),
    Variant(label="vwap_z15",         entry_z=-1.5, exit_z=-0.3, band_window=30),
    Variant(label="vwap_z25",         entry_z=-2.5, exit_z=-0.5, band_window=30),
    Variant(label="vwap_z20_w60",     entry_z=-2.0, exit_z=-0.5, band_window=60),
    Variant(label="vwap_z20_dev05",   entry_z=-2.0, exit_z=-0.5, band_window=30, min_dev_pct=0.5),
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=DEFAULT_UNIVERSE_14,
                   help=f"Symbols to trade (default 14: {' '.join(DEFAULT_UNIVERSE_14)})")
    p.add_argument("--years", nargs="+", default=None,
                   help=("Subset of years to run from DATA_DIRS catalog "
                         f"(available: {' '.join(DATA_DIRS.keys())}). "
                         "Default: every year whose data folder exists on disk."))
    p.add_argument("--variant", default=None,
                   help="Run a single named variant (default: run all built-ins)")
    p.add_argument("--entry-z", type=float, default=None)
    p.add_argument("--exit-z", type=float, default=None)
    p.add_argument("--band-window", type=int, default=None)
    p.add_argument("--stop-pct", type=float, default=None)
    p.add_argument("--commission-pct", type=float, default=DEFAULT_COMMISSION_PCT)
    p.add_argument("--out-dir", default="results_vwap_14sym",
                   help="Output directory for per-variant CSVs and equity_curve.png")
    p.add_argument("--no-plot", action="store_true",
                   help="Skip equity_curve.png generation")
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    # Resolve variants
    if args.variant is not None:
        v = Variant(label=args.variant)
        if args.entry_z is not None:    v.entry_z = args.entry_z
        if args.exit_z  is not None:    v.exit_z = args.exit_z
        if args.band_window is not None: v.band_window = args.band_window
        if args.stop_pct is not None:   v.stop_pct = args.stop_pct
        variants = [v]
    else:
        variants = DEFAULT_VARIANTS

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.years is not None:
        active_years = {y: DATA_DIRS[y] for y in args.years if y in DATA_DIRS}
        missing = [y for y in args.years if y not in DATA_DIRS]
        if missing:
            print(f"WARN: requested years not in DATA_DIRS catalog: {missing}")
    else:
        active_years = {y: d for y, d in DATA_DIRS.items() if d.exists()}

    print("=" * 76)
    print(f" VWAP-reversion backtest  universe={args.symbols}  N={len(args.symbols)}")
    print(f" years={list(active_years.keys())}  commission={args.commission_pct}")
    print(f" variants={[v.label for v in variants]}")
    print("=" * 76)

    all_stats_rows: list[dict[str, Any]] = []
    per_variant_days: dict[str, list[dict[str, Any]]] = {}
    per_variant_year_stats: dict[str, list[YearStats]] = {}

    for variant in variants:
        print(f"\n--- variant: {variant.label} "
              f"(entry_z={variant.entry_z}  exit_z={variant.exit_z}  "
              f"win={variant.band_window}  stop%={variant.stop_pct})")
        all_trades: list[VwapTrade] = []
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
            print(f"  {year}: days={stats.days:>4d}  trades={stats.trade_count:>5d}  "
                  f"win%={100.0*stats.win_trades/stats.trade_count if stats.trade_count else 0:>5.1f}  "
                  f"compound={stats.compound_pct:+.2f}%  "
                  f"sharpe={stats.sharpe:+.2f}  "
                  f"worst={stats.worst_day_pct:+.2f}%  best={stats.best_day_pct:+.2f}%")

        combined_eq = 1.0
        for s in per_year_stats:
            combined_eq *= 1.0 + s.compound_pct / 100.0
        combined = (combined_eq - 1.0) * 100.0
        worst_yr = min(s.compound_pct for s in per_year_stats) if per_year_stats else 0.0
        best_yr = max(s.compound_pct for s in per_year_stats) if per_year_stats else 0.0
        print(f"  combined: {combined:+.2f}%   worst_year={worst_yr:+.2f}%   best_year={best_yr:+.2f}%")

        _write_trades_csv(out_root / f"trades_{variant.label}.csv", all_trades)
        _write_days_csv(out_root / f"daily_{variant.label}.csv", all_days)

        per_variant_days[variant.label] = all_days
        per_variant_year_stats[variant.label] = per_year_stats

        for s in per_year_stats:
            row = s.to_row()
            row["entry_z"] = variant.entry_z
            row["exit_z"] = variant.exit_z
            row["band_window"] = variant.band_window
            row["stop_pct"] = variant.stop_pct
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
            "sharpe": round(sum(s.sharpe for s in per_year_stats) / max(1, len(per_year_stats)), 3),
            "avg_trade_pct": round(
                sum(s.avg_trade_pct * s.trade_count for s in per_year_stats)
                / max(1, sum(s.trade_count for s in per_year_stats)), 4),
            "best_day_pct": round(max((s.best_day_pct for s in per_year_stats), default=0.0), 3),
            "worst_day_pct": round(min((s.worst_day_pct for s in per_year_stats), default=0.0), 3),
            "win_days": sum(s.win_days for s in per_year_stats),
            "loss_days": sum(s.loss_days for s in per_year_stats),
            "flat_days": sum(s.flat_days for s in per_year_stats),
            "entry_z": variant.entry_z,
            "exit_z": variant.exit_z,
            "band_window": variant.band_window,
            "stop_pct": variant.stop_pct,
        })

    _write_days_csv(out_root / "summary.csv", all_stats_rows)
    print(f"\nOutputs: {out_root.resolve()}")

    print("\n" + "=" * 76)
    print(" Summary (ranked by combined compound):")
    combined_rows = [r for r in all_stats_rows if r["year"] == "combined"]
    combined_rows.sort(key=lambda r: r["compound_pct"], reverse=True)
    for r in combined_rows:
        print(f"  {r['variant']:<22s}  combined={r['compound_pct']:+6.2f}%  "
              f"sharpe={r['sharpe']:+.2f}  worst_day={r['worst_day_pct']:+.2f}%  "
              f"trades={r['trade_count']:>5d}  win%={r['win_rate_pct']:>5.1f}")

    if not args.no_plot:
        png_path = _plot_equity_curves(out_root, per_variant_days, per_variant_year_stats)
        print(f"\nEquity-curve PNG: {png_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

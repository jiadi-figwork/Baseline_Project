"""run_ibs_backtest.py — Internal Bar Strength (IBS) mean-reversion sleeve.

Daily IBS = (close - low) / (high - low).  Reading: 0 means the close
sits at the day's low; 1 means it pinned the high.  Empirical fact —
documented widely on equity ETFs — that days closing near the low have a
positive 1-day forward return on average (mean reversion / oversold
bounce).

Strategy
--------
For each calendar day T-1, compute IBS_{T-1} per symbol.  Buy at the
close of T-1 every symbol with IBS_{T-1} ≤ threshold; hold a single
calendar day; sell at the close of T.  Equal weight per name.  No
look-ahead — we only use the close that's already happened.

Variants
--------
* ibs_th20         buy on close if IBS < 0.20  (textbook)
* ibs_th30         buy on close if IBS < 0.30  (more trades)
* ibs_th15         buy on close if IBS < 0.15  (stricter)
* ibs_top3         daily rank IBS ascending, buy 3 lowest each night
* ibs_top5         daily rank IBS ascending, buy 5 lowest each night
* ibs_th20_filt    threshold + 200d uptrend filter (close > 200d MA)

Why this is uncorrelated with our other sleeves
-----------------------------------------------
* Scanner / ORB are intraday breakouts on single names — opposite of
  mean-reversion.
* XSM ranks on N-day momentum — IBS ranks on 1-bar reversal — different
  signal source, different turnover.

Daily P&L convention (matches ORB/XSM/scanner)
----------------------------------------------
* Per-symbol forward return on day T = close_T / close_{T-1} − 1, only
  applied to symbols that triggered a buy (IBS_{T-1} ≤ threshold).
* Portfolio return per day = mean over the *traded* names that day.
* Symbols that didn't trigger contribute 0%.
* Subtract 2 × commission_pct on every traded leg.

Usage
-----
    python3 run_ibs_backtest.py
    python3 run_ibs_backtest.py --years 2023 2024 2025 2026
    python3 run_ibs_backtest.py --variant ibs_th20 --threshold 0.20
    python3 run_ibs_backtest.py --symbols XLK XLF SPY GLD
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

DEFAULT_UNIVERSE = [
    "XLK", "XLE", "XLV", "XLY",
    "XLF", "XLI", "XLB", "XLU",
    "XLP", "XLRE", "XLC",
    "GLD", "SPY", "QQQ",
]
DEFAULT_COMMISSION_PCT = 0.00005
TRADING_DAYS_PER_YEAR = 252


@dataclass
class Variant:
    label: str
    threshold: float = 0.20            # buy if IBS < threshold (None for top_n mode)
    top_n: int | None = None           # if set, ignore threshold and buy lowest-IBS top_n names
    trend_ma_window: int | None = None # require close > N-day SMA to take the trade


@dataclass
class IbsTrade:
    year: str
    date: str           # exit date
    symbol: str
    variant: str
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    ibs_at_entry: float
    gross_pnl_pct: float
    net_pnl_pct: float


def _load_universe(data_dir: Path, symbols: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for s in symbols:
        try:
            path = _find_csv(data_dir, s)
        except FileNotFoundError:
            continue
        out[s] = _load_symbol_data(path)
    if not out:
        return out
    last_dates = [df.index.max().normalize() for df in out.values()]
    common_end = min(last_dates) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    return {s: df.loc[df.index <= common_end] for s, df in out.items()}


def _slice_rth(df: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    day = day.normalize()
    start = day + RTH_START
    end = day + RTH_END
    return df.loc[(df.index >= start) & (df.index <= end)]


def _daily_ohlc(symbol_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for symbol, df in symbol_data.items():
        all_dates = df.index.normalize().unique()
        for d in all_dates:
            slice_ = _slice_rth(df, d)
            if slice_.empty:
                continue
            rows.append({
                "date": d,
                "symbol": symbol,
                "Open": float(slice_["Open"].iloc[0]),
                "High": float(slice_["High"].max()),
                "Low": float(slice_["Low"].min()),
                "Close": float(slice_["Close"].iloc[-1]),
                "open_time": slice_.index[0],
                "close_time": slice_.index[-1],
            })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _run_one_year(
    year: str,
    data_dir: Path,
    symbols: list[str],
    variant: Variant,
    commission_pct: float,
) -> tuple[list[IbsTrade], list[dict[str, Any]]]:
    symbol_data = _load_universe(data_dir, symbols)
    if not symbol_data:
        return [], []

    daily = _daily_ohlc(symbol_data)
    if daily.empty:
        return [], []

    closes = daily["Close"].unstack("symbol")
    highs = daily["High"].unstack("symbol")
    lows = daily["Low"].unstack("symbol")
    close_times = daily["close_time"].unstack("symbol")

    # IBS_t = (close_t - low_t) / (high_t - low_t).  Days where high == low
    # produce NaN; keep them as NaN so they don't trigger a buy.
    rng = (highs - lows).replace(0.0, pd.NA)
    ibs = (closes - lows) / rng
    ibs = ibs.astype(float)

    # The signal at end of day T-1 controls what we buy at close T-1 to
    # hold into close T.  Shift by 1 row so that "ibs_signal[T] = ibs[T-1]"
    # — this avoids look-ahead.
    ibs_signal = ibs.shift(1)

    # Optional: require close > N-day SMA as an "uptrend filter".  Computed
    # on shifted close so we use yesterday's MA against yesterday's close.
    trend_filter: pd.DataFrame | None = None
    if variant.trend_ma_window:
        ma = closes.rolling(variant.trend_ma_window, min_periods=variant.trend_ma_window).mean()
        prev_close = closes.shift(1)
        prev_ma = ma.shift(1)
        trend_filter = (prev_close > prev_ma)

    if variant.top_n is not None:
        # Daily rank by ascending IBS_signal — pick the lowest top_n
        ranks = ibs_signal.rank(axis=1, method="min", ascending=True)
        long_mask = (ranks <= variant.top_n) & ibs_signal.notna()
    else:
        long_mask = ibs_signal < variant.threshold

    if trend_filter is not None:
        long_mask = long_mask & trend_filter.fillna(False)

    per_sym_ret = closes.pct_change()
    valid = ibs_signal.notna().any(axis=1)

    trades: list[IbsTrade] = []
    day_rows: list[dict[str, Any]] = []

    for day in closes.index:
        per_symbol_ret_dict: dict[str, float] = {s: 0.0 for s in symbols}
        traded_today: list[str] = []
        if not valid.loc[day]:
            day_rows.append({
                "year": year,
                "date": day.strftime("%Y-%m-%d"),
                "variant": variant.label,
                "portfolio_return_pct": 0.0,
                "trades_today": 0,
                "n_traded_names": 0,
                **{f"{s}_ret_pct": 0.0 for s in symbols},
            })
            continue

        for s in symbols:
            if s not in long_mask.columns or s not in per_sym_ret.columns:
                continue
            if not bool(long_mask.loc[day, s]):
                continue
            day_ret = per_sym_ret.loc[day, s]
            if pd.isna(day_ret):
                continue
            gross = float(day_ret)
            net = gross - 2.0 * commission_pct
            per_symbol_ret_dict[s] = net * 100.0
            traded_today.append(s)

            try:
                entry_t = close_times.loc[day - pd.Timedelta(days=1), s]
            except KeyError:
                entry_t = day
            try:
                exit_t = close_times.loc[day, s]
            except KeyError:
                exit_t = day
            try:
                entry_p = closes[s].dropna().loc[:day].iloc[-2]
                exit_p = float(closes.loc[day, s])
            except (IndexError, KeyError):
                continue

            trades.append(IbsTrade(
                year=year,
                date=day.strftime("%Y-%m-%d"),
                symbol=s,
                variant=variant.label,
                entry_time=pd.Timestamp(entry_t) if not isinstance(entry_t, pd.Timestamp) else entry_t,
                entry_price=float(entry_p),
                exit_time=pd.Timestamp(exit_t) if not isinstance(exit_t, pd.Timestamp) else exit_t,
                exit_price=float(exit_p),
                ibs_at_entry=float(ibs_signal.loc[day, s]) if pd.notna(ibs_signal.loc[day, s]) else float("nan"),
                gross_pnl_pct=gross * 100.0,
                net_pnl_pct=net * 100.0,
            ))

        # Portfolio return: average over names traded today, scaled to the
        # 14-name universe so daily vol comps are comparable to ORB / XSM
        # (which divide by the full universe).
        if traded_today:
            avg_traded_pct = sum(per_symbol_ret_dict[s] for s in traded_today) / len(traded_today)
        else:
            avg_traded_pct = 0.0
        # Scale by (n_traded / N_universe) so light-trigger days
        # contribute proportionally less — matches XSM scaling exactly:
        port_ret_pct = avg_traded_pct * len(traded_today) / float(len(symbols))

        day_rows.append({
            "year": year,
            "date": day.strftime("%Y-%m-%d"),
            "variant": variant.label,
            "portfolio_return_pct": round(port_ret_pct, 6),
            "trades_today": len(traded_today),
            "n_traded_names": len(traded_today),
            **{f"{s}_ret_pct": round(per_symbol_ret_dict.get(s, 0.0), 4) for s in symbols},
        })

    return trades, day_rows


# ---------------------------------------------------------------------------
# Stats / IO
# ---------------------------------------------------------------------------
def _ann_sharpe(returns_pct: list[float]) -> float:
    if len(returns_pct) < 2:
        return 0.0
    arr = pd.Series(returns_pct) / 100.0
    mu, sd = arr.mean(), arr.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(mu / sd) * math.sqrt(TRADING_DAYS_PER_YEAR)


def _ann_vol_pct(returns_pct: list[float]) -> float:
    if len(returns_pct) < 2:
        return 0.0
    arr = pd.Series(returns_pct) / 100.0
    return float(arr.std(ddof=1)) * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0


def _compound(returns_pct: list[float]) -> float:
    eq = 1.0
    for r in returns_pct:
        eq *= 1.0 + float(r) / 100.0
    return (eq - 1.0) * 100.0


def _summarize(year: str, variant_label: str,
               trades: list[IbsTrade], day_rows: list[dict[str, Any]]) -> dict[str, Any]:
    rets = [r["portfolio_return_pct"] for r in day_rows]
    win_trades = sum(1 for t in trades if t.net_pnl_pct > 0)
    loss_trades = sum(1 for t in trades if t.net_pnl_pct <= 0)
    return {
        "year": year,
        "variant": variant_label,
        "days": len(rets),
        "trade_count": len(trades),
        "win_trades": win_trades,
        "loss_trades": loss_trades,
        "compound_pct": round(_compound(rets), 4),
        "avg_trade_pct": round(
            (sum(t.net_pnl_pct for t in trades) / len(trades)) if trades else 0.0, 4
        ),
        "best_day_pct": round(max(rets) if rets else 0.0, 4),
        "worst_day_pct": round(min(rets) if rets else 0.0, 4),
        "ann_vol_pct": round(_ann_vol_pct(rets), 4),
        "ann_sharpe": round(_ann_sharpe(rets), 4),
    }


def _write_trades_csv(path: Path, trades: list[IbsTrade]) -> None:
    if not trades:
        path.write_text("year,date,symbol,variant,entry_time,entry_price,exit_time,exit_price,"
                        "ibs_at_entry,gross_pnl_pct,net_pnl_pct\n")
        return
    fields = list(trades[0].__dict__.keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for t in trades:
            w.writerow(t.__dict__)


def _write_days_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fields: list[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                fields.append(k)
                seen.add(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


DEFAULT_VARIANTS = [
    Variant(label="ibs_th20",      threshold=0.20),
    Variant(label="ibs_th30",      threshold=0.30),
    Variant(label="ibs_th15",      threshold=0.15),
    Variant(label="ibs_top3",      threshold=float("nan"), top_n=3),
    Variant(label="ibs_top5",      threshold=float("nan"), top_n=5),
    Variant(label="ibs_th20_filt", threshold=0.20, trend_ma_window=200),
]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=DEFAULT_UNIVERSE)
    p.add_argument("--variant", default=None,
                   help="Run a single named variant (default: all built-ins)")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--top-n", type=int, default=None)
    p.add_argument("--trend-ma", type=int, default=None,
                   help="If set, require close > N-day SMA to enter")
    p.add_argument("--commission-pct", type=float, default=DEFAULT_COMMISSION_PCT)
    p.add_argument("--out-dir", default="results_ibs")
    p.add_argument("--years", nargs="+", default=None,
                   help=f"Years from {list(DATA_DIRS.keys())}")
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    if args.variant is not None:
        v = Variant(
            label=args.variant,
            threshold=args.threshold if args.threshold is not None else 0.20,
            top_n=args.top_n,
            trend_ma_window=args.trend_ma,
        )
        variants = [v]
    else:
        variants = DEFAULT_VARIANTS

    if args.years is not None:
        active_years = {y: DATA_DIRS[y] for y in args.years if y in DATA_DIRS}
        missing = [y for y in args.years if y not in DATA_DIRS]
        if missing:
            print(f"WARN: requested years not in DATA_DIRS catalog: {missing}")
    else:
        active_years = {y: d for y, d in DATA_DIRS.items() if d.exists()}
    if not active_years:
        print("ERROR: no usable data folders found.", file=sys.stderr)
        return 2

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print(f" IBS backtest  universe={args.symbols}  N={len(args.symbols)}")
    print(f" years={list(active_years.keys())}  commission={args.commission_pct}")
    print(f" variants={[v.label for v in variants]}")
    print("=" * 76)

    all_stats_rows: list[dict[str, Any]] = []

    for variant in variants:
        mode_desc = (f"top_n={variant.top_n}" if variant.top_n is not None
                     else f"threshold<{variant.threshold:.2f}")
        filt = (f"  trend_ma={variant.trend_ma_window}d" if variant.trend_ma_window else "")
        print(f"\n--- variant: {variant.label}  ({mode_desc}{filt})")
        all_trades: list[IbsTrade] = []
        all_days: list[dict[str, Any]] = []
        per_year_stats: list[dict[str, Any]] = []
        for year, data_dir in active_years.items():
            trades, day_rows = _run_one_year(
                year=year, data_dir=data_dir, symbols=args.symbols,
                variant=variant, commission_pct=args.commission_pct,
            )
            all_trades.extend(trades)
            all_days.extend(day_rows)
            stats = _summarize(year, variant.label, trades, day_rows)
            per_year_stats.append(stats)
            wr = (100.0 * stats["win_trades"] / stats["trade_count"]) if stats["trade_count"] else 0.0
            print(f"  {year}: days={stats['days']:>4d}  trades={stats['trade_count']:>4d}  "
                  f"win%={wr:>5.1f}  compound={stats['compound_pct']:+.2f}%  "
                  f"sharpe={stats['ann_sharpe']:+.2f}  "
                  f"worst={stats['worst_day_pct']:+.2f}%  best={stats['best_day_pct']:+.2f}%")

        combined_eq = 1.0
        for s in per_year_stats:
            combined_eq *= 1.0 + s["compound_pct"] / 100.0
        combined = (combined_eq - 1.0) * 100.0
        print(f"  combined: {combined:+.2f}%   "
              f"worst_year={min(s['compound_pct'] for s in per_year_stats):+.2f}%   "
              f"best_year={max(s['compound_pct'] for s in per_year_stats):+.2f}%")

        _write_trades_csv(out_root / f"trades_{variant.label}.csv", all_trades)
        _write_days_csv(out_root / f"daily_{variant.label}.csv", all_days)

        for s in per_year_stats:
            row = dict(s)
            row["threshold"] = variant.threshold
            row["top_n"] = variant.top_n
            row["trend_ma"] = variant.trend_ma_window
            all_stats_rows.append(row)
        all_stats_rows.append({
            "year": "combined",
            "variant": variant.label,
            "days": sum(s["days"] for s in per_year_stats),
            "trade_count": sum(s["trade_count"] for s in per_year_stats),
            "win_trades": sum(s["win_trades"] for s in per_year_stats),
            "loss_trades": sum(s["loss_trades"] for s in per_year_stats),
            "compound_pct": round(combined, 3),
            "best_day_pct": round(max(s["best_day_pct"] for s in per_year_stats), 3),
            "worst_day_pct": round(min(s["worst_day_pct"] for s in per_year_stats), 3),
            "threshold": variant.threshold,
            "top_n": variant.top_n,
            "trend_ma": variant.trend_ma_window,
        })

    _write_days_csv(out_root / "summary.csv", all_stats_rows)
    print(f"\nOutputs: {out_root.resolve()}")

    print("\n" + "=" * 76)
    print(" Summary (ranked by combined compound):")
    combined_rows = [r for r in all_stats_rows if r["year"] == "combined"]
    combined_rows.sort(key=lambda r: r["compound_pct"], reverse=True)
    for r in combined_rows:
        print(f"  {r['variant']:<22s} combined={r['compound_pct']:+6.2f}%  "
              f"worst_day={r['worst_day_pct']:+.2f}%  trades={r['trade_count']:>4d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

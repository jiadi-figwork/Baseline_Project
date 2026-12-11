"""run_xsm_backtest.py — Cross-sectional momentum on 2025+2026 ETF data.

Philosophy
----------
Rank N symbols by trailing-K-day return at the close of day T-1.  At the
close of T-1 (assumed market-on-close fill), buy the top-`top_k` ranked
symbols equal-weighted; at the close of day T, exit and re-rank.  This is
the textbook Jegadeesh-Titman momentum mechanism applied to a small
sector-ETF basket.

Why this is uncorrelated with our existing sleeves
--------------------------------------------------
* ORB and scanner are intraday, single-symbol, breakout-driven and exit
  same-day.  They look at price action *within* one trading day on one
  ticker.
* XS momentum ranks *across* tickers, holds positions overnight, and
  fires on multi-day return-rank signals — a fundamentally different
  signal source.

Caveats
-------
* 7 symbols is a small cross-section vs the ~50 typically used in
  academic momentum studies.  Dispersion in trailing returns is
  therefore noisier and the long-only top-K return can collapse to the
  mean during quiet weeks.
* 322 trading days is short — XS momentum's edge is widely documented
  but can show 6-12 month flat periods even in textbook implementations.
* No transaction-cost shock; we charge the same 5bp commission both
  sides as the rest of the framework.

Daily-return convention (matches the rest of the codebase)
----------------------------------------------------------
For each calendar day in the union of trading days across symbols:
* Build daily OHLC from minute bars (open = first RTH bar, close = last
  RTH bar).
* At the close of T-1, compute trailing `lookback`-day total return
  (close_{T-1} / close_{T-1-K} − 1) for each symbol.
* Rank symbols, mark long the top `top_k`.
* Daily P&L = mean over those K longs of (close_T / close_{T-1} − 1),
  minus 2x commission_pct.
* Symbols that aren't long that day contribute 0% to the day's P&L
  (consistent with how ORB/scanner books are tallied).

Variants
--------
* xsm_top2_lb20  — long top 2 by 20-day momentum  (default)
* xsm_top3_lb20  — long top 3 by 20-day momentum
* xsm_top2_lb10  — shorter lookback, faster turnover
* xsm_top2_lb40  — slower lookback
* xsm_ls_top2_lb20 — long top 2 / short bottom 2 (market-neutral L/S)

Usage
-----
    python3 run_xsm_backtest.py                                  # all variants
    python3 run_xsm_backtest.py --variant xsm_top2_lb20          # one variant
    python3 run_xsm_backtest.py --symbols XLK XLE XLV XLY GLD SPY QQQ
"""

from __future__ import annotations

import argparse
import csv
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

DEFAULT_UNIVERSE = [
    "XLK", "XLE", "XLV", "XLY",
    "XLF", "XLI", "XLB", "XLU",
    "XLP", "XLRE", "XLC",
    "GLD", "SPY", "QQQ",
]
DEFAULT_COMMISSION_PCT = 0.00005


@dataclass
class Variant:
    label: str
    lookback_days: int = 20
    top_k: int = 2
    long_short: bool = False  # if True, also short bottom top_k symbols


@dataclass
class XsmTrade:
    """One symbol's holding period for one rebalance day.

    For daily rebalance, this is just one calendar day's close-to-close
    holding.  We keep the ORB-style schema so the trade log slots into
    the existing report generator without code changes.
    """
    year: str
    date: str           # the holding day T (date of exit-close)
    symbol: str
    variant: str
    side: str           # "long" or "short"
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: str
    range_high: float = float("nan")
    range_low: float = float("nan")
    stop_price: float = float("nan")
    target_price: float = float("nan")
    gross_pnl_pct: float = 0.0
    net_pnl_pct: float = 0.0


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------
def _load_universe(data_dir: Path, symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Load 1-min bars for each symbol, trimmed to the intersection of
    available calendar days so the panel is rectangular.
    """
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
    """Resample 1-min RTH bars to per-day OHLCV per symbol.

    Returns a long-format frame indexed by (date, symbol) with columns
    Open / High / Low / Close.  Trading-day index is the union of dates
    across symbols.
    """
    rows: list[dict[str, Any]] = []
    for symbol, df in symbol_data.items():
        # Group by calendar day and take first/last/min/max within RTH.
        # Bars are tz-naive ET already (per _load_symbol_data convention).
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


# ---------------------------------------------------------------------------
# Backtest engine
# ---------------------------------------------------------------------------
def _run_one_year(
    year: str,
    data_dir: Path,
    symbols: list[str],
    variant: Variant,
    commission_pct: float,
) -> tuple[list[XsmTrade], list[dict[str, Any]]]:
    symbol_data = _load_universe(data_dir, symbols)
    if not symbol_data:
        return [], []

    daily = _daily_ohlc(symbol_data)
    if daily.empty:
        return [], []

    # Wide close-by-date for ranking.
    closes = daily["Close"].unstack("symbol")
    opens_for_meta = daily["Open"].unstack("symbol")
    close_times = daily["close_time"].unstack("symbol")

    # Trailing N-day return at the close of EACH day T (i.e., close_T /
    # close_{T-K} − 1).  We will use this as the *signal* for the next
    # day's holding (so we shift by 1 below to avoid look-ahead).
    momentum = closes.pct_change(periods=variant.lookback_days)

    # The signal we trade on day T is computed at close of day T-1.
    # Shift forward by 1 row so signal[T] = momentum[T-1].
    signal = momentum.shift(1)

    # Rank symbols each day by trailing return; rank=1 is the best.
    ranks = signal.rank(axis=1, method="min", ascending=False)

    # Long mask: rank ≤ top_k.  Short mask: rank > N - top_k.
    long_mask = ranks <= variant.top_k
    if variant.long_short:
        short_mask = ranks > (len(closes.columns) - variant.top_k)
    else:
        short_mask = pd.DataFrame(False, index=ranks.index, columns=ranks.columns)

    # Per-day, per-symbol return is close_T / close_{T-1} − 1.
    per_sym_ret = closes.pct_change()

    # Rows where we don't have a valid signal yet (early lookback days)
    # contribute 0% per symbol.
    valid_signal = ranks.notna().any(axis=1)

    trades: list[XsmTrade] = []
    day_rows: list[dict[str, Any]] = []

    for day in closes.index:
        per_symbol_ret_dict: dict[str, float] = {s: 0.0 for s in symbols}
        if not valid_signal.loc[day]:
            day_rows.append({
                "year": year,
                "date": day.strftime("%Y-%m-%d"),
                "variant": variant.label,
                "portfolio_return_pct": 0.0,
                "trades_today": 0,
                **{f"{s}_ret_pct": 0.0 for s in symbols},
            })
            continue

        n_trades = 0
        for s in symbols:
            if s not in closes.columns:
                continue
            went_long = bool(long_mask.loc[day, s]) if s in long_mask.columns else False
            went_short = bool(short_mask.loc[day, s]) if s in short_mask.columns else False
            if not went_long and not went_short:
                continue
            day_ret = per_sym_ret.loc[day, s]
            if pd.isna(day_ret):
                continue
            # Sign for short positions
            sign = 1.0 if went_long else -1.0
            gross = float(day_ret) * sign
            net = gross - 2.0 * commission_pct
            # Per-symbol contribution to portfolio: divide by top_k since
            # each long position is sized equal-weight at 1/top_k.  For
            # market-neutral L/S, longs and shorts each get 1/top_k.
            per_symbol_ret_dict[s] = net * 100.0 / float(variant.top_k)
            n_trades += 1

            # Record the trade
            try:
                entry_t = close_times.loc[day - pd.Timedelta(days=1), s]
            except KeyError:
                # Weekend / holiday boundary — fall back to previous valid
                # close in the panel.
                prev = closes[s].dropna().loc[:day].iloc[-2]
                entry_t = pd.Timestamp(prev.name) if hasattr(prev, "name") else day
            try:
                exit_t = close_times.loc[day, s]
            except KeyError:
                exit_t = day
            try:
                entry_p = closes[s].dropna().loc[:day].iloc[-2]
                exit_p = float(closes.loc[day, s])
            except (IndexError, KeyError):
                continue

            trades.append(XsmTrade(
                year=year,
                date=day.strftime("%Y-%m-%d"),
                symbol=s,
                variant=variant.label,
                side="long" if went_long else "short",
                entry_time=pd.Timestamp(entry_t) if not isinstance(entry_t, pd.Timestamp) else entry_t,
                entry_price=float(entry_p),
                exit_time=pd.Timestamp(exit_t) if not isinstance(exit_t, pd.Timestamp) else exit_t,
                exit_price=float(exit_p),
                exit_reason="rebalance",
                gross_pnl_pct=gross * 100.0,
                net_pnl_pct=net * 100.0,
            ))

        # Portfolio return is the SUM of contributions (already divided
        # by top_k above), not the mean.  Symbols that didn't trade
        # contributed 0%.
        port_ret_pct = sum(per_symbol_ret_dict.values())
        # For comparability with ORB/scanner books that average across
        # the *full* universe, also normalize so the day's return scale
        # matches an equal-weighted-across-universe convention.  We
        # divide by the universe size to keep ann_vol on the same scale.
        port_ret_pct = port_ret_pct / float(len(symbols)) * float(variant.top_k)

        day_rows.append({
            "year": year,
            "date": day.strftime("%Y-%m-%d"),
            "variant": variant.label,
            "portfolio_return_pct": round(port_ret_pct, 4),
            "trades_today": n_trades,
            **{f"{s}_ret_pct": round(per_symbol_ret_dict.get(s, 0.0), 4) for s in symbols},
        })

    return trades, day_rows


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def _write_trades_csv(path: Path, trades: list[XsmTrade]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "year", "date", "symbol", "variant", "side",
        "entry_time", "entry_price", "stop_price", "target_price",
        "exit_time", "exit_price", "exit_reason",
        "range_high", "range_low",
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
# Stats
# ---------------------------------------------------------------------------
def _compound(returns_pct: list[float]) -> float:
    eq = 1.0
    for r in returns_pct:
        eq *= 1.0 + float(r) / 100.0
    return (eq - 1.0) * 100.0


def _summarize(year: str, variant: str, trades: list[XsmTrade], day_rows: list[dict[str, Any]]) -> dict[str, Any]:
    returns = [float(r["portfolio_return_pct"]) for r in day_rows]
    ann_vol = float(np.std(returns, ddof=1) * np.sqrt(252)) if len(returns) > 1 else 0.0
    ann_ret = float((np.array(returns) / 100).mean() * 252 * 100) if returns else 0.0
    sharpe = (ann_ret / ann_vol) if ann_vol > 0 else 0.0
    return dict(
        year=year, variant=variant, days=len(day_rows),
        trade_count=len(trades),
        win_trades=sum(1 for t in trades if t.net_pnl_pct > 0),
        loss_trades=sum(1 for t in trades if t.net_pnl_pct < 0),
        compound_pct=_compound(returns),
        avg_trade_pct=(sum(t.net_pnl_pct for t in trades) / len(trades)) if trades else 0.0,
        best_day_pct=max(returns) if returns else 0.0,
        worst_day_pct=min(returns) if returns else 0.0,
        ann_vol_pct=ann_vol,
        ann_sharpe=sharpe,
    )


DEFAULT_VARIANTS = [
    Variant(label="xsm_top2_lb20",    lookback_days=20, top_k=2),
    Variant(label="xsm_top3_lb20",    lookback_days=20, top_k=3),
    Variant(label="xsm_top2_lb10",    lookback_days=10, top_k=2),
    Variant(label="xsm_top2_lb40",    lookback_days=40, top_k=2),
    Variant(label="xsm_ls_top2_lb20", lookback_days=20, top_k=2, long_short=True),
]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=DEFAULT_UNIVERSE)
    p.add_argument("--variant", default=None,
                   help="Run a single named variant (default: run all built-ins)")
    p.add_argument("--lookback", type=int, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--long-short", action="store_true",
                   help="Also short the bottom top_k symbols (market-neutral)")
    p.add_argument("--commission-pct", type=float, default=DEFAULT_COMMISSION_PCT)
    p.add_argument("--out-dir", default="results_xsm",
                   help="Output directory for per-variant CSVs")
    p.add_argument(
        "--years",
        nargs="+",
        default=None,
        help=(
            "Subset of years to run from DATA_DIRS catalog "
            f"(available: {' '.join(DATA_DIRS.keys())}). "
            "Default: every year whose data folder exists on disk."
        ),
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    if args.variant is not None:
        v = Variant(
            label=args.variant,
            lookback_days=args.lookback if args.lookback is not None else 20,
            top_k=args.top_k if args.top_k is not None else 2,
            long_short=bool(args.long_short),
        )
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

    if not active_years:
        print("ERROR: no usable data folders found. "
              "Run pull_history_minute_bars.py first or pass --years.", file=sys.stderr)
        return 2

    print("=" * 76)
    print(f" XSM backtest  universe={args.symbols}  N={len(args.symbols)}")
    print(f" years={list(active_years.keys())}  commission={args.commission_pct}")
    print(f" variants={[v.label for v in variants]}")
    print("=" * 76)

    all_stats_rows: list[dict[str, Any]] = []

    for variant in variants:
        print(f"\n--- variant: {variant.label}  "
              f"(lookback={variant.lookback_days}d  top_k={variant.top_k}  "
              f"long_short={variant.long_short})")
        all_trades: list[XsmTrade] = []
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
            row["lookback_days"] = variant.lookback_days
            row["top_k"] = variant.top_k
            row["long_short"] = variant.long_short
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
            "lookback_days": variant.lookback_days,
            "top_k": variant.top_k,
            "long_short": variant.long_short,
        })

    _write_days_csv(out_root / "summary.csv", all_stats_rows)
    print(f"\nOutputs: {out_root.resolve()}")

    print("\n" + "=" * 76)
    print(" Summary (ranked by combined compound):")
    combined_rows = [r for r in all_stats_rows if r["year"] == "combined"]
    combined_rows.sort(key=lambda r: r["compound_pct"], reverse=True)
    for r in combined_rows:
        print(f"  {r['variant']:<22s}  combined={r['compound_pct']:+6.2f}%  "
              f"worst_day={r['worst_day_pct']:+.2f}%  trades={r['trade_count']:>4d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""run_ytd_universe_backtest.py — YTD 2026 per-symbol backtest.

Default universe (10 sector/asset ETFs): XLK, XLF, XLE, XLV, XLY, XLP,
XLI, XLU, GLD, TLT.  These are chosen for low pairwise correlation so
the cross-sectional scanner (run_ytd_universe_scanner.py) has genuinely
independent signals to rank.  See pull_ytd_minute_bars.py for the
rationale; in short, the previous long+inverse universe collapsed into
one effective bet because QQQ/SQQQ, SPY/SH and IWM/RWM are each ~ -0.94
correlated.

Runs the cumsum MA-crossover strategy (from config.yaml) on each symbol
independently using CSVs from data/market_data_2026_ytd/.  For every
trading day it produces the same per-symbol artifacts the existing
scripts emit (see `results/` and `results_market/<date>/<SYMBOL>/` for
the reference layout), plus a YTD rollup across all days.

Usage
-----
    # full YTD run using the committed config
    python3 run_ytd_universe_backtest.py --config config.yaml

    # subset of symbols and/or a date range
    python3 run_ytd_universe_backtest.py --config config.yaml \
        --symbols XLK XLF --start 2026-03-01 --end 2026-04-18

    # only produce YTD rollup (skip per-day per-symbol artifacts — useful
    # for quick parameter sweeps once you're happy the setup is right)
    python3 run_ytd_universe_backtest.py --config config.yaml --skip-per-day

Output layout
-------------
    <output-dir>/
      ytd_summary.csv             one row per (symbol, date)
      ytd_summary.json
      ytd_by_symbol.csv           one row per symbol, aggregated YTD
      ytd_returns_by_symbol.png
      ytd_equity_by_symbol.png
      <YYYY-MM-DD>/
        sweep_summary.csv         one row per symbol for that day
        sweep_summary.json
        best_result.json
        overall_returns.png
        <SYMBOL>/
          backtest_summary.json
          trades.csv
          equity_curve.csv
          equity_curve.png
          market_data.csv
          signal_data.csv
          market_data_with_trades.png
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")          # headless
import matplotlib.pyplot as plt
import pandas as pd

from src.quantbot.backtest import run_backtest
from src.quantbot.config import load_config
from src.quantbot.reporting import save_backtest_outputs
from src.quantbot.strategy import prepare_signals


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_SYMBOLS = [
    "XLK", "XLF", "XLE", "XLV",       # tech, fin, energy, health
    "XLY", "XLP", "XLI", "XLU",       # cons-disc, staples, industrials, utilities
    "GLD", "TLT",                     # gold, long-duration Treasuries
]
DEFAULT_DATA_DIR = "data/market_data_2026_ytd"
EXCHANGE_TZ = "America/New_York"
RTH_START = pd.Timedelta(hours=9, minutes=30)
RTH_END = pd.Timedelta(hours=16)


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def _find_csv(data_dir: Path, symbol: str) -> Path:
    matches = sorted(data_dir.glob(f"{symbol}_*.csv"))
    if not matches:
        raise FileNotFoundError(
            f"No CSV found for {symbol} in {data_dir}. "
            f"Run pull_ytd_minute_bars.py first or pass --data-dir."
        )
    # Prefer the longest window if multiple exist.
    return matches[-1]


def _load_symbol_data(path: Path) -> pd.DataFrame:
    """Load a pull_ytd_minute_bars.py CSV and return an NY-naive OHLCV frame."""
    df = pd.read_csv(path)
    if "timestamp" not in df.columns:
        raise ValueError(f"{path} is missing a 'timestamp' column")
    ts = pd.to_datetime(df["timestamp"], utc=True)
    ts = ts.dt.tz_convert(EXCHANGE_TZ).dt.tz_localize(None)
    df = df.set_index(ts).drop(columns=["timestamp"])
    df = df[["Open", "High", "Low", "Close", "Volume"]].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


# ---------------------------------------------------------------------------
# Per-day runner
# ---------------------------------------------------------------------------

@dataclass
class DayRunResult:
    symbol: str
    date: str
    summary: dict[str, Any]
    equity_curve: pd.DataFrame


def _rth_window(trade_date: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    base = pd.Timestamp(trade_date).normalize()
    return base + RTH_START, base + RTH_END


def _slice_day(data: pd.DataFrame, trade_date: pd.Timestamp) -> pd.DataFrame:
    """Return all bars that belong to `trade_date` (NY-local day)."""
    day = pd.Timestamp(trade_date).normalize()
    next_day = day + pd.Timedelta(days=1)
    return data.loc[(data.index >= day) & (data.index < next_day)]


def _run_one_day(
    symbol: str,
    day_data: pd.DataFrame,
    trade_date: pd.Timestamp,
    cfg: dict[str, Any],
    out_dir: Path | None,
) -> DayRunResult | None:
    """Run the strategy for a single symbol on a single day.

    Returns None when the day has no usable bars (e.g. holiday placeholder).
    """
    bt = cfg["backtest"]
    strat = cfg["strategy"]

    if day_data.empty:
        return None

    rth_start, rth_end = _rth_window(trade_date)

    # We feed prepare_signals the full day (including any pre-market) so the
    # moving averages are warm by 9:30, matching the live scripts' history
    # preload behaviour.
    signals_full = prepare_signals(day_data, strat)
    execution_signals = signals_full.loc[
        (signals_full.index >= rth_start) & (signals_full.index <= rth_end)
    ].copy()
    execution_market = day_data.loc[
        (day_data.index >= rth_start) & (day_data.index <= rth_end)
    ].copy()

    if execution_signals.empty or execution_market.empty:
        return None

    result = run_backtest(
        data=execution_signals,
        initial_cash=float(bt["initial_cash"]),
        position_size_pct=float(bt["position_size_pct"]),
        commission_pct=float(bt["commission_pct"]),
        stop_loss_pct=float(strat.get("stop_loss_pct", 0.0)),
        take_profit_pct=float(strat.get("take_profit_pct", 0.0)),
    )

    date_label = trade_date.strftime("%Y-%m-%d")

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_backtest_outputs(
            result,
            out_dir,
            market_data=execution_market,
            signal_data=execution_signals,
            symbol=symbol,
            run_metadata={
                "symbol":          symbol,
                "provider":        "csv",
                "interval":        str(bt.get("interval", "1Min")),
                "execution_start": rth_start.isoformat(),
                "execution_end":   rth_end.isoformat(),
                "history_start":   day_data.index.min().isoformat(),
                "strategy":        strat,
            },
        )

    return DayRunResult(
        symbol=symbol,
        date=date_label,
        summary=dict(result.summary),
        equity_curve=result.equity_curve.copy(),
    )


# ---------------------------------------------------------------------------
# Per-day aggregate outputs (matches results_market/<date>/ layout)
# ---------------------------------------------------------------------------

def _write_day_aggregates(date_dir: Path, day_rows: list[dict[str, Any]], date_label: str) -> None:
    if not day_rows:
        return

    date_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for r in day_rows for k in r.keys()})

    with (date_dir / "sweep_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(day_rows)

    with (date_dir / "sweep_summary.json").open("w", encoding="utf-8") as f:
        json.dump(day_rows, f, indent=2, default=str)

    successful = sorted(
        [r for r in day_rows if r.get("status") != "error" and "total_return_pct" in r],
        key=lambda r: float(r["total_return_pct"]),
        reverse=True,
    )
    with (date_dir / "best_result.json").open("w", encoding="utf-8") as f:
        json.dump(successful[0] if successful else {}, f, indent=2, default=str)

    _save_day_returns_chart(day_rows, date_dir / "overall_returns.png", date_label)


def _save_day_returns_chart(rows: list[dict[str, Any]], out_path: Path, date: str) -> None:
    valid = [r for r in rows if "total_return_pct" in r and r.get("status") != "error"]
    if not valid:
        return
    valid.sort(key=lambda r: float(r["total_return_pct"]))
    symbols = [r["symbol"] for r in valid]
    returns = [float(r["total_return_pct"]) for r in valid]
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in returns]

    height = max(4, math.ceil(len(symbols) * 0.5))
    fig, ax = plt.subplots(figsize=(10, height))
    bars = ax.barh(symbols, returns, color=colors, edgecolor="white", linewidth=0.4)
    for bar, val in zip(bars, returns):
        x = bar.get_width()
        ax.text(
            x + (0.02 if x >= 0 else -0.02),
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f}%",
            va="center",
            ha="left" if x >= 0 else "right",
            fontsize=9,
        )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Return (%)")
    ax.set_title(f"Six-ETF Backtest — Return by Symbol  [{date}]")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# YTD rollup
# ---------------------------------------------------------------------------

def _compound(returns_pct: list[float]) -> float:
    eq = 1.0
    for r in returns_pct:
        eq *= 1.0 + float(r) / 100.0
    return (eq - 1.0) * 100.0


def _write_ytd_outputs(
    out_dir: Path,
    ytd_rows: list[dict[str, Any]],
    daily_equity: dict[str, list[pd.DataFrame]],
    initial_cash: float,
) -> None:
    if not ytd_rows:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for r in ytd_rows for k in r.keys()})

    # Per-(symbol, day) table
    with (out_dir / "ytd_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted(ytd_rows, key=lambda r: (r["date"], r["symbol"])))

    with (out_dir / "ytd_summary.json").open("w", encoding="utf-8") as f:
        json.dump(ytd_rows, f, indent=2, default=str)

    # Per-symbol YTD rollup (compound daily returns)
    by_symbol: dict[str, list[dict[str, Any]]] = {}
    for row in ytd_rows:
        if row.get("status") == "error":
            continue
        by_symbol.setdefault(row["symbol"], []).append(row)

    agg_rows: list[dict[str, Any]] = []
    for symbol, rows in by_symbol.items():
        daily_ret = [float(r.get("total_return_pct", 0.0)) for r in rows]
        win_days = sum(1 for r in daily_ret if r > 0)
        loss_days = sum(1 for r in daily_ret if r < 0)
        flat_days = sum(1 for r in daily_ret if r == 0)
        round_trips = sum(int(r.get("round_trips", 0)) for r in rows)
        trade_wins = 0
        trade_total = 0
        for r in rows:
            rt = int(r.get("round_trips", 0))
            if rt > 0:
                trade_total += rt
                trade_wins += int(round(rt * float(r.get("win_rate_pct", 0.0)) / 100.0))

        compound_return_pct = _compound(daily_ret)
        best = max(daily_ret) if daily_ret else 0.0
        worst = min(daily_ret) if daily_ret else 0.0
        avg_daily = (sum(daily_ret) / len(daily_ret)) if daily_ret else 0.0

        agg_rows.append({
            "symbol": symbol,
            "days_traded": len(rows),
            "winning_days": win_days,
            "losing_days": loss_days,
            "flat_days": flat_days,
            "total_round_trips": round_trips,
            "trade_win_rate_pct": round((trade_wins / trade_total) * 100, 2) if trade_total else 0.0,
            "compound_return_pct": round(compound_return_pct, 2),
            "avg_daily_return_pct": round(avg_daily, 3),
            "best_day_return_pct": round(best, 2),
            "worst_day_return_pct": round(worst, 2),
            "final_equity_estimate": round(initial_cash * (1 + compound_return_pct / 100.0), 2),
        })

    agg_rows.sort(key=lambda r: r["compound_return_pct"], reverse=True)
    agg_fields = list(agg_rows[0].keys()) if agg_rows else []
    with (out_dir / "ytd_by_symbol.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=agg_fields)
        writer.writeheader()
        writer.writerows(agg_rows)

    with (out_dir / "ytd_by_symbol.json").open("w", encoding="utf-8") as f:
        json.dump(agg_rows, f, indent=2, default=str)

    _save_ytd_return_chart(agg_rows, out_dir / "ytd_returns_by_symbol.png")
    _save_ytd_equity_chart(daily_equity, out_dir / "ytd_equity_by_symbol.png")


def _save_ytd_return_chart(agg_rows: list[dict[str, Any]], out_path: Path) -> None:
    if not agg_rows:
        return
    agg_rows = sorted(agg_rows, key=lambda r: r["compound_return_pct"])
    symbols = [r["symbol"] for r in agg_rows]
    returns = [r["compound_return_pct"] for r in agg_rows]
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in returns]

    fig, ax = plt.subplots(figsize=(10, max(4, len(symbols) * 0.6)))
    bars = ax.barh(symbols, returns, color=colors, edgecolor="white", linewidth=0.4)
    for bar, val in zip(bars, returns):
        x = bar.get_width()
        ax.text(
            x + (0.1 if x >= 0 else -0.1),
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f}%",
            va="center",
            ha="left" if x >= 0 else "right",
            fontsize=9,
        )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Compound Return (%)")
    ax.set_title("YTD 2026 — Compound Return by Symbol")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_ytd_equity_chart(
    daily_equity: dict[str, list[pd.DataFrame]],
    out_path: Path,
) -> None:
    """Plot per-symbol equity curves, stitched across days.

    Each day resets equity to `initial_cash`, so the stitched curve is the
    compounded daily-return path rather than a continuous PnL stream.
    """
    if not daily_equity:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    plotted = False
    for symbol, frames in sorted(daily_equity.items()):
        if not frames:
            continue
        # Build a compounded equity curve: each day's path scaled by the
        # cumulative return going into that day.
        series_parts: list[pd.Series] = []
        running_scale = 1.0
        for f in frames:
            if f.empty:
                continue
            eq = f.set_index("date")["equity"].astype(float)
            start_val = float(eq.iloc[0])
            if start_val == 0:
                continue
            scaled = (eq / start_val) * running_scale
            series_parts.append(scaled)
            running_scale = float(scaled.iloc[-1])

        if not series_parts:
            continue
        full = pd.concat(series_parts).sort_index()
        ax.plot(full.index, full.values, label=symbol, linewidth=1.0)
        plotted = True

    if not plotted:
        plt.close(fig)
        return

    ax.axhline(1.0, color="black", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.set_ylabel("Equity (normalised, day-compounded)")
    ax.set_xlabel("Date")
    ax.set_title("YTD 2026 — Compounded Equity by Symbol")
    ax.legend(loc="best", fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True, help="Path to YAML config file")
    p.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS,
                   help="Subset of symbols to run (default: full 10-ETF universe)")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                   help=f"Directory with per-symbol CSVs (default: {DEFAULT_DATA_DIR})")
    p.add_argument("--output-dir", default="results_ytd_six",
                   help="Root output directory (default: results_ytd_six)")
    p.add_argument("--start", help="Inclusive start date YYYY-MM-DD (default: earliest in data)")
    p.add_argument("--end", help="Inclusive end date YYYY-MM-DD (default: latest in data)")
    p.add_argument("--skip-per-day", action="store_true",
                   help="Skip per-symbol per-day artifact files (keeps just YTD rollup)")
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    base_cfg = load_config(args.config)
    data_dir = Path(args.data_dir)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    initial_cash = float(base_cfg["backtest"]["initial_cash"])

    # ------------------------------------------------------------------
    # Load all CSVs up-front (cheap — minute bars YTD are ~30k rows each)
    # ------------------------------------------------------------------
    symbol_data: dict[str, pd.DataFrame] = {}
    for symbol in args.symbols:
        path = _find_csv(data_dir, symbol)
        df = _load_symbol_data(path)
        symbol_data[symbol] = df
        print(f"  loaded {symbol:<5s}  {len(df):>6d} bars  "
              f"{df.index.min()}  ->  {df.index.max()}  ({path.name})")

    # Trading dates = union of every symbol's dates, filtered by --start/--end
    all_dates = sorted({d for df in symbol_data.values() for d in df.index.normalize().unique()})
    start = pd.Timestamp(args.start).normalize() if args.start else all_dates[0]
    end = pd.Timestamp(args.end).normalize() if args.end else all_dates[-1]
    trade_dates = [d for d in all_dates if start <= d <= end]

    if not trade_dates:
        print(f"ERROR: no trading dates between {start} and {end}")
        return 2

    print()
    print("=" * 72)
    print(f" YTD six-symbol backtest  {start.date()} -> {end.date()}  "
          f"({len(trade_dates)} days × {len(args.symbols)} symbols)")
    print(f" output: {out_root.resolve()}")
    print("=" * 72)

    ytd_rows: list[dict[str, Any]] = []
    daily_equity: dict[str, list[pd.DataFrame]] = {s: [] for s in args.symbols}

    for trade_date in trade_dates:
        date_label = trade_date.strftime("%Y-%m-%d")
        date_dir = out_root / date_label
        day_rows: list[dict[str, Any]] = []

        for symbol in args.symbols:
            day_data = _slice_day(symbol_data[symbol], trade_date)
            if day_data.empty:
                continue

            cfg = copy.deepcopy(base_cfg)
            cfg["backtest"]["symbol"] = symbol
            cfg["backtest"]["start"] = f"{date_label}T09:30:00"
            cfg["backtest"]["end"] = f"{date_label}T16:00:00"

            sym_dir = None if args.skip_per_day else date_dir / symbol

            try:
                run = _run_one_day(symbol, day_data, trade_date, cfg, sym_dir)
            except Exception as exc:  # noqa: BLE001
                err_row = {"symbol": symbol, "date": date_label,
                           "status": "error", "error": str(exc)}
                day_rows.append(err_row)
                ytd_rows.append(err_row)
                print(f"  [{date_label}] {symbol:<5s} ERROR: {exc}")
                continue

            if run is None:
                continue

            row = {"symbol": symbol, "date": date_label, **run.summary}
            day_rows.append(row)
            ytd_rows.append(row)
            daily_equity[symbol].append(run.equity_curve)

        if day_rows:
            ok = [r for r in day_rows if r.get("status") != "error"]
            if not args.skip_per_day:
                _write_day_aggregates(date_dir, day_rows, date_label)
            avg_ret = (
                sum(float(r["total_return_pct"]) for r in ok) / len(ok) if ok else 0.0
            )
            print(f"  [{date_label}]  {len(ok)}/{len(day_rows)} ok  "
                  f"avg={avg_ret:+.2f}%  "
                  f"best={max((float(r['total_return_pct']) for r in ok), default=0):+.2f}%  "
                  f"worst={min((float(r['total_return_pct']) for r in ok), default=0):+.2f}%")

    # ------------------------------------------------------------------
    # YTD rollup
    # ------------------------------------------------------------------
    print()
    print("Writing YTD rollup …")
    _write_ytd_outputs(out_root, ytd_rows, daily_equity, initial_cash)

    ok_rows = [r for r in ytd_rows if r.get("status") != "error"]
    err_rows = [r for r in ytd_rows if r.get("status") == "error"]

    # Per-symbol console summary
    print()
    print("═" * 72)
    print(f"  Days × symbols run : {len(ok_rows)} ok, {len(err_rows)} errors")
    by_symbol: dict[str, list[float]] = {}
    for r in ok_rows:
        by_symbol.setdefault(r["symbol"], []).append(float(r["total_return_pct"]))
    for symbol in args.symbols:
        rets = by_symbol.get(symbol, [])
        if not rets:
            continue
        compound = _compound(rets)
        win_days = sum(1 for x in rets if x > 0)
        print(f"  {symbol:<5s}  compound={compound:+7.2f}%  "
              f"days={len(rets):>3d}  winning={win_days:>3d}  "
              f"avg/day={sum(rets)/len(rets):+.3f}%")
    print(f"\nOutputs saved to: {out_root.resolve()}")
    print("═" * 72)

    return 0 if not err_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())

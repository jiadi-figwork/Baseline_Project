"""run_market_backtest.py — single-day sweep across the top-50 S&P 500 stocks.

Runs QT_026's cumsum MA-crossover strategy (from config.yaml) on each symbol
for a user-supplied trading date and writes per-symbol reports plus an overall
summary.

Usage
-----
    python run_market_backtest.py --config config.yaml --date 2026-04-10

    # Override the symbol universe
    python run_market_backtest.py --config config.yaml --date 2026-04-10 \\
        --symbols AAPL MSFT NVDA TSLA

    # Change the output root
    python run_market_backtest.py --config config.yaml --date 2026-04-10 \\
        --output-dir my_results

Output layout
-------------
    <output-dir>/
      <date>/
        <SYMBOL>/
          backtest_summary.json     ← return, Sharpe, drawdown, win rate …
          trades.csv                ← every BUY / SELL with reason
          equity_curve.csv          ← bar-by-bar equity
          equity_curve.png          ← equity chart
          market_data_with_trades.png ← price + MA lines + trade markers
          signal_data.csv           ← all indicator columns
          market_data.csv
        sweep_summary.csv           ← one row per symbol, all metrics
        sweep_summary.json
        positive_results.csv        ← profitable symbols only, sorted
        best_result.json            ← top symbol by return
        overall_returns.png         ← bar chart: return % per symbol
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")          # headless — no display needed
import matplotlib.pyplot as plt
import pandas as pd

from src.quantbot.backtest import run_backtest
from src.quantbot.config import load_config
from src.quantbot.data import download_ohlcv
from src.quantbot.date_utils import (
    compute_history_start,
    filter_execution_window,
    resolve_backtest_dates,
)
from src.quantbot.reporting import save_backtest_outputs
from src.quantbot.strategy import prepare_signals


# ---------------------------------------------------------------------------
# Top-50 S&P 500 constituents by approximate market cap (early 2026)
# ---------------------------------------------------------------------------
SP500_TOP50: list[str] = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "GOOG", "META", "TSLA", "AVGO", "JPM",
    "LLY",  "V",    "UNH",  "XOM",  "MA",
    "COST", "JNJ",  "HD",   "PG",   "ORCL",
    "ABBV", "BAC",  "KO",   "WMT",  "MRK",
    "CVX",  "CRM",  "AMD",  "PEP",  "ACN",
    "NFLX", "TMO",  "LIN",  "ADBE", "TXN",
    "MCD",  "CSCO", "NKE",  "WFC",  "PM",
    "QCOM", "DIS",  "ABT",  "INTU", "AMGN",
    "IBM",  "GE",   "CAT",  "NOW",  "SPGI",
]


# ---------------------------------------------------------------------------
# Per-symbol runner
# ---------------------------------------------------------------------------

def _run_one(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Download data, compute signals, run backtest, save all outputs.

    Returns the summary dict (same keys as BacktestResult.summary).
    Raises on any error — caller catches and records the failure.
    """
    bt    = cfg["backtest"]
    strat = cfg["strategy"]
    interval = str(bt.get("interval", "1Day"))
    provider = str(bt.get("provider", "yfinance"))

    execution_start, execution_end = resolve_backtest_dates(bt)
    history_start = compute_history_start(execution_start, strat, interval=interval)

    data = download_ohlcv(
        bt["symbol"],
        history_start.isoformat(),
        execution_end.isoformat(),
        interval=interval,
        provider=provider,
        provider_kwargs=bt,
    )

    execution_market_data = filter_execution_window(data, execution_start, execution_end)
    if execution_market_data.empty:
        raise ValueError(
            f"No market bars found for {bt['symbol']} in execution window "
            f"{execution_start} → {execution_end}"
        )

    signals_full     = prepare_signals(data, strat)
    execution_signals = filter_execution_window(signals_full, execution_start, execution_end)
    if execution_signals.empty:
        raise ValueError(
            f"No signal-ready bars for {bt['symbol']} in execution window "
            f"{execution_start} → {execution_end}"
        )

    result = run_backtest(
        data=execution_signals,
        initial_cash=float(bt["initial_cash"]),
        position_size_pct=float(bt["position_size_pct"]),
        commission_pct=float(bt["commission_pct"]),
        stop_loss_pct=float(strat["stop_loss_pct"]),
        take_profit_pct=float(strat["take_profit_pct"]),
    )

    save_backtest_outputs(
        result,
        out_dir,
        market_data=execution_market_data,
        signal_data=execution_signals,
        symbol=bt["symbol"],
        run_metadata={
            "symbol":           bt["symbol"],
            "provider":         provider,
            "interval":         interval,
            "execution_start":  execution_start.isoformat(),
            "execution_end":    execution_end.isoformat(),
            "history_start":    history_start.isoformat(),
            "strategy":         strat,
        },
    )

    return result.summary


# ---------------------------------------------------------------------------
# Overall-performance chart
# ---------------------------------------------------------------------------

def _save_overall_returns_chart(
    rows: list[dict[str, Any]],
    out_path: Path,
    date: str,
) -> None:
    """Horizontal bar chart: return % per symbol, green=positive, red=negative."""
    valid = [r for r in rows if "total_return_pct" in r and r.get("status") != "error"]
    if not valid:
        return

    valid.sort(key=lambda r: float(r["total_return_pct"]))
    symbols = [r["symbol"] for r in valid]
    returns = [float(r["total_return_pct"]) for r in valid]
    colors  = ["#2ecc71" if v >= 0 else "#e74c3c" for v in returns]

    fig_height = max(6, math.ceil(len(symbols) * 0.35))
    fig, ax = plt.subplots(figsize=(12, fig_height))

    bars = ax.barh(symbols, returns, color=colors, edgecolor="white", linewidth=0.4)

    # Label each bar with the return value
    for bar, val in zip(bars, returns):
        x = bar.get_width()
        ax.text(
            x + (0.02 if x >= 0 else -0.02),
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f}%",
            va="center",
            ha="left" if x >= 0 else "right",
            fontsize=8,
        )

    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Return (%)")
    ax.set_title(f"Market Backtest — Return by Symbol  [{date}]")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_win_rate_chart(
    rows: list[dict[str, Any]],
    out_path: Path,
    date: str,
) -> None:
    """Scatter plot: win rate vs return % for every symbol with trades."""
    valid = [
        r for r in rows
        if "total_return_pct" in r
        and "win_rate_pct" in r
        and r.get("round_trips", 0) > 0
        and r.get("status") != "error"
    ]
    if not valid:
        return

    returns   = [float(r["total_return_pct"]) for r in valid]
    win_rates = [float(r["win_rate_pct"])      for r in valid]
    labels    = [r["symbol"]                   for r in valid]
    colors    = ["#2ecc71" if v >= 0 else "#e74c3c" for v in returns]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(win_rates, returns, c=colors, s=80, edgecolors="grey", linewidth=0.5, zorder=3)

    for label, x, y in zip(labels, win_rates, returns):
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Win Rate (%)")
    ax.set_ylabel("Total Return (%)")
    ax.set_title(f"Win Rate vs Return  [{date}]")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single-day market backtest across the S&P 500 top-50"
    )
    parser.add_argument("--config",     required=True, help="Path to YAML config file")
    parser.add_argument("--date",       required=True, help="Trading date  (YYYY-MM-DD)")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=SP500_TOP50,
        metavar="SYM",
        help="Override the symbol list (default: S&P 500 top-50)",
    )
    parser.add_argument(
        "--output-dir",
        default="results_market",
        help="Root output directory  (default: results_market)",
    )
    args = parser.parse_args()

    base_cfg   = load_config(args.config)
    date_label = args.date
    date_dir   = Path(args.output_dir) / date_label
    date_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    total = len(args.symbols)

    print(f"\nMarket backtest — {date_label}  ({total} symbols)\n{'─'*55}")

    for idx, symbol in enumerate(args.symbols, start=1):
        cfg = copy.deepcopy(base_cfg)
        cfg["backtest"]["symbol"] = symbol
        cfg["backtest"]["start"]  = f"{date_label}T09:30:00"
        cfg["backtest"]["end"]    = f"{date_label}T16:00:00"

        sym_dir = date_dir / symbol
        sym_dir.mkdir(parents=True, exist_ok=True)

        try:
            summary = _run_one(cfg, sym_dir)
            row = {"symbol": symbol, "date": date_label, **summary}
            rows.append(row)
            trades_txt = f"{summary['round_trips']} trips  win={summary['win_rate_pct']:.0f}%"
            print(
                f"[{idx:2d}/{total}] {symbol:<6s}  "
                f"{summary['total_return_pct']:+6.2f}%  "
                f"{trades_txt}"
            )
        except Exception as exc:
            row = {"symbol": symbol, "date": date_label, "status": "error", "error": str(exc)}
            rows.append(row)
            print(f"[{idx:2d}/{total}] {symbol:<6s}  ERROR: {exc}")

    # ------------------------------------------------------------------
    # Aggregate outputs
    # ------------------------------------------------------------------
    print(f"\n{'─'*55}")
    print("Saving aggregate outputs …")

    fieldnames = sorted({k for row in rows for k in row.keys()})

    # sweep_summary.csv
    summary_csv = date_dir / "sweep_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # sweep_summary.json
    summary_json = date_dir / "sweep_summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, default=str)

    # positive_results.csv  — profitable only, sorted by return desc
    positive_rows = sorted(
        [r for r in rows if r.get("status") != "error" and float(r.get("total_return_pct", 0)) > 0],
        key=lambda r: float(r["total_return_pct"]),
        reverse=True,
    )
    positive_csv = date_dir / "positive_results.csv"
    with positive_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(positive_rows)

    # best_result.json
    successful = sorted(
        [r for r in rows if r.get("status") != "error" and "total_return_pct" in r],
        key=lambda r: float(r["total_return_pct"]),
        reverse=True,
    )
    best_json = date_dir / "best_result.json"
    with best_json.open("w", encoding="utf-8") as f:
        json.dump(successful[0] if successful else {}, f, indent=2, default=str)

    # Overall charts
    _save_overall_returns_chart(rows, date_dir / "overall_returns.png", date_label)
    _save_win_rate_chart(rows, date_dir / "win_rate_vs_return.png", date_label)

    # ------------------------------------------------------------------
    # Console summary
    # ------------------------------------------------------------------
    ok_rows    = [r for r in rows if r.get("status") != "error" and "total_return_pct" in r]
    error_rows = [r for r in rows if r.get("status") == "error"]
    pos_count  = sum(1 for r in ok_rows if float(r["total_return_pct"]) > 0)
    neg_count  = sum(1 for r in ok_rows if float(r["total_return_pct"]) <= 0)
    avg_return = (
        sum(float(r["total_return_pct"]) for r in ok_rows) / len(ok_rows)
        if ok_rows else 0.0
    )

    print(f"\n{'═'*55}")
    print(f"  Date           : {date_label}")
    print(f"  Symbols run    : {total}  ({len(ok_rows)} OK, {len(error_rows)} errors)")
    print(f"  Positive / Neg : {pos_count} / {neg_count}")
    print(f"  Average return : {avg_return:+.2f}%")
    if successful:
        best = successful[0]
        print(f"  Best symbol    : {best['symbol']}  →  {best['total_return_pct']:+.2f}%")
    if positive_rows:
        print(f"\nTop 5 positive:")
        for r in positive_rows[:5]:
            print(
                f"    {r['symbol']:<6s}  {float(r['total_return_pct']):+.2f}%  "
                f"({r.get('round_trips', 0)} trades)"
            )
    print(f"\nOutputs saved to: {date_dir.resolve()}")
    print(f"{'═'*55}\n")


if __name__ == "__main__":
    main()

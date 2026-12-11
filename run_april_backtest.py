"""run_april_backtest.py — Run scanner backtest for every April 2026 trading day
and print a consolidated multi-day performance summary.

Usage
-----
    python run_april_backtest.py --config config.yaml

    # Run specific dates only
    python run_april_backtest.py --config config.yaml --dates 2026-04-14 2026-04-15

    # Skip dates that already have results (fast re-run)
    python run_april_backtest.py --config config.yaml --skip-existing

    # Aggregate only (don't re-run simulations)
    python run_april_backtest.py --config config.yaml --aggregate-only

Output
------
    results_scanner/<date>/   — per-day outputs (same as run_scanner_backtest.py)
    results_scanner/april_summary.csv    — one row per day
    results_scanner/april_equity.png     — cumulative equity curve across all days
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

# ---------------------------------------------------------------------------
# April 2026 trading calendar
# ---------------------------------------------------------------------------
_NYSE_HOLIDAYS_APR2026 = {date(2026, 4, 3)}   # Good Friday

def _april_trading_days() -> list[str]:
    days = []
    d = date(2026, 4, 1)
    today = date.today()
    # Only include days that have fully closed (exclude today if it's still open)
    cutoff = today  # today's session may be incomplete; use < today
    while d < cutoff:
        if d.weekday() < 5 and d not in _NYSE_HOLIDAYS_APR2026 and d.month == 4:
            days.append(d.isoformat())
        d += timedelta(days=1)
    return days


# ---------------------------------------------------------------------------
# Run one date
# ---------------------------------------------------------------------------

def _run_date(date_str: str, config: str, output_dir: str) -> bool:
    """Invoke run_scanner_backtest.py for a single date. Returns True on success."""
    cmd = [
        sys.executable, "run_scanner_backtest.py",
        "--config", config,
        "--date", date_str,
        "--output-dir", output_dir,
    ]
    print(f"\n{'═'*60}")
    print(f"  Running {date_str} …")
    print(f"{'═'*60}")
    result = subprocess.run(cmd, text=True)
    return result.returncode == 0


# ---------------------------------------------------------------------------
# Aggregate results
# ---------------------------------------------------------------------------

def _load_summary(date_str: str, output_dir: str) -> dict | None:
    path = Path(output_dir) / date_str / "scanner_summary.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        data["date"] = date_str
        return data
    except Exception:
        return None


def _aggregate(summaries: list[dict], output_dir: str) -> None:
    """Print multi-day table and save CSV + cumulative equity chart."""
    if not summaries:
        print("No results to aggregate.")
        return

    rows = []
    for s in summaries:
        rows.append({
            "date":          s["date"],
            "return_pct":    s.get("total_return_pct", float("nan")),
            "final_equity":  s.get("final_equity", float("nan")),
            "max_dd_pct":    s.get("max_drawdown_pct", float("nan")),
            "sharpe":        s.get("annualized_sharpe", float("nan")),
            "round_trips":   s.get("round_trips", 0),
            "win_rate_pct":  s.get("win_rate_pct", float("nan")),
            "avg_pnl":       s.get("avg_round_trip_pnl", float("nan")),
            "switches":      s.get("num_symbol_switches", 0),
            "symbols":       len(s.get("symbols_traded", [])),
        })

    df = pd.DataFrame(rows).sort_values("date")

    # Save CSV
    out_dir = Path(output_dir)
    csv_path = out_dir / "april_summary.csv"
    df.to_csv(csv_path, index=False)

    # --- Print table ---
    print(f"\n{'═'*90}")
    print(f"  APRIL 2026 — MULTI-DAY SCANNER BACKTEST SUMMARY")
    print(f"{'═'*90}")
    hdr = (f"{'Date':<12}  {'Return':>7}  {'MaxDD':>7}  {'Sharpe':>7}  "
           f"{'Trips':>5}  {'WinRate':>7}  {'AvgPnL':>8}  {'Switches':>8}  {'Syms':>4}")
    print(hdr)
    print("─" * 90)
    for _, r in df.iterrows():
        ret = r["return_pct"]
        print(
            f"  {r['date']:<10}  {ret:>+7.2f}%  "
            f"{r['max_dd_pct']:>6.2f}%  {r['sharpe']:>7.3f}  "
            f"{int(r['round_trips']):>5}  {r['win_rate_pct']:>6.1f}%  "
            f"${r['avg_pnl']:>7.2f}  {int(r['switches']):>8}  {int(r['symbols']):>4}"
        )
    print("─" * 90)

    # Summary stats
    rets  = df["return_pct"].dropna()
    wins  = (rets > 0).sum()
    losses = (rets <= 0).sum()
    total_compound = 1.0
    initial = 10_000.0
    equity_seq = [initial]
    for r in df["return_pct"].dropna():
        equity_seq.append(equity_seq[-1] * (1 + r / 100))
    compound_return = (equity_seq[-1] / initial - 1) * 100

    print(f"  {'Days run':<20}: {len(df)}")
    print(f"  {'Positive days':<20}: {wins} ({wins/len(df)*100:.0f}%)")
    print(f"  {'Negative days':<20}: {losses} ({losses/len(df)*100:.0f}%)")
    print(f"  {'Avg daily return':<20}: {rets.mean():+.2f}%")
    print(f"  {'Best day':<20}: {rets.max():+.2f}%  ({df.loc[rets.idxmax(), 'date']})")
    print(f"  {'Worst day':<20}: {rets.min():+.2f}%  ({df.loc[rets.idxmin(), 'date']})")
    print(f"  {'Compounded return':<20}: {compound_return:+.2f}%  (${equity_seq[-1]:,.2f} final)")
    print(f"  {'Avg round-trips/day':<20}: {df['round_trips'].mean():.1f}")
    print(f"  {'Avg win rate':<20}: {df['win_rate_pct'].mean():.1f}%")
    print(f"{'═'*90}")
    print(f"  Summary CSV saved to: {csv_path}")

    # --- Cumulative equity chart ---
    _plot_cumulative(df, equity_seq, out_dir)


def _plot_cumulative(df: pd.DataFrame, equity_seq: list[float], out_dir: Path) -> None:
    dates = pd.to_datetime(df["date"].tolist())

    fig, axes = plt.subplots(3, 1, figsize=(12, 10),
                             gridspec_kw={"height_ratios": [3, 1, 1]})
    fig.suptitle("April 2026 — Cross-Sectional Scanner  |  Cumulative Performance",
                 fontsize=13, fontweight="bold")

    # Panel 1: cumulative equity
    ax1 = axes[0]
    eq_vals = equity_seq[1:]  # one per completed day
    colors = ["#2ecc71" if v >= equity_seq[i] else "#e74c3c"
              for i, v in enumerate(eq_vals)]
    ax1.axhline(10_000, color="#888", lw=0.8, ls="--", label="Starting $10,000")
    ax1.plot(dates, eq_vals, color="#3498db", lw=2, marker="o", ms=5)
    for i, (d, e, c) in enumerate(zip(dates, eq_vals, colors)):
        ax1.bar(d, e - 10_000, bottom=10_000, color=c, alpha=0.3, width=0.6)
    ax1.set_ylabel("Equity ($)")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Panel 2: daily return bar chart
    ax2 = axes[1]
    rets = df["return_pct"].tolist()
    bar_colors = ["#2ecc71" if r > 0 else "#e74c3c" for r in rets]
    ax2.bar(dates, rets, color=bar_colors, alpha=0.8, width=0.6)
    ax2.axhline(0, color="#888", lw=0.8)
    ax2.set_ylabel("Daily Return (%)")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+.1f}%"))
    ax2.grid(True, alpha=0.3)

    # Panel 3: round-trips per day
    ax3 = axes[2]
    ax3.bar(dates, df["round_trips"].tolist(), color="#9b59b6", alpha=0.7, width=0.6)
    ax3.set_ylabel("Round-trips")
    ax3.grid(True, alpha=0.3)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=range(5)))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=8)

    plt.tight_layout()
    chart_path = out_dir / "april_equity.png"
    plt.savefig(chart_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Equity chart   saved to: {chart_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-day April scanner backtest runner")
    parser.add_argument("--config",         default="config.yaml")
    parser.add_argument("--output-dir",     default="results_scanner")
    parser.add_argument("--dates",          nargs="+", default=None,
                        help="Override dates to run (default: all April trading days)")
    parser.add_argument("--skip-existing",  action="store_true",
                        help="Skip dates that already have scanner_summary.json")
    parser.add_argument("--aggregate-only", action="store_true",
                        help="Skip simulation; just aggregate existing results")
    args = parser.parse_args()

    trading_days = args.dates if args.dates else _april_trading_days()
    out_dir = args.output_dir

    print(f"\nApril 2026 scanner backtest — {len(trading_days)} trading days")
    print(f"Dates: {trading_days}")

    if not args.aggregate_only:
        failed = []
        for date_str in trading_days:
            summary_path = Path(out_dir) / date_str / "scanner_summary.json"
            if args.skip_existing and summary_path.exists():
                print(f"  {date_str}: skipping (results exist)")
                continue
            ok = _run_date(date_str, args.config, out_dir)
            if not ok:
                print(f"  WARNING: {date_str} failed — skipping in aggregation")
                failed.append(date_str)
        if failed:
            print(f"\nFailed dates: {failed}")

    # Aggregate whatever results exist
    summaries = []
    for date_str in trading_days:
        s = _load_summary(date_str, out_dir)
        if s:
            summaries.append(s)
        else:
            print(f"  WARNING: no results for {date_str} — skipping")

    _aggregate(summaries, out_dir)


if __name__ == "__main__":
    main()

"""Replay scanner backtest results applying a morning-only entry cutoff.

Reads results_scanner/<date>/scanner_trades.csv and recomputes per-day
metrics as if new entries were blocked after a cutoff time (default 12:00).

Logic: each BUY after the cutoff (and its matched SELL) is removed.  The
scanner, when blocked from new entries, simply sits in cash — so dropping
the blocked round-trips gives the exact outcome the cutoff would produce
for the allow_mid_position_switch=false configuration (entries fire on
buy_signal while flat, one round-trip at a time).

Outputs to results_scanner_morning/<date>/ and writes an aggregate
april_summary.csv + april_equity.png at the root.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path("/sessions/awesome-wonderful-newton/mnt/Claude_Cowork")
SRC = BASE / "results_scanner"
DST = BASE / "results_scanner_morning"
DST.mkdir(exist_ok=True)

# Cutoff: 12:00 local (entries blocked at/after this)
CUTOFF_HHMM = (12, 0)
INITIAL_CASH = 10_000.0
COMMISSION_PCT = 0.001
POSITION_SIZE_PCT = 0.95

DATES = [
    "2026-04-01", "2026-04-02", "2026-04-06", "2026-04-07", "2026-04-08",
    "2026-04-09", "2026-04-10", "2026-04-13", "2026-04-14", "2026-04-15",
    "2026-04-16", "2026-04-17",
]


def _cutoff_ts(date_str: str) -> dt.datetime:
    y, m, d = map(int, date_str.split("-"))
    return dt.datetime(y, m, d, CUTOFF_HHMM[0], CUTOFF_HHMM[1])


def _replay_day(date_str: str) -> dict:
    src_day = SRC / date_str
    dst_day = DST / date_str
    dst_day.mkdir(exist_ok=True)

    trades_in = pd.read_csv(src_day / "scanner_trades.csv")
    trades_in["date"] = pd.to_datetime(trades_in["date"])
    cutoff = _cutoff_ts(date_str)

    # Pair BUY→SELL sequentially (matches sim: one open position at a time)
    keep_rows = []
    i = 0
    blocked_pairs = 0
    dropped_entries = 0
    while i < len(trades_in):
        row = trades_in.iloc[i]
        if row["side"] == "BUY":
            # Find its matching SELL (next row, same symbol)
            j = i + 1
            while j < len(trades_in) and not (
                trades_in.iloc[j]["side"] == "SELL"
                and trades_in.iloc[j]["symbol"] == row["symbol"]
            ):
                j += 1
            if row["date"] >= cutoff:
                # Blocked entry — drop BUY and its SELL
                dropped_entries += 1
                blocked_pairs += 1
                i = j + 1
                continue
            else:
                keep_rows.append(row)
                if j < len(trades_in):
                    keep_rows.append(trades_in.iloc[j])
                i = j + 1
        else:
            # SELL without matching BUY (shouldn't happen) — keep anyway
            keep_rows.append(row)
            i += 1

    trades_out = pd.DataFrame(keep_rows)

    # --- Simulate equity forward through kept trades ---
    cash = INITIAL_CASH
    shares = 0
    entry_price = None
    equity_by_min: list[tuple[dt.datetime, float]] = []

    # Build a timeline of equity checkpoints — mark between trades using
    # last known price.  For simplicity we snapshot at each trade event and
    # at market close.
    events: list[tuple[dt.datetime, str, dict]] = []
    for _, t in trades_out.iterrows():
        events.append((t["date"], t["side"], t.to_dict()))

    # Add a final close-of-day marker
    last_date = dt.datetime.fromisoformat(f"{date_str}T16:00:00")
    events.append((last_date, "EOD", {}))

    pnl_sum = 0.0
    round_trips = 0
    wins = 0
    last_eq = INITIAL_CASH
    for ts, side, info in events:
        if side == "BUY":
            price = float(info["price"])
            sh = int(info["shares"])
            gross = price * sh
            fee = float(info["fee"])
            cash -= gross + fee
            shares = sh
            entry_price = price
        elif side == "SELL":
            price = float(info["price"])
            sh = int(info["shares"])
            gross = price * sh
            fee = float(info["fee"])
            cash += gross - fee
            round_trip_pnl = (price - entry_price) * sh - fee - (entry_price * sh * COMMISSION_PCT)
            pnl_sum += round_trip_pnl
            round_trips += 1
            if round_trip_pnl > 0:
                wins += 1
            shares = 0
            entry_price = None
        equity = cash + (shares * (entry_price or 0))
        last_eq = equity
        equity_by_min.append((ts, equity))

    final_equity = cash  # flat at EOD
    total_return_pct = (final_equity / INITIAL_CASH - 1) * 100

    # Compute max drawdown from equity sequence
    peak = INITIAL_CASH
    max_dd = 0.0
    for _, eq in equity_by_min:
        if eq > peak:
            peak = eq
        dd = (eq - peak) / peak
        if dd < max_dd:
            max_dd = dd
    max_dd_pct = max_dd * 100

    win_rate = (wins / round_trips * 100) if round_trips else 0.0
    avg_pnl = (pnl_sum / round_trips) if round_trips else 0.0

    # Sharpe: use per-trade returns (coarse, but matches intent for small N)
    # We re-use equity curve per event for a rough daily sharpe similar to baseline.
    eq_series = pd.Series([e for _, e in equity_by_min])
    returns = eq_series.pct_change().dropna()
    if not returns.empty and returns.std() > 0:
        # Annualization factor: 252 trading days * ~390 events/day ~ 98280
        ann = (252 * 390) ** 0.5 if len(returns) > 10 else 252 ** 0.5
        sharpe = float(returns.mean() / returns.std() * ann)
    else:
        sharpe = 0.0

    symbols_traded = sorted(trades_out[trades_out["side"] == "BUY"]["symbol"].unique().tolist())

    summary = {
        "initial_cash": INITIAL_CASH,
        "final_equity": round(final_equity, 2),
        "total_return_pct": round(total_return_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "annualized_sharpe": round(sharpe, 3),
        "num_trades": int(len(trades_out)),
        "round_trips": round_trips,
        "win_rate_pct": round(win_rate, 2),
        "avg_round_trip_pnl": round(avg_pnl, 2),
        "num_symbol_switches": 0,
        "symbols_traded": symbols_traded,
        "entry_cutoff": f"{CUTOFF_HHMM[0]:02d}:{CUTOFF_HHMM[1]:02d}",
        "entries_blocked_by_cutoff": blocked_pairs,
        "baseline_num_trades": int(len(trades_in)),
    }

    # Save outputs
    (dst_day / "scanner_summary.json").write_text(json.dumps(summary, indent=2))
    trades_out.to_csv(dst_day / "scanner_trades.csv", index=False)

    return {
        "date": date_str,
        "return_pct": total_return_pct,
        "final_equity": final_equity,
        "max_dd_pct": max_dd_pct,
        "sharpe": sharpe,
        "round_trips": round_trips,
        "win_rate_pct": win_rate,
        "avg_pnl": avg_pnl,
        "switches": 0,
        "symbols": len(symbols_traded),
        "blocked": blocked_pairs,
    }


def main() -> None:
    rows = []
    for d in DATES:
        r = _replay_day(d)
        rows.append(r)
        print(f"{d}  ret={r['return_pct']:+.2f}%  "
              f"trips={r['round_trips']:>2d}  wr={r['win_rate_pct']:5.1f}%  "
              f"blocked={r['blocked']}")

    df = pd.DataFrame(rows).sort_values("date")
    df.to_csv(DST / "april_summary.csv", index=False)

    # Cumulative equity (compounded across days)
    initial = INITIAL_CASH
    equity_seq = [initial]
    for r in df["return_pct"]:
        equity_seq.append(equity_seq[-1] * (1 + r / 100))
    compound = (equity_seq[-1] / initial - 1) * 100

    print(f"\n{'='*70}")
    print(f"  MORNING-ONLY SCANNER (entries blocked at/after {CUTOFF_HHMM[0]:02d}:{CUTOFF_HHMM[1]:02d})")
    print(f"{'='*70}")
    print(f"  Days run            : {len(df)}")
    print(f"  Positive days       : {(df['return_pct'] > 0).sum()}")
    print(f"  Negative days       : {(df['return_pct'] < 0).sum()}")
    print(f"  Flat days           : {(df['return_pct'] == 0).sum()}")
    print(f"  Avg daily return    : {df['return_pct'].mean():+.2f}%")
    print(f"  Best day            : {df['return_pct'].max():+.2f}%")
    print(f"  Worst day           : {df['return_pct'].min():+.2f}%")
    print(f"  Sum PnL (per $10k)  : ${df['return_pct'].sum() * 100:+.2f}")
    print(f"  Compounded return   : {compound:+.2f}%  (${equity_seq[-1]:,.2f} final)")
    print(f"  Avg round-trips/day : {df['round_trips'].mean():.1f}")
    print(f"  Avg win rate        : {df['win_rate_pct'].mean():.1f}%")
    print(f"  Total entries blocked: {df['blocked'].sum()}")

    # Plot
    dates = pd.to_datetime(df["date"].tolist())
    fig, axes = plt.subplots(3, 1, figsize=(12, 10),
                             gridspec_kw={"height_ratios": [3, 1, 1]})
    fig.suptitle(f"April 2026 — Morning-Only Scanner (cutoff {CUTOFF_HHMM[0]:02d}:{CUTOFF_HHMM[1]:02d})",
                 fontsize=13, fontweight="bold")
    ax1 = axes[0]
    ax1.axhline(initial, color="#888", lw=0.8, ls="--", label=f"Starting ${initial:,.0f}")
    ax1.plot(dates, equity_seq[1:], color="#3498db", lw=2, marker="o", ms=5)
    for i, (d_, e) in enumerate(zip(dates, equity_seq[1:])):
        c = "#2ecc71" if e >= equity_seq[i] else "#e74c3c"
        ax1.bar(d_, e - initial, bottom=initial, color=c, alpha=0.3, width=0.6)
    ax1.set_ylabel("Equity ($)")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    rets = df["return_pct"].tolist()
    ax2.bar(dates, rets,
            color=["#2ecc71" if r > 0 else "#e74c3c" for r in rets],
            alpha=0.8, width=0.6)
    ax2.axhline(0, color="#888", lw=0.8)
    ax2.set_ylabel("Daily Return (%)")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+.1f}%"))
    ax2.grid(True, alpha=0.3)

    ax3 = axes[2]
    ax3.bar(dates, df["round_trips"].tolist(), color="#9b59b6", alpha=0.7, width=0.6)
    ax3.set_ylabel("Round-trips")
    ax3.grid(True, alpha=0.3)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=range(5)))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=8)

    plt.tight_layout()
    plt.savefig(DST / "april_equity.png", dpi=130, bbox_inches="tight")
    plt.close()
    print(f"\n  Summary: {DST / 'april_summary.csv'}")
    print(f"  Chart:   {DST / 'april_equity.png'}")


if __name__ == "__main__":
    main()

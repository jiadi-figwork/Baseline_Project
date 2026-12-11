"""Validate the multi-position simulator on YTD data.

Test 1 (regression): max_positions=1 should closely match the single-position
                     simulator on the same 5-sym + buffer=30 setup.
                     NOTE: exact parity isn't guaranteed because:
                       - Single-position sim has mid-position-switch handling
                         and per-scan prints we don't replicate
                       - Multi-position deduplicates symbols across slots,
                         which has no effect at N=1
                     But YTD compound return should be very close.

Test 2 (main question): does N=2 or N=3 beat N=1?
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
from quantbot.config import load_config
from quantbot.strategy import prepare_signals
from run_ytd_universe_scanner import _find_csv, _load_symbol_data, _compound, RTH_START, RTH_END, _slice_day
from run_scanner_multi import run_scanner_multi_sim

DATA_DIR = Path("data/market_data_2026_ytd")
FIVE = ["XLK", "XLE", "XLV", "GLD", "TLT"]


def _load(syms):
    return {s: _load_symbol_data(_find_csv(DATA_DIR, s)) for s in syms}


def _run_one_day_multi(trade_date, symbol_data, cfg, max_positions, verbose=False):
    """Multi-position equivalent of _run_one_day."""
    bt = cfg["backtest"]
    strat = cfg["strategy"]

    rth_start = trade_date + RTH_START
    rth_end = trade_date + RTH_END

    universe_signals: dict[str, pd.DataFrame] = {}
    for symbol, full_df in symbol_data.items():
        day_df = _slice_day(full_df, trade_date)
        if day_df.empty:
            continue
        sig = prepare_signals(day_df, strat)
        exec_sig = sig.loc[(sig.index >= rth_start) & (sig.index <= rth_end)].copy()
        if exec_sig.empty:
            continue
        universe_signals[symbol] = exec_sig

    if not universe_signals:
        return None

    trades, equity_rows, _ = run_scanner_multi_sim(
        universe_signals=universe_signals,
        initial_cash=float(bt["initial_cash"]),
        position_size_pct=float(bt["position_size_pct"]),
        commission_pct=float(bt["commission_pct"]),
        stop_loss_pct=float(strat.get("stop_loss_pct", 0.0)),
        take_profit_pct=float(strat.get("take_profit_pct", 0.0)),
        scan_interval_bars=int(strat.get("scan_interval_bars", 10)),
        min_score=float(strat.get("min_score_threshold", 0.0)),
        open_buffer_bars=int(strat.get("open_buffer_bars", 30)),
        min_hold_bars=int(strat.get("min_hold_bars", 10)),
        entry_cutoff_bars=int(strat.get("entry_cutoff_bars", 0)),
        profit_giveback_pct=float(strat.get("profit_giveback_pct", 0.0)),
        giveback_min_hold_bars=int(strat.get("giveback_min_hold_bars", 0)),
        max_positions=max_positions,
        verbose=verbose,
    )
    if not equity_rows:
        return None

    initial_cash = float(bt["initial_cash"])
    final_equity = float(equity_rows[-1]["equity"])
    return {
        "total_return_pct": (final_equity / initial_cash - 1.0) * 100,
        "round_trips": sum(1 for t in trades if t["side"] == "SELL"),
        "n_buys": sum(1 for t in trades if t["side"] == "BUY"),
        "n_sells": sum(1 for t in trades if t["side"] == "SELL"),
    }


def _run_ytd(sd, base_cfg, max_positions):
    all_dates = sorted({d for df in sd.values() for d in df.index.normalize().unique()})
    returns, trips = [], 0
    for dt in all_dates:
        try:
            cfg = copy.deepcopy(base_cfg)
            r = _run_one_day_multi(dt, sd, cfg, max_positions, verbose=False)
        except Exception as e:
            print(f"  ERROR on {dt.date()}: {e}")
            continue
        if r is None:
            continue
        returns.append(r["total_return_pct"])
        trips += r["round_trips"]
    return {
        "ret": round(_compound(returns) if returns else 0, 3),
        "trips": trips,
        "w": sum(1 for r in returns if r > 0),
        "l": sum(1 for r in returns if r < 0),
        "worst": round(min(returns), 3) if returns else 0,
        "best": round(max(returns), 3) if returns else 0,
        "std": round(pd.Series(returns).std(), 3) if returns else 0,
    }


def main():
    base_cfg = load_config("config.yaml")
    sd = _load(FIVE)

    configs = [
        ("N=1 (regression)", 1),
        ("N=2",              2),
        ("N=3",              3),
        ("N=4",              4),
        ("N=5 (full univ.)", 5),
    ]

    print(f"Multi-position sweep on 5-sym universe ({FIVE}) with buffer=30, gb=0.5, stop=0.008\n")
    results = []
    t0 = time.time()
    for i, (label, n) in enumerate(configs, 1):
        ts = time.time()
        r = _run_ytd(sd, base_cfg, n)
        r["label"] = label
        r["n"] = n
        results.append(r)
        print(f"[{i}/{len(configs)}] {label:<20s} ret={r['ret']:+6.3f}%  "
              f"trips={r['trips']:>3d}  W/L={r['w']}/{r['l']}  "
              f"best={r['best']:+.2f}  worst={r['worst']:+.2f}  σ={r['std']:.3f}%  "
              f"({time.time()-ts:.1f}s)")
    print(f"\nTotal {time.time()-t0:.1f}s\n")

    df = pd.DataFrame(results).sort_values("ret", ascending=False)
    print(df[["label", "n", "ret", "trips", "w", "l", "worst", "best", "std"]].to_string(index=False))

    out = "results_ytd_scanner_optimized/_multipos_results.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")

    # Reference: single-position tier-1 winner was +7.774% (307 trips).
    # If N=1 here is within ~10% of that, the multi-position harness is sound.
    print("\nReference: single-position sim on same config = +7.774% YTD, 307 trips.")


if __name__ == "__main__":
    main()

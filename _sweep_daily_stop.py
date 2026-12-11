"""Test a daily-loss circuit breaker on the 5-sym + buffer=30 winner.

The 5 worst days summed to -2.05%, and they share a pattern: multiple
small losing trades, often on XLK during a choppy session with no clear
trending symbol.  A daily_stop_pct parameter closes the position and blocks
new entries for the rest of the session once intraday PnL drops below -X%.

Goal: turn -0.65% (Feb 10, XLK 3 whipsaws) into -0.30-0.40% by catching
the stop early, without sacrificing good-day upside.
"""
from __future__ import annotations

import copy, sys, time
from pathlib import Path
import pandas as pd

sys.path.insert(0, "src")
from quantbot.config import load_config
from run_ytd_universe_scanner import (_find_csv, _load_symbol_data, _run_one_day, _compound)

DATA_DIR = Path("data/market_data_2026_ytd")
FIVE = ["XLK", "XLE", "XLV", "GLD", "TLT"]


def _load(syms):
    return {s: _load_symbol_data(_find_csv(DATA_DIR, s)) for s in syms}


def _run(sd, base_cfg, daily_stop_pct):
    strat = base_cfg["strategy"]
    all_dates = sorted({d for df in sd.values() for d in df.index.normalize().unique()})
    returns, trips = [], 0
    stopped_days = 0
    for dt in all_dates:
        try:
            r = _run_one_day(
                trade_date=dt, symbol_data=sd, cfg=base_cfg,
                scan_interval=int(strat.get("scan_interval_bars", 10)),
                min_score=float(strat.get("min_score_threshold", 0.0)),
                open_buffer_bars=int(strat.get("open_buffer_bars", 30)),
                min_hold_bars=int(strat.get("min_hold_bars", 10)),
                allow_mid_position_switch=bool(strat.get("allow_mid_position_switch", False)),
                entry_cutoff_bars=int(strat.get("entry_cutoff_bars", 0)),
                profit_giveback_pct=float(strat.get("profit_giveback_pct", 0.0)),
                giveback_min_hold_bars=int(strat.get("giveback_min_hold_bars", 0)),
                daily_stop_pct=daily_stop_pct,
                out_dir=None,
            )
        except Exception as e:
            continue
        if r is None:
            continue
        ret = float(r.summary.get("total_return_pct", 0))
        returns.append(ret)
        trips += int(r.summary.get("round_trips", 0))
        # Count days where daily_stop actually fired (any SELL with reason=daily_stop)
        # We can't read the per-bar trades easily from this signature, so we infer
        # circuit-breaker days by counting days with <= -daily_stop_pct*100 * 0.95
        # (allowing a tiny overshoot from the triggering bar).
    return {
        "ret": round(_compound(returns) if returns else 0, 3),
        "trips": trips,
        "w": sum(1 for r in returns if r > 0),
        "l": sum(1 for r in returns if r < 0),
        "worst": round(min(returns), 3) if returns else 0,
        "best": round(max(returns), 3) if returns else 0,
        "std": round(pd.Series(returns).std(), 3) if returns else 0,
        "days_under_-0.3": sum(1 for r in returns if r <= -0.3),
        "days_under_-0.5": sum(1 for r in returns if r <= -0.5),
    }


def main():
    base_cfg = load_config("config.yaml")
    sd = _load(FIVE)

    levels = [0.0, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.010]

    print(f"Daily-stop circuit breaker sweep on 5-sym + buffer=30 winner\n")
    results = []
    t0 = time.time()
    for i, lvl in enumerate(levels, 1):
        ts = time.time()
        r = _run(sd, base_cfg, lvl)
        label = f"disabled" if lvl == 0.0 else f"stop@-{lvl*100:.1f}%"
        r["label"] = label
        r["daily_stop_pct"] = lvl
        results.append(r)
        print(f"[{i}/{len(levels)}] {label:<15s} ret={r['ret']:+6.3f}%  "
              f"trips={r['trips']:>3d}  W/L={r['w']}/{r['l']}  "
              f"worst={r['worst']:+.2f}  best={r['best']:+.2f}  σ={r['std']:.3f}%  "
              f"days≤-0.3%={r['days_under_-0.3']}  days≤-0.5%={r['days_under_-0.5']}  "
              f"({time.time()-ts:.1f}s)")

    print(f"\nTotal {time.time()-t0:.1f}s\n")
    df = pd.DataFrame(results).sort_values("ret", ascending=False)
    cols = ["label", "daily_stop_pct", "ret", "trips", "w", "l",
            "worst", "best", "std", "days_under_-0.3", "days_under_-0.5"]
    print(df[cols].to_string(index=False))
    out = "results_ytd_scanner_optimized/_daily_stop_results.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()

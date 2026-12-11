"""Test a consecutive-losing-trades circuit breaker.

After N back-to-back losing round-trips in one session, block further entries
(but don't force-close the currently-open position).  Targets the Feb-10-style
failure: the scanner keeps picking the same choppy symbol and gets stopped
three times in a row.  Unlike the daily-stop sweep, this rule doesn't kill
intraday recoveries because a single winning trade resets the counter.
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


def _run(sd, base_cfg, max_consec):
    strat = base_cfg["strategy"]
    all_dates = sorted({d for df in sd.values() for d in df.index.normalize().unique()})
    returns, trips = [], 0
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
                daily_stop_pct=0.0,
                max_consecutive_losses=max_consec,
                out_dir=None,
            )
        except Exception as e:
            continue
        if r is None:
            continue
        ret = float(r.summary.get("total_return_pct", 0))
        returns.append(ret)
        trips += int(r.summary.get("round_trips", 0))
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

    levels = [0, 2, 3, 4, 5]  # 0 = disabled

    print(f"Consecutive-loss circuit breaker sweep on 5-sym + buffer=30 winner\n")
    results = []
    t0 = time.time()
    for i, n in enumerate(levels, 1):
        ts = time.time()
        r = _run(sd, base_cfg, n)
        label = "disabled" if n == 0 else f"stop@{n}-losses"
        r["label"] = label
        r["max_consec"] = n
        results.append(r)
        print(f"[{i}/{len(levels)}] {label:<18s} ret={r['ret']:+6.3f}%  "
              f"trips={r['trips']:>3d}  W/L={r['w']}/{r['l']}  "
              f"worst={r['worst']:+.2f}  best={r['best']:+.2f}  σ={r['std']:.3f}%  "
              f"days≤-0.3%={r['days_under_-0.3']}  days≤-0.5%={r['days_under_-0.5']}  "
              f"({time.time()-ts:.1f}s)")

    print(f"\nTotal {time.time()-t0:.1f}s\n")
    df = pd.DataFrame(results).sort_values("ret", ascending=False)
    cols = ["label", "max_consec", "ret", "trips", "w", "l",
            "worst", "best", "std", "days_under_-0.3", "days_under_-0.5"]
    print(df[cols].to_string(index=False))
    out = "results_ytd_scanner_optimized/_consec_loss_results.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()

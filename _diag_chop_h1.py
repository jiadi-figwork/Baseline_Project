"""Diagnose which H1 day the chop detector (W=30, a=0.5) made worse than baseline.

Full sweep showed chop's H1 worst was -0.83% vs baseline's -0.65%.  So some
day that was fine (or differently bad) under raw cumsum became the new
worst under chop weighting.  Print per-day deltas and flag the top movers.
"""
from __future__ import annotations

import copy, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, "src")
from quantbot.config import load_config
from run_ytd_universe_scanner import (_find_csv, _load_symbol_data, _run_one_day)

DATA_DIR = Path("data/market_data_2026_ytd")
FIVE = ["XLK", "XLE", "XLV", "GLD", "TLT"]


def _run_one(sd, base_cfg, W, alpha, col, dt):
    cfg = copy.deepcopy(base_cfg)
    cfg["strategy"]["chop_window_bars"] = W
    cfg["strategy"]["chop_weight_alpha"] = alpha
    strat = cfg["strategy"]
    try:
        r = _run_one_day(
            trade_date=dt, symbol_data=sd, cfg=cfg,
            scan_interval=int(strat.get("scan_interval_bars", 10)),
            min_score=float(strat.get("min_score_threshold", 0.0)),
            open_buffer_bars=int(strat.get("open_buffer_bars", 30)),
            min_hold_bars=int(strat.get("min_hold_bars", 10)),
            allow_mid_position_switch=bool(strat.get("allow_mid_position_switch", False)),
            entry_cutoff_bars=int(strat.get("entry_cutoff_bars", 0)),
            profit_giveback_pct=float(strat.get("profit_giveback_pct", 0.0)),
            giveback_min_hold_bars=int(strat.get("giveback_min_hold_bars", 0)),
            daily_stop_pct=0.0,
            max_consecutive_losses=0,
            score_column=col,
            out_dir=None,
        )
    except Exception:
        return None
    if r is None:
        return None
    return {
        "date": dt.strftime("%Y-%m-%d"),
        "ret": float(r.summary.get("total_return_pct", 0)),
        "trips": int(r.summary.get("round_trips", 0)),
    }


def main():
    base_cfg = load_config("config.yaml")
    sd = {s: _load_symbol_data(_find_csv(DATA_DIR, s)) for s in FIVE}

    all_dates = sorted({d for df in sd.values() for d in df.index.normalize().unique()})

    rows = []
    for dt in all_dates:
        b = _run_one(sd, base_cfg, 0, 1.0, "ma_gap_cumsum", dt)
        c = _run_one(sd, base_cfg, 30, 0.5, "ma_gap_cumsum_chop", dt)
        if b is None or c is None:
            continue
        rows.append({
            "date": b["date"],
            "baseline_ret": round(b["ret"], 3),
            "chop_ret": round(c["ret"], 3),
            "delta": round(c["ret"] - b["ret"], 3),
            "baseline_trips": b["trips"],
            "chop_trips": c["trips"],
        })

    df = pd.DataFrame(rows)
    print(f"\nAll {len(df)} days, biggest HURT by chop detector:\n")
    print(df.sort_values("delta").head(10).to_string(index=False))
    print(f"\nBiggest HELPED by chop detector:\n")
    print(df.sort_values("delta", ascending=False).head(10).to_string(index=False))
    print(f"\nSummary stats on delta (chop_ret - baseline_ret):")
    print(f"  mean   = {df['delta'].mean():+.4f}%")
    print(f"  median = {df['delta'].median():+.4f}%")
    print(f"  >0     = {(df['delta'] > 0).sum():>2d} days  ({(df['delta'] > 0).mean()*100:.1f}%)")
    print(f"  <0     = {(df['delta'] < 0).sum():>2d} days  ({(df['delta'] < 0).mean()*100:.1f}%)")
    print(f"  =0     = {(df['delta'] == 0).sum():>2d} days")
    df.to_csv("results_ytd_scanner_optimized/_chop_daily_deltas.csv", index=False)


if __name__ == "__main__":
    main()

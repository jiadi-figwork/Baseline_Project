"""H1 vs H2 robustness check for the chop detector winners.

Full-YTD sweep said W=30, alpha=0.5 earns +9.588% vs +7.774% baseline
(+1.81% uplift, 62% vs 55% win rate).  But we're sweeping against the same
73-day window we've already tuned buffer=30 / DROP-XLF on.  An effect that
only shows up in one half is overfit; a real signal improvement shows up
in both.

Halves:
  H1  = 2026-01-01 → 2026-02-28   (Jan-Feb, 39 trading days)
  H2  = 2026-03-01 → 2026-04-20   (Mar-mid-Apr, 34 trading days)

Pass criteria:
  - Chop config beats baseline in BOTH halves
  - Worst-day doesn't degrade materially in either half
  - Win-rate lift is consistent across halves

Fail = chop detector is just fitting noise.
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


def _run_window(sd, base_cfg, chop_window, chop_alpha, score_col, start, end):
    cfg = copy.deepcopy(base_cfg)
    cfg["strategy"]["chop_window_bars"] = chop_window
    cfg["strategy"]["chop_weight_alpha"] = chop_alpha
    strat = cfg["strategy"]
    all_dates = sorted({d for df in sd.values() for d in df.index.normalize().unique()})
    dates = [d for d in all_dates if start <= d <= end]

    returns, trips = [], 0
    for dt in dates:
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
                score_column=score_col,
                out_dir=None,
            )
        except Exception:
            continue
        if r is None:
            continue
        returns.append(float(r.summary.get("total_return_pct", 0)))
        trips += int(r.summary.get("round_trips", 0))
    return {
        "n_days": len(dates),
        "ret": round(_compound(returns) if returns else 0, 3),
        "daily_avg": round(sum(returns)/len(returns) if returns else 0, 4),
        "trips": trips,
        "w": sum(1 for r in returns if r > 0),
        "l": sum(1 for r in returns if r < 0),
        "worst": round(min(returns), 3) if returns else 0,
        "best": round(max(returns), 3) if returns else 0,
        "std": round(pd.Series(returns).std(), 3) if returns else 0,
        "days_under_-0.3": sum(1 for r in returns if r <= -0.3),
    }


def main():
    base_cfg = load_config("config.yaml")
    sd = _load(FIVE)

    windows = [
        ("FULL YTD",   pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-31")),
        ("H1 Jan-Feb", pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-28")),
        ("H2 Mar-Apr", pd.Timestamp("2026-03-01"), pd.Timestamp("2026-04-30")),
    ]
    configs = [
        ("baseline (raw cumsum)", 0,  1.0, "ma_gap_cumsum"),
        ("chop W=30 a=0.5",       30, 0.5, "ma_gap_cumsum_chop"),
        ("chop W=30 a=1.0",       30, 1.0, "ma_gap_cumsum_chop"),
    ]

    rows = []
    t0 = time.time()
    for win_label, start, end in windows:
        print(f"\n══════ {win_label} ({start.date()} → {end.date()}) ══════")
        for cfg_label, W, alpha, col in configs:
            ts = time.time()
            r = _run_window(sd, base_cfg, W, alpha, col, start, end)
            r["window"] = win_label
            r["config"] = cfg_label
            rows.append(r)
            print(f"  {cfg_label:<24s} n={r['n_days']:>2d}  ret={r['ret']:+6.3f}%  "
                  f"avg={r['daily_avg']:+.4f}  trips={r['trips']:>3d}  "
                  f"W/L={r['w']}/{r['l']}  worst={r['worst']:+.2f}  "
                  f"σ={r['std']:.3f}%  d≤-0.3={r['days_under_-0.3']}  "
                  f"({time.time()-ts:.1f}s)")

    print(f"\nTotal {time.time()-t0:.1f}s\n")
    df = pd.DataFrame(rows)
    out = "results_ytd_scanner_optimized/_chop_robustness_results.csv"
    df.to_csv(out, index=False)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()

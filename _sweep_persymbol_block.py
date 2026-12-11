"""Sweep max_per_symbol_losses on top of the chop-detector baseline.

The chop detector lifted YTD to +9.588% but introduced a new worst-day
of -0.83% (was -0.65%).  Hypothesis: on that bad day the scanner keeps
re-picking the same symbol after losing trips — blocking just that
symbol (not the whole session) should cut the tail while preserving
the other symbols' entry path.

Unlike the session-wide consecutive-loss breaker (which cost -0.95%
YTD to save -0.25% tail), the per-symbol variant only disables the
culprit, so the scanner rotates to the next-best candidate instead of
going dormant.

Sweep: max_per_symbol_losses ∈ {0, 1, 2, 3, 4}.  All three windows
(FULL/H1/H2) reported so we can check robustness.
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


def _run_window(sd, base_cfg, max_losses, start, end):
    strat = base_cfg["strategy"]
    all_dates = sorted({d for df in sd.values() for d in df.index.normalize().unique()})
    dates = [d for d in all_dates if start <= d <= end]
    returns, trips = [], 0
    for dt in dates:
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
                max_consecutive_losses=0,
                max_per_symbol_losses=max_losses,
                score_column=None,  # reads from config → ma_gap_cumsum_chop
                out_dir=None,
            )
        except Exception:
            continue
        if r is None:
            continue
        returns.append(float(r.summary.get("total_return_pct", 0)))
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
    }


def main():
    base_cfg = load_config("config.yaml")
    sd = _load(FIVE)

    windows = [
        ("FULL YTD",   pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-31")),
        ("H1 Jan-Feb", pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-28")),
        ("H2 Mar-Apr", pd.Timestamp("2026-03-01"), pd.Timestamp("2026-04-30")),
    ]
    levels = [0, 1, 2, 3, 4]   # 0 = disabled (chop detector alone)

    print(f"Per-symbol loss block sweep (on chop-detector W=30, a=0.5 baseline)\n")
    rows = []
    t0 = time.time()
    for n in levels:
        label = "disabled" if n == 0 else f"block@{n}"
        for win_label, start, end in windows:
            ts = time.time()
            r = _run_window(sd, base_cfg, n, start, end)
            r["label"] = label
            r["max_per_symbol_losses"] = n
            r["window"] = win_label
            rows.append(r)
            print(f"  {label:<10s} {win_label:<12s} ret={r['ret']:+6.3f}%  "
                  f"trips={r['trips']:>3d}  W/L={r['w']}/{r['l']}  "
                  f"worst={r['worst']:+.2f}  σ={r['std']:.3f}%  "
                  f"d≤-0.3={r['days_under_-0.3']}  ({time.time()-ts:.1f}s)")

    print(f"\nTotal {time.time()-t0:.1f}s\n")
    df = pd.DataFrame(rows)
    # Pivot for readability
    pivot_ret = df.pivot(index="label", columns="window", values="ret")
    pivot_worst = df.pivot(index="label", columns="window", values="worst")
    pivot_trips = df.pivot(index="label", columns="window", values="trips")
    print("=== Return ===")
    print(pivot_ret[["FULL YTD", "H1 Jan-Feb", "H2 Mar-Apr"]].to_string())
    print("\n=== Worst day ===")
    print(pivot_worst[["FULL YTD", "H1 Jan-Feb", "H2 Mar-Apr"]].to_string())
    print("\n=== Trips ===")
    print(pivot_trips[["FULL YTD", "H1 Jan-Feb", "H2 Mar-Apr"]].to_string())

    out = "results_ytd_scanner_optimized/_persymbol_block_results.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()

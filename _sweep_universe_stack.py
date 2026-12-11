"""Stack-test the top universe additions on top of the 5-sym chop baseline.

Single-add sweep found +XLY as a massive winner (+3.05% YTD, tail shrunk
from -0.83 to -0.46).  +XLI and +XLU were near-neutral individually but
each had one half where they helped.  This script tests whether stacking
more than one addition preserves the XLY lift or dilutes it.

Top-candidate universes:
  A. 5-sym baseline                    (control: +9.588%)
  B. 5-sym + XLY                       (single winner: +12.640%)
  C. 5-sym + XLY + XLI                 (XLY's partner for H2 boost)
  D. 5-sym + XLY + XLU                 (XLY's partner for H1 boost)
  E. 5-sym + XLY + XLI + XLU           (all non-loser additions)
  F. drop XLK (tier-1 said keep) add XLY  (stress test: does XLK help under chop?)
"""
from __future__ import annotations

import copy, sys, time
from pathlib import Path
import pandas as pd

sys.path.insert(0, "src")
from quantbot.config import load_config
from run_ytd_universe_scanner import (_find_csv, _load_symbol_data, _run_one_day, _compound)

DATA_DIR = Path("data/market_data_2026_ytd")


def _load(syms):
    return {s: _load_symbol_data(_find_csv(DATA_DIR, s)) for s in syms}


def _run_window(sd, base_cfg, start, end):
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
                score_column=None,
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

    windows = [
        ("FULL", pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-31")),
        ("H1",   pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-28")),
        ("H2",   pd.Timestamp("2026-03-01"), pd.Timestamp("2026-04-30")),
    ]

    five = ["XLK", "XLE", "XLV", "GLD", "TLT"]
    runs = [
        ("A. 5-sym  (ctrl)",   five),
        ("B. +XLY",            five + ["XLY"]),
        ("C. +XLY +XLI",       five + ["XLY", "XLI"]),
        ("D. +XLY +XLU",       five + ["XLY", "XLU"]),
        ("E. +XLY +XLI +XLU",  five + ["XLY", "XLI", "XLU"]),
        ("F. -XLK +XLY",       ["XLE", "XLV", "GLD", "TLT", "XLY"]),
    ]

    print("Universe stacking sweep (chop detector W=30 a=0.5 active)\n")
    rows = []
    t0 = time.time()
    for label, syms in runs:
        sd = _load(syms)
        line = f"{label:<22s} {len(syms):>2d}-sym [{','.join(syms)}]"
        for win_label, start, end in windows:
            ts = time.time()
            r = _run_window(sd, base_cfg, start, end)
            r.update({"label": label.strip(), "n_sym": len(syms),
                      "window": win_label, "syms": ",".join(syms)})
            rows.append(r)
        # Printing per universe, summarized across windows
        full = [r for r in rows if r["label"] == label.strip() and r["window"] == "FULL"][0]
        h1   = [r for r in rows if r["label"] == label.strip() and r["window"] == "H1"][0]
        h2   = [r for r in rows if r["label"] == label.strip() and r["window"] == "H2"][0]
        print(f"{line}")
        print(f"    FULL  ret={full['ret']:+6.3f}%  trips={full['trips']:>3d}  W/L={full['w']}/{full['l']}  "
              f"worst={full['worst']:+.2f}  best={full['best']:+.2f}  "
              f"σ={full['std']:.3f}%  d≤-0.3={full['days_under_-0.3']}")
        print(f"    H1    ret={h1['ret']:+6.3f}%  worst={h1['worst']:+.2f}  d≤-0.3={h1['days_under_-0.3']}")
        print(f"    H2    ret={h2['ret']:+6.3f}%  worst={h2['worst']:+.2f}  d≤-0.3={h2['days_under_-0.3']}  "
              f"({time.time()-ts:.1f}s)")
        print()

    print(f"Total {time.time()-t0:.1f}s\n")
    df = pd.DataFrame(rows)
    pivot = df.pivot(index="label", columns="window", values="ret")
    worst = df.pivot(index="label", columns="window", values="worst")
    print("=== Returns ===")
    print(pivot[["FULL", "H1", "H2"]].to_string())
    print("\n=== Worst days ===")
    print(worst[["FULL", "H1", "H2"]].to_string())

    out = "results_ytd_scanner_optimized/_universe_stack_results.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()

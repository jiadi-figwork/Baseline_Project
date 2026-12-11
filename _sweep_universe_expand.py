"""Universe-expansion sweep on the chop-detector baseline.

The tier-1 sweep DROPPED XLF because it was a structural loser
(net -$174 across 44 trades) under the raw-cumsum ranker.  The chop
detector filters symbols by trend quality, so the same logic may not
apply — a symbol that was "structurally bad" on average could still be
a net positive if the chop filter only picks it up when it's actually
trending cleanly.

Test cases:
  1. 5-sym baseline (current winner): XLK XLE XLV GLD TLT
  2-6. Add one extra symbol at a time (6-sym universes)
  7. All 10 sector ETFs

Chop detector (W=30, alpha=0.5) is read from config.yaml — active for
every run in this sweep.  Reports FULL / H1 / H2 to flag overfitting.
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
EXTRAS = ["XLF", "XLI", "XLP", "XLU", "XLY"]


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

    windows = [
        ("FULL",   pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-31")),
        ("H1",     pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-28")),
        ("H2",     pd.Timestamp("2026-03-01"), pd.Timestamp("2026-04-30")),
    ]
    runs = [("5-sym  (baseline)", FIVE)]
    for extra in EXTRAS:
        runs.append((f"+{extra}           ", FIVE + [extra]))
    runs.append(("10-sym (all)    ", FIVE + EXTRAS))

    print(f"Universe-expansion sweep (chop detector W=30 a=0.5 active)\n")
    # Preload each universe once (data loading is the slow part)
    rows = []
    t0 = time.time()
    for label, syms in runs:
        sd = _load(syms)
        for win_label, start, end in windows:
            ts = time.time()
            r = _run_window(sd, base_cfg, start, end)
            r["label"] = label.strip()
            r["n_sym"] = len(syms)
            r["window"] = win_label
            r["syms"] = ",".join(syms)
            rows.append(r)
            print(f"  {label} {win_label:<5s} n={len(syms):>2d}  ret={r['ret']:+6.3f}%  "
                  f"trips={r['trips']:>3d}  W/L={r['w']}/{r['l']}  "
                  f"worst={r['worst']:+.2f}  σ={r['std']:.3f}%  "
                  f"d≤-0.3={r['days_under_-0.3']}  ({time.time()-ts:.1f}s)")
        print()

    print(f"Total {time.time()-t0:.1f}s\n")
    df = pd.DataFrame(rows)
    print("=== FULL YTD return ===")
    print(df[df.window == "FULL"][["label", "n_sym", "ret", "trips", "w", "l",
                                    "worst", "best", "std", "days_under_-0.3"]].to_string(index=False))
    pivot = df.pivot(index="label", columns="window", values="ret")
    print("\n=== H1 / H2 split (chop detector generalizes if both positive and close to FULL) ===")
    print(pivot[["FULL", "H1", "H2"]].to_string())

    out = "results_ytd_scanner_optimized/_universe_expand_results.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()

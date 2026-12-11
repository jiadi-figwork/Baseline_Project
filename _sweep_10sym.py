"""Re-tune min_score, giveback, and stop on the 10-symbol universe.
With more candidates in the ranking, selectivity probably needs to rise."""
from __future__ import annotations

import copy, sys, time
from pathlib import Path
import pandas as pd

sys.path.insert(0, "src")
from quantbot.config import load_config
from run_ytd_universe_scanner import (
    DEFAULT_SYMBOLS, _find_csv, _load_symbol_data, _run_one_day, _compound,
)

DATA_DIR = Path("data/market_data_2026_ytd")


def _load_all():
    return {s: _load_symbol_data(_find_csv(DATA_DIR, s)) for s in DEFAULT_SYMBOLS}


def _run(sd, base_cfg, strat_over, scan_over):
    cfg = copy.deepcopy(base_cfg)
    for k, v in strat_over.items():
        cfg["strategy"][k] = v
    strat = cfg["strategy"]
    all_dates = sorted({d for df in sd.values() for d in df.index.normalize().unique()})
    returns, trips_total = [], 0
    for trade_date in all_dates:
        try:
            res = _run_one_day(
                trade_date=trade_date, symbol_data=sd, cfg=cfg,
                scan_interval=int(scan_over.get("scan_interval", strat.get("scan_interval_bars", 10))),
                min_score=float(scan_over.get("min_score", strat.get("min_score_threshold", 0.0))),
                open_buffer_bars=int(strat.get("open_buffer_bars", 15)),
                min_hold_bars=int(scan_over.get("min_hold_bars", strat.get("min_hold_bars", 10))),
                allow_mid_position_switch=bool(strat.get("allow_mid_position_switch", False)),
                entry_cutoff_bars=int(scan_over.get("entry_cutoff_bars", strat.get("entry_cutoff_bars", 0))),
                profit_giveback_pct=float(scan_over.get("profit_giveback", strat.get("profit_giveback_pct", 0.0))),
                out_dir=None,
            )
        except Exception:
            continue
        if res is None:
            continue
        returns.append(float(res.summary.get("total_return_pct", 0)))
        trips_total += int(res.summary.get("round_trips", 0))
    return {
        "compound_pct": round(_compound(returns) if returns else 0, 3),
        "trips": trips_total,
        "w": sum(1 for r in returns if r > 0),
        "l": sum(1 for r in returns if r < 0),
        "worst": round(min(returns), 3) if returns else 0,
        "best": round(max(returns), 3) if returns else 0,
        "std": round(pd.Series(returns).std(), 3) if returns else 0,
    }


def main():
    base_cfg = load_config("config.yaml")
    sd = _load_all()

    sweeps = [("BASELINE (optimized 6-sym config)", {}, {})]

    # 1. min_score at current gb=0.5, stop=0.008
    for ms in [0.0008, 0.0010, 0.0012, 0.0015, 0.0020, 0.0025, 0.0030, 0.0040, 0.0050, 0.0075, 0.0100]:
        sweeps.append((f"min_score={ms}", {}, {"min_score": ms}))

    # 2. giveback
    for gb in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        sweeps.append((f"giveback={gb}", {}, {"profit_giveback": gb}))

    # 3. stop_loss
    for sl in [0.005, 0.008, 0.010, 0.012, 0.015]:
        sweeps.append((f"stop={sl}", {"stop_loss_pct": sl}, {}))

    # 4. Combos of higher selectivity + winning config
    for ms in [0.0015, 0.0020, 0.0030]:
        for gb in [0.3, 0.5]:
            sweeps.append((f"min_score={ms} gb={gb}", {}, {"min_score": ms, "profit_giveback": gb}))

    # 5. Higher min_score + tighter stop (defensive)
    for ms in [0.0020, 0.0030]:
        for sl in [0.005, 0.008]:
            sweeps.append((f"min_score={ms} stop={sl}", {"stop_loss_pct": sl}, {"min_score": ms}))

    print(f"Running {len(sweeps)} sweeps on 10-symbol universe…\n")
    results = []
    t0 = time.time()
    for i, (label, strat, scan) in enumerate(sweeps, 1):
        ts = time.time()
        r = _run(sd, base_cfg, strat, scan)
        r["label"] = label
        results.append(r)
        print(f"[{i:>2d}/{len(sweeps)}] {label:<32s} ret={r['compound_pct']:+6.3f}% "
              f"trips={r['trips']:>4d} W/L={r['w']}/{r['l']} "
              f"best={r['best']:+.2f} worst={r['worst']:+.2f} σ={r['std']:.3f}% "
              f"({time.time()-ts:.1f}s)")

    print(f"\nTotal {time.time()-t0:.1f}s\n")
    df = pd.DataFrame(results).sort_values("compound_pct", ascending=False)
    print("══════════════ TOP 15 ══════════════")
    print(df.head(15).to_string(index=False))
    df.to_csv("results_ytd_scanner_10sym/_sweep10_results.csv", index=False)


if __name__ == "__main__":
    main()

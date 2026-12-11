"""Internal sweep harness — loads YTD CSVs once, runs the scanner across
parameter grids, prints a ranked table.  Not a deliverable, throwaway."""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, "src")
from quantbot.config import load_config

from run_ytd_universe_scanner import (
    DEFAULT_SYMBOLS,
    _find_csv,
    _load_symbol_data,
    _run_one_day,
    _compound,
)

DATA_DIR = Path("data/market_data_2026_ytd")
CFG_PATH = "config.yaml"


def load_universe():
    print("Loading CSVs once …")
    out = {}
    for s in DEFAULT_SYMBOLS:
        df = _load_symbol_data(_find_csv(DATA_DIR, s))
        out[s] = df
    return out


def run_sweep(symbol_data, base_cfg, overrides_strat, overrides_scanner):
    """Apply strategy and scanner overrides, return YTD aggregate."""
    cfg = copy.deepcopy(base_cfg)
    for k, v in overrides_strat.items():
        cfg["strategy"][k] = v
    strat = cfg["strategy"]

    scan_interval = overrides_scanner.get("scan_interval", strat.get("scan_interval_bars", 10))
    min_score = overrides_scanner.get("min_score", strat.get("min_score_threshold", 0.0))
    profit_giveback = overrides_scanner.get("profit_giveback", strat.get("profit_giveback_pct", 0.0))

    open_buffer_bars = int(strat.get("open_buffer_bars", 15))
    min_hold_bars = int(overrides_scanner.get("min_hold_bars", strat.get("min_hold_bars", 10)))
    allow_switch = bool(strat.get("allow_mid_position_switch", False))
    entry_cutoff_bars = int(overrides_scanner.get("entry_cutoff_bars", strat.get("entry_cutoff_bars", 0)))

    all_dates = sorted({d for df in symbol_data.values() for d in df.index.normalize().unique()})

    returns = []
    trips_total = 0
    pnl_by_reason = {}
    for trade_date in all_dates:
        try:
            res = _run_one_day(
                trade_date=trade_date,
                symbol_data=symbol_data,
                cfg=cfg,
                scan_interval=scan_interval,
                min_score=min_score,
                open_buffer_bars=open_buffer_bars,
                min_hold_bars=min_hold_bars,
                allow_mid_position_switch=allow_switch,
                entry_cutoff_bars=entry_cutoff_bars,
                profit_giveback_pct=profit_giveback,
                out_dir=None,
            )
        except Exception as exc:
            continue
        if res is None:
            continue
        returns.append(float(res.summary.get("total_return_pct", 0)))
        trips_total += int(res.summary.get("round_trips", 0))

    compound = _compound(returns) if returns else 0.0
    win_days = sum(1 for r in returns if r > 0)
    loss_days = sum(1 for r in returns if r < 0)
    return {
        "compound_pct": round(compound, 3),
        "trips": trips_total,
        "win_days": win_days,
        "loss_days": loss_days,
        "best_day": round(max(returns), 3) if returns else 0,
        "worst_day": round(min(returns), 3) if returns else 0,
        "std_day": round(pd.Series(returns).std(), 3) if returns else 0,
    }


def main():
    base_cfg = load_config(CFG_PATH)
    sd = load_universe()

    sweeps: list[dict[str, Any]] = []

    # Baseline
    sweeps.append({"label": "BASELINE (current config)", "strat": {}, "scan": {}})

    # 1. Profit giveback sweep
    for g in [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        sweeps.append({"label": f"giveback={g}", "strat": {}, "scan": {"profit_giveback": g}})

    # 2. min_score (selectivity)
    for ms in [0.0, 0.0003, 0.0005, 0.0008, 0.0012, 0.0020, 0.0030, 0.0050]:
        sweeps.append({"label": f"min_score={ms}", "strat": {}, "scan": {"min_score": ms}})

    # 3. buy_cumsum_threshold (entry conviction)
    for bc in [0.0, 0.0001, 0.0002, 0.0005, 0.0010, 0.0020]:
        sweeps.append({"label": f"buy_cumsum={bc}", "strat": {"buy_cumsum_threshold": bc}, "scan": {}})

    # 4. stop_loss_pct
    for sl in [0.0, 0.005, 0.010, 0.015, 0.020, 0.030]:
        sweeps.append({"label": f"stop_loss={sl}", "strat": {"stop_loss_pct": sl}, "scan": {}})

    # 5. min_hold_bars
    for mh in [1, 5, 10, 15, 25, 40]:
        sweeps.append({"label": f"min_hold={mh}", "strat": {}, "scan": {"min_hold_bars": mh}})

    # 6. entry_cutoff_bars (0=all day, 90=11:00, 150=12:00, 210=13:00, 270=14:00, 360=full RTH)
    for ec in [0, 60, 120, 150, 210, 300, 390]:
        sweeps.append({"label": f"entry_cutoff={ec}", "strat": {}, "scan": {"entry_cutoff_bars": ec}})

    # 7. MA windows
    ma_pairs = [(3, 10), (3, 15), (5, 15), (5, 20), (5, 30), (8, 20), (8, 30), (10, 40)]
    for s, l in ma_pairs:
        sweeps.append({"label": f"MA={s}/{l}", "strat": {"short_window": s, "long_window": l}, "scan": {}})

    # 8. scan_interval (less effect when switching disabled, but still affects when next entry fires)
    for si in [3, 5, 10, 20, 30]:
        sweeps.append({"label": f"scan_int={si}", "strat": {}, "scan": {"scan_interval": si}})

    print(f"\nRunning {len(sweeps)} sweeps …\n")
    results = []
    t0 = time.time()
    for i, sw in enumerate(sweeps, 1):
        ts = time.time()
        r = run_sweep(sd, base_cfg, sw["strat"], sw["scan"])
        dur = time.time() - ts
        r["label"] = sw["label"]
        results.append(r)
        print(f"[{i:>2d}/{len(sweeps)}] {sw['label']:<28s}  "
              f"ret={r['compound_pct']:+6.3f}%  trips={r['trips']:>4d}  "
              f"W/L={r['win_days']}/{r['loss_days']}  "
              f"σ={r['std_day']:.3f}%  ({dur:.1f}s)")

    print(f"\nTotal sweep time: {time.time() - t0:.1f}s\n")

    # Ranked tables
    df = pd.DataFrame(results).sort_values("compound_pct", ascending=False)
    print("══════════════ TOP 15 by compound return ══════════════")
    print(df.head(15).to_string(index=False))
    print()
    print("══════════════ BOTTOM 5 ══════════════")
    print(df.tail(5).to_string(index=False))
    df.to_csv("results_ytd_scanner/_sweep_results.csv", index=False)
    print("\nWrote results_ytd_scanner/_sweep_results.csv")


if __name__ == "__main__":
    main()

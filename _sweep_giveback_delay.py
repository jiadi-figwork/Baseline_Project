"""Sweep giveback_min_hold_bars on the optimized 5-sym + buffer=30 setup.

Trade analysis showed the 0-15 min hold bucket loses -$213. Many of those are
giveback exits firing on the first 3-5% wiggle before a trend develops. This
sweep tests delays from 5 to 60 bars to find where the giveback stops cutting
young winners but still protects aging peaks.
"""
from __future__ import annotations

import copy, sys, time
from pathlib import Path
import pandas as pd

sys.path.insert(0, "src")
from quantbot.config import load_config
from run_ytd_universe_scanner import (_find_csv, _load_symbol_data, _run_one_day, _compound)

DATA_DIR = Path("data/market_data_2026_ytd")
FIVE = ["XLK", "XLE", "XLV", "GLD", "TLT"]  # 5-sym, no XLF — the tier-1 winner


def _load(syms):
    return {s: _load_symbol_data(_find_csv(DATA_DIR, s)) for s in syms}


def _run(sd, base_cfg, strat_over, scan_over):
    cfg = copy.deepcopy(base_cfg)
    for k, v in strat_over.items():
        cfg["strategy"][k] = v
    strat = cfg["strategy"]
    all_dates = sorted({d for df in sd.values() for d in df.index.normalize().unique()})
    returns, trips = [], 0
    giveback_exits, signal_exits, stop_exits = 0, 0, 0
    for dt in all_dates:
        try:
            r = _run_one_day(
                trade_date=dt, symbol_data=sd, cfg=cfg,
                scan_interval=int(strat.get("scan_interval_bars", 10)),
                min_score=float(strat.get("min_score_threshold", 0.0)),
                open_buffer_bars=int(scan_over.get("open_buffer_bars", strat.get("open_buffer_bars", 30))),
                min_hold_bars=int(strat.get("min_hold_bars", 10)),
                allow_mid_position_switch=bool(strat.get("allow_mid_position_switch", False)),
                entry_cutoff_bars=int(strat.get("entry_cutoff_bars", 0)),
                profit_giveback_pct=float(strat.get("profit_giveback_pct", 0.0)),
                giveback_min_hold_bars=int(scan_over.get("giveback_min_hold_bars", 0)),
                out_dir=None,
            )
        except Exception as e:
            continue
        if r is None:
            continue
        returns.append(float(r.summary.get("total_return_pct", 0)))
        trips += int(r.summary.get("round_trips", 0))
        giveback_exits += int(r.summary.get("exits_profit_giveback", 0))
        signal_exits += int(r.summary.get("exits_signal_exit", 0))
        stop_exits += int(r.summary.get("exits_stop_loss", 0))
    return {
        "ret": round(_compound(returns) if returns else 0, 3),
        "trips": trips,
        "w": sum(1 for r in returns if r > 0),
        "l": sum(1 for r in returns if r < 0),
        "worst": round(min(returns), 3) if returns else 0,
        "best": round(max(returns), 3) if returns else 0,
        "std": round(pd.Series(returns).std(), 3) if returns else 0,
        "gb_exits": giveback_exits,
        "sig_exits": signal_exits,
        "stop_exits": stop_exits,
    }


def main():
    base_cfg = load_config("config.yaml")
    sd = _load(FIVE)

    # All runs use the winning tier-1 config: 5-sym + buffer=30.
    # Only giveback_min_hold_bars varies.
    configs = [
        ("gb_delay=0 (baseline)", {"open_buffer_bars": 30, "giveback_min_hold_bars": 0}),
        ("gb_delay=5",            {"open_buffer_bars": 30, "giveback_min_hold_bars": 5}),
        ("gb_delay=10",           {"open_buffer_bars": 30, "giveback_min_hold_bars": 10}),
        ("gb_delay=15",           {"open_buffer_bars": 30, "giveback_min_hold_bars": 15}),
        ("gb_delay=20",           {"open_buffer_bars": 30, "giveback_min_hold_bars": 20}),
        ("gb_delay=30",           {"open_buffer_bars": 30, "giveback_min_hold_bars": 30}),
        ("gb_delay=45",           {"open_buffer_bars": 30, "giveback_min_hold_bars": 45}),
        ("gb_delay=60",           {"open_buffer_bars": 30, "giveback_min_hold_bars": 60}),
        ("gb_delay=90",           {"open_buffer_bars": 30, "giveback_min_hold_bars": 90}),
    ]

    print(f"Running {len(configs)} giveback-delay configs on 5-sym + buffer=30 …\n")
    results = []
    t0 = time.time()
    for i, (label, scan) in enumerate(configs, 1):
        ts = time.time()
        r = _run(sd, base_cfg, {}, scan)
        r["label"] = label
        results.append(r)
        print(f"[{i:>2d}/{len(configs)}] {label:<24s} ret={r['ret']:+6.3f}%  "
              f"trips={r['trips']:>3d}  W/L={r['w']}/{r['l']}  "
              f"best={r['best']:+.2f}  worst={r['worst']:+.2f}  σ={r['std']:.3f}%  "
              f"[gb={r['gb_exits']} sig={r['sig_exits']} stop={r['stop_exits']}]  "
              f"({time.time()-ts:.1f}s)")
    print(f"\nTotal {time.time()-t0:.1f}s\n")

    df = pd.DataFrame(results).sort_values("ret", ascending=False)
    print(df[["label", "ret", "trips", "w", "l", "worst", "best", "std",
              "gb_exits", "sig_exits", "stop_exits"]].to_string(index=False))
    out_path = "results_ytd_scanner_optimized/_giveback_delay_results.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()

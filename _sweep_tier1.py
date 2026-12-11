"""Test the top-tier findings from _analyze_trades.py on the 6-symbol universe:

1. 9am hour loses -$184 -> push open_buffer_bars from 15 to 30
2. XLF contributes -$174 (only negative symbol) -> drop it
3. Stop-loss burns -$320 on 4 trades -> test with stop disabled
4. 0-15 min holds net -$213 -> delay profit_giveback by N minutes
5. Combinations
"""
from __future__ import annotations
import copy, sys, time
from pathlib import Path
import pandas as pd

sys.path.insert(0, "src")
from quantbot.config import load_config
from run_ytd_universe_scanner import (_find_csv, _load_symbol_data, _run_one_day, _compound)

DATA_DIR = Path("data/market_data_2026_ytd")
SIX = ["XLK", "XLF", "XLE", "XLV", "GLD", "TLT"]


def _load(syms):
    return {s: _load_symbol_data(_find_csv(DATA_DIR, s)) for s in syms}


def _run(sd, base_cfg, strat_over, scan_over):
    cfg = copy.deepcopy(base_cfg)
    for k, v in strat_over.items():
        cfg["strategy"][k] = v
    strat = cfg["strategy"]
    all_dates = sorted({d for df in sd.values() for d in df.index.normalize().unique()})
    returns, trips = [], 0
    for dt in all_dates:
        try:
            r = _run_one_day(
                trade_date=dt, symbol_data=sd, cfg=cfg,
                scan_interval=int(scan_over.get("scan_interval", strat.get("scan_interval_bars", 10))),
                min_score=float(scan_over.get("min_score", strat.get("min_score_threshold", 0.0))),
                open_buffer_bars=int(scan_over.get("open_buffer_bars", strat.get("open_buffer_bars", 15))),
                min_hold_bars=int(scan_over.get("min_hold_bars", strat.get("min_hold_bars", 10))),
                allow_mid_position_switch=bool(strat.get("allow_mid_position_switch", False)),
                entry_cutoff_bars=int(scan_over.get("entry_cutoff_bars", strat.get("entry_cutoff_bars", 0))),
                profit_giveback_pct=float(scan_over.get("profit_giveback", strat.get("profit_giveback_pct", 0.0))),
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
    }


def main():
    base_cfg = load_config("config.yaml")
    sd_six = _load(SIX)
    sd_five = _load([s for s in SIX if s != "XLF"])  # drop XLF

    configs = [
        # label, universe, strat, scan
        ("BASELINE 6-sym (current)",       "six",  {},                     {}),
        # Individual ideas
        ("DROP XLF (5-sym)",               "five", {},                     {}),
        ("open_buffer=30 (skip 9:30-10)",  "six",  {},                     {"open_buffer_bars": 30}),
        ("open_buffer=45",                 "six",  {},                     {"open_buffer_bars": 45}),
        ("no stop_loss",                   "six",  {"stop_loss_pct": 0.0}, {}),
        ("stop=0.012",                     "six",  {"stop_loss_pct": 0.012},{}),
        # Combos
        ("DROP XLF + buffer=30",           "five", {},                     {"open_buffer_bars": 30}),
        ("DROP XLF + no stop",             "five", {"stop_loss_pct": 0.0}, {}),
        ("DROP XLF + buffer=30 + no stop", "five", {"stop_loss_pct": 0.0}, {"open_buffer_bars": 30}),
        ("buffer=30 + no stop",            "six",  {"stop_loss_pct": 0.0}, {"open_buffer_bars": 30}),
        # Larger entry cutoff adjustment (afternoon trade still permitted)
        ("entry_cutoff=210 (13:00 cutoff)","six",  {},                     {"entry_cutoff_bars": 210}),
        ("entry_cutoff=120 (12:30 cutoff)","six",  {},                     {"entry_cutoff_bars": 120}),
        ("DROP XLF + buffer=30 + cutoff=120","five",{},                    {"open_buffer_bars": 30, "entry_cutoff_bars": 120}),
    ]

    print(f"Running {len(configs)} configurations …\n")
    results = []
    t0 = time.time()
    for i, (label, uni, strat, scan) in enumerate(configs, 1):
        sd = sd_six if uni == "six" else sd_five
        ts = time.time()
        r = _run(sd, base_cfg, strat, scan)
        r["label"] = label
        r["univ"] = uni
        results.append(r)
        print(f"[{i:>2d}/{len(configs)}] {label:<36s} ret={r['ret']:+6.3f}%  "
              f"trips={r['trips']:>3d}  W/L={r['w']}/{r['l']}  "
              f"best={r['best']:+.2f}  worst={r['worst']:+.2f}  σ={r['std']:.3f}%  "
              f"({time.time()-ts:.1f}s)")
    print(f"\nTotal {time.time()-t0:.1f}s\n")

    df = pd.DataFrame(results).sort_values("ret", ascending=False)
    print(df[["label", "univ", "ret", "trips", "w", "l", "worst", "best", "std"]].to_string(index=False))
    df.to_csv("results_ytd_scanner_optimized/_tier1_results.csv", index=False)


if __name__ == "__main__":
    main()

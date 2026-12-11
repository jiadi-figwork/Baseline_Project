"""Stage 2: combo sweep of most promising knobs from _sweep_scanner.py.

Single-knob winners:
  giveback     0.5 (best +2.36%) or 0.1 (+1.82%)
  buy_cumsum   0.0001 (+1.00%) — looser than current 0.0002
  min_score    0.0003 (+0.51%) — looser than current 0.0008
  MA           5/30 (+0.44%) — vs 5/20 baseline
  stop_loss    0.01  (+0.34%) — vs 0.015 baseline
"""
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


def _load_all():
    return {s: _load_symbol_data(_find_csv(DATA_DIR, s)) for s in DEFAULT_SYMBOLS}


def _run(symbol_data, base_cfg, strat_over, scan_over):
    cfg = copy.deepcopy(base_cfg)
    for k, v in strat_over.items():
        cfg["strategy"][k] = v
    strat = cfg["strategy"]
    all_dates = sorted({d for df in symbol_data.values() for d in df.index.normalize().unique()})

    returns, trips_total = [], 0
    exit_pnl = {"profit_giveback": 0.0, "signal_exit": 0.0, "stop_loss": 0.0, "forced_end": 0.0}
    exit_ct = {"profit_giveback": 0, "signal_exit": 0, "stop_loss": 0, "forced_end": 0}

    for trade_date in all_dates:
        try:
            res = _run_one_day(
                trade_date=trade_date,
                symbol_data=symbol_data,
                cfg=cfg,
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

        # Exit reason attribution from trades df
        t = res.trades
        if not t.empty and "side" in t.columns:
            for sym, sgrp in t.groupby("symbol"):
                buys = sgrp[sgrp["side"] == "BUY"].reset_index(drop=True)
                sells = sgrp[sgrp["side"] == "SELL"].reset_index(drop=True)
                for i in range(min(len(buys), len(sells))):
                    br, sr = buys.iloc[i], sells.iloc[i]
                    pnl = (float(sr["price"]) - float(br["price"])) * float(br["shares"]) \
                          - float(br.get("fee", 0)) - float(sr.get("fee", 0))
                    reason = str(sr["reason"])
                    exit_pnl.setdefault(reason, 0.0); exit_pnl[reason] += pnl
                    exit_ct.setdefault(reason, 0);   exit_ct[reason] += 1

    compound = _compound(returns) if returns else 0.0
    return {
        "compound_pct": round(compound, 3),
        "trips": trips_total,
        "win_days": sum(1 for r in returns if r > 0),
        "loss_days": sum(1 for r in returns if r < 0),
        "std": round(pd.Series(returns).std(), 3) if returns else 0,
        "worst": round(min(returns), 3) if returns else 0,
        "pnl_giveback": round(exit_pnl.get("profit_giveback", 0), 0),
        "n_giveback": exit_ct.get("profit_giveback", 0),
        "pnl_signal": round(exit_pnl.get("signal_exit", 0), 0),
        "n_signal": exit_ct.get("signal_exit", 0),
        "pnl_stop": round(exit_pnl.get("stop_loss", 0), 0),
        "n_stop": exit_ct.get("stop_loss", 0),
    }


def main():
    base_cfg = load_config("config.yaml")
    sd = _load_all()

    combos = [
        # label, strat_over, scan_over
        ("BASELINE",                       {},                                              {}),
        ("gb=0.5",                         {},                                              {"profit_giveback": 0.5}),
        ("gb=0.1",                         {},                                              {"profit_giveback": 0.1}),
        ("gb=0.5 + buy=0.0001",            {"buy_cumsum_threshold": 0.0001},                {"profit_giveback": 0.5}),
        ("gb=0.5 + min_score=0.0003",      {},                                              {"profit_giveback": 0.5, "min_score": 0.0003}),
        ("gb=0.5 + MA=5/30",               {"short_window": 5, "long_window": 30},          {"profit_giveback": 0.5}),
        ("gb=0.5 + stop=0.01",             {"stop_loss_pct": 0.01},                         {"profit_giveback": 0.5}),
        ("gb=0.5 + buy=0.0001 + MA=5/30",  {"buy_cumsum_threshold": 0.0001, "short_window": 5, "long_window": 30}, {"profit_giveback": 0.5}),
        ("gb=0.5 + stop=0.01 + MA=5/30",   {"stop_loss_pct": 0.01, "short_window": 5, "long_window": 30},          {"profit_giveback": 0.5}),
        ("gb=0.5 + stop=0.01 + buy=0.0001", {"stop_loss_pct": 0.01, "buy_cumsum_threshold": 0.0001},               {"profit_giveback": 0.5}),
        ("gb=0.5 + ALL",                   {"stop_loss_pct": 0.01, "buy_cumsum_threshold": 0.0001, "short_window": 5, "long_window": 30},
                                           {"profit_giveback": 0.5, "min_score": 0.0003}),
        ("gb=0.1 + buy=0.0001 + MA=5/30",  {"buy_cumsum_threshold": 0.0001, "short_window": 5, "long_window": 30}, {"profit_giveback": 0.1}),
        ("gb=0.1 + ALL",                   {"stop_loss_pct": 0.01, "buy_cumsum_threshold": 0.0001, "short_window": 5, "long_window": 30},
                                           {"profit_giveback": 0.1, "min_score": 0.0003}),
        # Wide giveback variants
        ("gb=0.6",                         {},                                              {"profit_giveback": 0.6}),
        ("gb=0.7",                         {},                                              {"profit_giveback": 0.7}),
        ("gb=0.8",                         {},                                              {"profit_giveback": 0.8}),
        ("gb=0.9",                         {},                                              {"profit_giveback": 0.9}),
        # Tight stop as alternative safety net to giveback
        ("gb=0.5 + stop=0.005",            {"stop_loss_pct": 0.005},                        {"profit_giveback": 0.5}),
        ("gb=0.5 + stop=0.008",            {"stop_loss_pct": 0.008},                        {"profit_giveback": 0.5}),
    ]

    print(f"Running {len(combos)} combos …")
    results = []
    t0 = time.time()
    for i, (label, strat, scan) in enumerate(combos, 1):
        ts = time.time()
        r = _run(sd, base_cfg, strat, scan)
        r["label"] = label
        results.append(r)
        print(f"[{i:>2d}/{len(combos)}] {label:<36s} "
              f"ret={r['compound_pct']:+6.3f}%  trips={r['trips']:>4d}  "
              f"W/L={r['win_days']}/{r['loss_days']}  "
              f"GB={r['pnl_giveback']:+5.0f}/{r['n_giveback']:<3d}  "
              f"SIG={r['pnl_signal']:+5.0f}/{r['n_signal']:<3d}  "
              f"({time.time()-ts:.1f}s)")
    print(f"\nTotal {time.time()-t0:.1f}s\n")

    df = pd.DataFrame(results).sort_values("compound_pct", ascending=False)
    cols = ["label","compound_pct","trips","win_days","loss_days","std","worst",
            "pnl_giveback","n_giveback","pnl_signal","n_signal","pnl_stop","n_stop"]
    df = df[cols]
    print(df.to_string(index=False))
    df.to_csv("results_ytd_scanner/_combo_results.csv", index=False)


if __name__ == "__main__":
    main()

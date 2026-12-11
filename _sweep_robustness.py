"""Robustness check: run winning config and baseline on the two halves
of the YTD window separately, verify the winner outperforms in both."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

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


def _run_window(symbol_data, base_cfg, strat_over, scan_over, start, end):
    cfg = copy.deepcopy(base_cfg)
    for k, v in strat_over.items():
        cfg["strategy"][k] = v
    strat = cfg["strategy"]
    all_dates = sorted({d for df in symbol_data.values() for d in df.index.normalize().unique()})
    dates = [d for d in all_dates if start <= d <= end]

    returns, trips_total = [], 0
    for trade_date in dates:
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

    compound = _compound(returns) if returns else 0.0
    return {
        "n_days": len(dates),
        "compound_pct": round(compound, 3),
        "mean_daily": round(sum(returns)/len(returns) if returns else 0, 4),
        "trips": trips_total,
        "win_days": sum(1 for r in returns if r > 0),
        "loss_days": sum(1 for r in returns if r < 0),
        "worst": round(min(returns), 3) if returns else 0,
        "best": round(max(returns), 3) if returns else 0,
        "std": round(pd.Series(returns).std(), 3) if returns else 0,
    }


def main():
    base_cfg = load_config("config.yaml")
    sd = _load_all()

    windows = [
        ("FULL YTD",       pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-31")),
        ("H1 Jan-Feb",     pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-28")),
        ("H2 Mar-Apr",     pd.Timestamp("2026-03-01"), pd.Timestamp("2026-04-30")),
        ("Q1 only",        pd.Timestamp("2026-01-01"), pd.Timestamp("2026-03-31")),
        ("April only",     pd.Timestamp("2026-04-01"), pd.Timestamp("2026-04-30")),
    ]

    configs = [
        ("BASELINE (current)",       {},                        {}),
        ("WINNER gb=0.5 stop=0.008", {"stop_loss_pct": 0.008},  {"profit_giveback": 0.5}),
        ("Alt   gb=0.5 stop=0.01",   {"stop_loss_pct": 0.01},   {"profit_giveback": 0.5}),
        ("Alt   gb=0.1 conservative",{},                        {"profit_giveback": 0.1}),
    ]

    rows = []
    for win_label, ws, we in windows:
        for cfg_label, strat, scan in configs:
            r = _run_window(sd, base_cfg, strat, scan, ws, we)
            r["window"] = win_label
            r["config"] = cfg_label
            rows.append(r)

    df = pd.DataFrame(rows)
    print()
    for win in df["window"].unique():
        sub = df[df["window"] == win]
        n_days = sub["n_days"].iloc[0]
        print(f"\n══════════════ {win:<15s} ({n_days} days) ══════════════")
        for _, r in sub.iterrows():
            print(f"  {r['config']:<28s} ret={r['compound_pct']:+6.3f}%  "
                  f"daily_avg={r['mean_daily']:+.4f}%  W/L={r['win_days']}/{r['loss_days']}  "
                  f"worst={r['worst']:+.2f}%  best={r['best']:+.2f}%  "
                  f"σ={r['std']:.3f}%  trips={r['trips']}")

    df.to_csv("results_ytd_scanner/_robustness_results.csv", index=False)


if __name__ == "__main__":
    main()

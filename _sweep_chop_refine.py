"""Refine around the W=30, a=0.5 winner.

Biggest regret day: 2026-03-31, where raw cumsum earned +1.59% and the
chop-weighted scanner earned -0.09% — the chop filter rejected the
trending symbol during its noisy startup.  Hypothesis: even softer alpha
(closer to raw cumsum) or a longer KER window smooths the startup noise.

Test grid:
  W ∈ {20, 30, 45, 60, 90}
  alpha ∈ {0.1, 0.25, 0.33, 0.5}

Baseline for reference: +7.774% YTD.  Previous winner W=30,a=0.5: +9.588%.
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


def _run_window(sd, base_cfg, W, alpha, col, start, end):
    cfg = copy.deepcopy(base_cfg)
    cfg["strategy"]["chop_window_bars"] = W
    cfg["strategy"]["chop_weight_alpha"] = alpha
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
                score_column=col,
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

    full = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-31"))
    h1   = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-28"))
    h2   = (pd.Timestamp("2026-03-01"), pd.Timestamp("2026-04-30"))

    configs = [("baseline", 0, 1.0, "ma_gap_cumsum")]
    for W in [20, 30, 45, 60, 90]:
        for alpha in [0.1, 0.25, 0.33, 0.5]:
            configs.append((f"W={W:>2d},a={alpha:.2f}", W, alpha, "ma_gap_cumsum_chop"))

    print(f"Refined chop sweep: W × alpha, evaluated on FULL / H1 / H2\n")
    rows = []
    t0 = time.time()
    for i, (label, W, alpha, col) in enumerate(configs, 1):
        ts = time.time()
        f = _run_window(sd, base_cfg, W, alpha, col, *full)
        a = _run_window(sd, base_cfg, W, alpha, col, *h1)
        b = _run_window(sd, base_cfg, W, alpha, col, *h2)
        row = {
            "label": label, "W": W, "alpha": alpha,
            "full_ret": f["ret"], "h1_ret": a["ret"], "h2_ret": b["ret"],
            "full_worst": f["worst"], "h1_worst": a["worst"], "h2_worst": b["worst"],
            "full_trips": f["trips"], "full_w": f["w"], "full_l": f["l"],
            "std": f["std"], "d_neg0.3": f["days_under_-0.3"],
        }
        rows.append(row)
        print(f"[{i:>2d}/{len(configs)}] {label:<14s}  FULL={f['ret']:+6.3f}%  "
              f"H1={a['ret']:+6.3f}%  H2={b['ret']:+6.3f}%  "
              f"worst={f['worst']:+.2f}  W/L={f['w']}/{f['l']}  σ={f['std']:.3f}  "
              f"({time.time()-ts:.1f}s)")

    print(f"\nTotal {time.time()-t0:.1f}s\n")
    df = pd.DataFrame(rows)
    # Rank by min(H1, H2) — we want configs that work in BOTH halves
    df["min_half"] = df[["h1_ret", "h2_ret"]].min(axis=1)
    df = df.sort_values(["min_half", "full_ret"], ascending=[False, False])
    cols = ["label", "W", "alpha", "full_ret", "h1_ret", "h2_ret", "min_half",
            "full_worst", "h1_worst", "h2_worst", "full_trips", "full_w", "full_l",
            "std", "d_neg0.3"]
    print("Ranked by min-half return (robustness-first):\n")
    print(df[cols].to_string(index=False))
    out = "results_ytd_scanner_optimized/_chop_refine_results.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()

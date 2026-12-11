"""Sweep the Kaufman-Efficiency-Ratio chop detector on the 5-sym baseline.

The scanner's current ranking score (ma_gap_cumsum) is blind to whether the
move that built the gap was a clean trend or a series of whipsaws that just
happened to leave the short MA above the long MA.  The Feb-10 failure is
the canonical example: XLK had a choppy 09:45-10:30 window with net +0.2%
but 4 sign changes — the scanner locked onto it because the cumulative gap
kept compounding while the actual trend quality was terrible.

Kaufman Efficiency Ratio (KER) = |close_t - close_{t-W}| / Σ|Δclose_i| over
the trailing W bars.  KER ∈ [0, 1]: 1 = linear trend, 0 = random chop.

Weighted score: ma_gap_cumsum_chop = ma_gap_cumsum × KER**alpha.  The
scanner ranks on this when score_column='ma_gap_cumsum_chop'.

Sweep axes:
  window W ∈ {5, 10, 15, 20, 30}
  alpha   ∈ {0.5, 1.0, 2.0}        (softer / linear / sharper penalty)

Baseline (disabled = raw cumsum): +7.774% YTD / 307 trips / worst=-0.654% (Feb 10).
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


def _run(sd, base_cfg, window, alpha, score_column):
    # Inject chop-detector params into a config copy so prepare_signals
    # builds the ma_gap_cumsum_chop column with the right W / alpha.
    cfg = copy.deepcopy(base_cfg)
    cfg["strategy"]["chop_window_bars"] = window
    cfg["strategy"]["chop_weight_alpha"] = alpha
    strat = cfg["strategy"]
    all_dates = sorted({d for df in sd.values() for d in df.index.normalize().unique()})
    returns, trips = [], 0
    feb10_ret = None
    for dt in all_dates:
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
                score_column=score_column,
                out_dir=None,
            )
        except Exception as e:
            continue
        if r is None:
            continue
        ret = float(r.summary.get("total_return_pct", 0))
        returns.append(ret)
        trips += int(r.summary.get("round_trips", 0))
        if dt.strftime("%Y-%m-%d") == "2026-02-10":
            feb10_ret = ret
    return {
        "ret": round(_compound(returns) if returns else 0, 3),
        "trips": trips,
        "w": sum(1 for r in returns if r > 0),
        "l": sum(1 for r in returns if r < 0),
        "worst": round(min(returns), 3) if returns else 0,
        "best": round(max(returns), 3) if returns else 0,
        "std": round(pd.Series(returns).std(), 3) if returns else 0,
        "days_under_-0.3": sum(1 for r in returns if r <= -0.3),
        "days_under_-0.5": sum(1 for r in returns if r <= -0.5),
        "feb10": round(feb10_ret, 3) if feb10_ret is not None else None,
    }


def main():
    base_cfg = load_config("config.yaml")
    sd = _load(FIVE)

    # 1) Baseline: raw cumsum (no chop detector at all)
    print("Chop-detector sweep on 5-sym + buffer=30 winner\n")
    print("Score col = ma_gap_cumsum_chop when chop_window_bars > 0\n")

    configs = [
        ("baseline",    0,  1.0, "ma_gap_cumsum"),      # disabled
    ]
    for W in [5, 10, 15, 20, 30]:
        for alpha in [0.5, 1.0, 2.0]:
            configs.append((f"W={W:>2d},a={alpha:.1f}", W, alpha, "ma_gap_cumsum_chop"))

    results = []
    t0 = time.time()
    for i, (label, W, alpha, col) in enumerate(configs, 1):
        ts = time.time()
        r = _run(sd, base_cfg, W, alpha, col)
        r["label"] = label
        r["chop_window_bars"] = W
        r["chop_weight_alpha"] = alpha
        r["score_column"] = col
        results.append(r)
        feb10_str = f"feb10={r['feb10']:+.2f}" if r['feb10'] is not None else "feb10=n/a"
        print(f"[{i:>2d}/{len(configs)}] {label:<14s} ret={r['ret']:+6.3f}%  "
              f"trips={r['trips']:>3d}  W/L={r['w']}/{r['l']}  "
              f"worst={r['worst']:+.2f}  {feb10_str}  "
              f"σ={r['std']:.3f}%  days≤-0.3={r['days_under_-0.3']}  "
              f"({time.time()-ts:.1f}s)")

    print(f"\nTotal {time.time()-t0:.1f}s\n")
    df = pd.DataFrame(results).sort_values("ret", ascending=False)
    cols = ["label", "chop_window_bars", "chop_weight_alpha", "ret", "trips",
            "w", "l", "worst", "best", "std", "feb10",
            "days_under_-0.3", "days_under_-0.5"]
    print(df[cols].to_string(index=False))
    out = "results_ytd_scanner_optimized/_chop_detector_results.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()

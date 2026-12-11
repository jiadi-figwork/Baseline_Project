"""sweep_combined_years.py — Run the scanner across 2025 + 2026 with param overrides.

Used to tune the new filters introduced after the 2025 autopsy:
    * atr_window_bars / atr_stop_mult       — vol-adaptive stop
    * trend_slope_window_bars / trend_slope_min — trend-confirmation gate
    * vol_regime_window_bars / vol_regime_max_pct — vol stand-down
    * min_hold_bars / profit_giveback_pct   — re-tuned on combined set

Each parameter dict is applied on top of config.yaml's strategy section and
evaluated on every trading day in BOTH 2025 and 2026 data dirs.  The output
is one row per parameter combination with combined compound return and
per-year splits, sorted by worst-year return (so robustness wins ties).

Usage
-----
    # single-point eval of current config (no overrides)
    python3 sweep_combined_years.py

    # small built-in grid
    python3 sweep_combined_years.py --grid

    # custom overrides from CLI (json)
    python3 sweep_combined_years.py --overrides '{"atr_stop_mult":2.0, "trend_slope_window_bars":120}'
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

import builtins
import contextlib
import io

from quantbot.config import load_config  # noqa: E402
from run_ytd_universe_scanner import (  # noqa: E402
    _find_csv,
    _load_symbol_data,
    _run_one_day,
    RECOMMENDED_UNIVERSE,
)


@contextlib.contextmanager
def _silence_scanner():
    """Redirect stdout so per-bar scanner prints don't flood the sweep log."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield


DATA_DIRS = {
    "2025": Path("data/market_data_2025"),
    "2026": Path("data/market_data_2026_ytd"),
}


def _load_universe(data_dir: Path, symbols: list[str]) -> dict[str, pd.DataFrame]:
    symbol_data: dict[str, pd.DataFrame] = {}
    for s in symbols:
        try:
            path = _find_csv(data_dir, s)
        except FileNotFoundError:
            continue
        symbol_data[s] = _load_symbol_data(path)
    return symbol_data


@dataclass
class YearResult:
    year: str
    days: int = 0
    compound_pct: float = 0.0
    sum_pct: float = 0.0
    win_days: int = 0
    round_trips: int = 0
    best_day_pct: float = 0.0
    worst_day_pct: float = 0.0


def _eval_one_year(
    year: str,
    data_dir: Path,
    symbols: list[str],
    base_cfg: dict,
    overrides: dict,
) -> YearResult:
    cfg = copy.deepcopy(base_cfg)
    cfg["strategy"].update(overrides)

    strat = cfg["strategy"]
    bt = cfg["backtest"]

    scan_interval = int(strat.get("scan_interval_bars", 5))
    min_score = float(strat.get("min_score_threshold", 0.0))
    open_buffer_bars = int(strat.get("open_buffer_bars", 15))
    min_hold_bars = int(strat.get("min_hold_bars", 10))
    allow_mid_position_switch = bool(strat.get("allow_mid_position_switch", False))
    entry_cutoff_bars = int(strat.get("entry_cutoff_bars", 0))
    profit_giveback_pct = float(strat.get("profit_giveback_pct", 0.0))
    giveback_min_hold_bars = int(strat.get("giveback_min_hold_bars", 0))
    score_column = str(strat.get("score_column", "ma_gap_cumsum"))
    atr_stop_mult = float(strat.get("atr_stop_mult", 0.0))
    # Circuit breakers — forward through so overrides take effect
    daily_stop_pct = float(strat.get("daily_loss_stop_pct", 0.0))
    max_consecutive_losses = int(strat.get("max_consecutive_losses", 0))
    max_per_symbol_losses = int(strat.get("per_symbol_loss_block_count", 0))

    symbol_data = _load_universe(data_dir, symbols)
    if not symbol_data:
        return YearResult(year=year)

    all_dates = sorted({d for df in symbol_data.values() for d in df.index.normalize().unique()})
    res = YearResult(year=year)
    eq = 1.0
    for trade_date in all_dates:
        day_cfg = copy.deepcopy(cfg)
        dl = trade_date.strftime("%Y-%m-%d")
        day_cfg["backtest"]["start"] = f"{dl}T09:30:00"
        day_cfg["backtest"]["end"] = f"{dl}T16:00:00"
        try:
            with _silence_scanner():
                day_res = _run_one_day(
                    trade_date=trade_date,
                    symbol_data=symbol_data,
                    cfg=day_cfg,
                    scan_interval=scan_interval,
                    min_score=min_score,
                    open_buffer_bars=open_buffer_bars,
                    min_hold_bars=min_hold_bars,
                    allow_mid_position_switch=allow_mid_position_switch,
                    entry_cutoff_bars=entry_cutoff_bars,
                    profit_giveback_pct=profit_giveback_pct,
                    giveback_min_hold_bars=giveback_min_hold_bars,
                    daily_stop_pct=daily_stop_pct,
                    max_consecutive_losses=max_consecutive_losses,
                    max_per_symbol_losses=max_per_symbol_losses,
                    score_column=score_column,
                    atr_stop_mult=atr_stop_mult,
                    out_dir=None,
                )
        except Exception as exc:  # noqa: BLE001
            print(f"  [{year} {dl}] ERROR: {exc}")
            continue
        if day_res is None:
            continue
        ret = float(day_res.summary.get("total_return_pct", 0.0))
        trips = int(day_res.summary.get("round_trips", 0))
        res.days += 1
        res.sum_pct += ret
        res.round_trips += trips
        if ret > 0:
            res.win_days += 1
        if ret > res.best_day_pct or res.days == 1:
            res.best_day_pct = ret
        if ret < res.worst_day_pct or res.days == 1:
            res.worst_day_pct = ret
        eq *= 1.0 + ret / 100.0

    res.compound_pct = (eq - 1.0) * 100.0
    return res


def _run_combo(
    label: str,
    overrides: dict,
    base_cfg: dict,
    symbols: list[str],
) -> dict:
    by_year = {}
    for year, data_dir in DATA_DIRS.items():
        by_year[year] = _eval_one_year(year, data_dir, symbols, base_cfg, overrides)
    combined_days = sum(r.days for r in by_year.values())
    combined_trips = sum(r.round_trips for r in by_year.values())
    combined_eq = 1.0
    for r in by_year.values():
        combined_eq *= 1.0 + r.compound_pct / 100.0
    combined_compound = (combined_eq - 1.0) * 100.0
    worst_year = min((r.compound_pct for r in by_year.values()))
    best_year = max((r.compound_pct for r in by_year.values()))
    row = {
        "label": label,
        "overrides": json.dumps(overrides, sort_keys=True),
        "combined_compound_pct": round(combined_compound, 3),
        "worst_year_pct": round(worst_year, 3),
        "best_year_pct": round(best_year, 3),
        "combined_days": combined_days,
        "combined_round_trips": combined_trips,
    }
    for year, r in by_year.items():
        row[f"{year}_compound_pct"] = round(r.compound_pct, 3)
        row[f"{year}_days"] = r.days
        row[f"{year}_win_days"] = r.win_days
        row[f"{year}_trips"] = r.round_trips
        row[f"{year}_worst"] = round(r.worst_day_pct, 3)
        row[f"{year}_best"] = round(r.best_day_pct, 3)
    return row


def _build_grid() -> list[tuple[str, dict]]:
    """Narrow grid — 12 combos.  Intent: find whether any single add
    (or pair) flips 2025 into at least breakeven while preserving 2026.

    Dimensions:
      atr_stop_mult  0 (keep fixed 0.8%), 2.5  → 2 options
      trend_slope_w  0 (disabled), 120         → 2 options
      vol_regime     none, 0.002               → 2 options
    Plus a handful of 'tune together' rows at the end.
    """
    combos: list[tuple[str, dict]] = []
    combos.append(("baseline", {}))

    # Each filter in isolation
    combos.append(("atr2.5_only", {"atr_window_bars": 14, "atr_stop_mult": 2.5}))
    combos.append(("atr3.5_only", {"atr_window_bars": 14, "atr_stop_mult": 3.5}))
    combos.append(("slope120_only", {"trend_slope_window_bars": 120, "trend_slope_min": 0.0}))
    combos.append(("vol0.002_only", {"vol_regime_window_bars": 30, "vol_regime_max_pct": 0.002}))

    # Pairs
    combos.append(("atr2.5_slope120",
                   {"atr_window_bars": 14, "atr_stop_mult": 2.5,
                    "trend_slope_window_bars": 120, "trend_slope_min": 0.0}))
    combos.append(("atr2.5_vol0.002",
                   {"atr_window_bars": 14, "atr_stop_mult": 2.5,
                    "vol_regime_window_bars": 30, "vol_regime_max_pct": 0.002}))
    combos.append(("slope120_vol0.002",
                   {"trend_slope_window_bars": 120, "trend_slope_min": 0.0,
                    "vol_regime_window_bars": 30, "vol_regime_max_pct": 0.002}))

    # All three
    combos.append(("atr2.5_slope120_vol0.002",
                   {"atr_window_bars": 14, "atr_stop_mult": 2.5,
                    "trend_slope_window_bars": 120, "trend_slope_min": 0.0,
                    "vol_regime_window_bars": 30, "vol_regime_max_pct": 0.002}))

    # All three + re-tune giveback/min-hold combinations
    combos.append(("all3_hold25_gb0.4",
                   {"atr_window_bars": 14, "atr_stop_mult": 2.5,
                    "trend_slope_window_bars": 120, "trend_slope_min": 0.0,
                    "vol_regime_window_bars": 30, "vol_regime_max_pct": 0.002,
                    "min_hold_bars": 25, "profit_giveback_pct": 0.4}))
    combos.append(("all3_hold25_gb0.6",
                   {"atr_window_bars": 14, "atr_stop_mult": 2.5,
                    "trend_slope_window_bars": 120, "trend_slope_min": 0.0,
                    "vol_regime_window_bars": 30, "vol_regime_max_pct": 0.002,
                    "min_hold_bars": 25, "profit_giveback_pct": 0.6}))
    combos.append(("all3_hold10_gb0.5",
                   {"atr_window_bars": 14, "atr_stop_mult": 2.5,
                    "trend_slope_window_bars": 120, "trend_slope_min": 0.0,
                    "vol_regime_window_bars": 30, "vol_regime_max_pct": 0.002,
                    "min_hold_bars": 10, "profit_giveback_pct": 0.5}))
    return combos


def _build_grid_v2() -> list[tuple[str, dict]]:
    """Second grid — focus on entry quality rather than stop width.

    Autopsy showed stops themselves are rare (13 of 1070 trips in 2025)
    but catastrophic when they hit.  Either remove them entirely so
    giveback handles everything, or tighten entries so marginal
    trades never get taken.
    """
    combos: list[tuple[str, dict]] = []

    # No-stop variants (rely on signal_exit / giveback only)
    combos.append(("nostop", {"stop_loss_pct": 0.0}))
    combos.append(("nostop_slope120",
                   {"stop_loss_pct": 0.0,
                    "trend_slope_window_bars": 120, "trend_slope_min": 0.0}))
    combos.append(("nostop_slope120_strict",
                   {"stop_loss_pct": 0.0,
                    "trend_slope_window_bars": 120, "trend_slope_min": 5e-5}))

    # Very wide ATR stop (let signal_exit do most of the work)
    combos.append(("atr5_wide",
                   {"atr_window_bars": 14, "atr_stop_mult": 5.0}))
    combos.append(("atr5_slope120",
                   {"atr_window_bars": 14, "atr_stop_mult": 5.0,
                    "trend_slope_window_bars": 120, "trend_slope_min": 0.0}))

    # Higher min_score threshold (ignore marginal momentum)
    combos.append(("minscore0.0015", {"min_score_threshold": 0.0015}))
    combos.append(("minscore0.0020", {"min_score_threshold": 0.0020}))
    combos.append(("minscore0.0020_slope",
                   {"min_score_threshold": 0.0020,
                    "trend_slope_window_bars": 120, "trend_slope_min": 0.0}))

    # Tighter vol filter using the observed per-bar stdev scale (~0.0006)
    combos.append(("vol0.0008",
                   {"vol_regime_window_bars": 30, "vol_regime_max_pct": 0.0008}))
    combos.append(("vol0.0008_slope",
                   {"vol_regime_window_bars": 30, "vol_regime_max_pct": 0.0008,
                    "trend_slope_window_bars": 120, "trend_slope_min": 0.0}))

    # Combined: no-stop + slope + higher min-score + tighter vol
    combos.append(("nostop_slope_ms0.0015",
                   {"stop_loss_pct": 0.0,
                    "trend_slope_window_bars": 120, "trend_slope_min": 0.0,
                    "min_score_threshold": 0.0015}))
    combos.append(("nostop_slope_ms0.0020",
                   {"stop_loss_pct": 0.0,
                    "trend_slope_window_bars": 120, "trend_slope_min": 0.0,
                    "min_score_threshold": 0.0020}))
    combos.append(("nostop_slope_ms0.0020_vol",
                   {"stop_loss_pct": 0.0,
                    "trend_slope_window_bars": 120, "trend_slope_min": 0.0,
                    "min_score_threshold": 0.0020,
                    "vol_regime_window_bars": 30, "vol_regime_max_pct": 0.0008}))
    return combos


def _build_grid_v3() -> list[tuple[str, dict]]:
    """Third grid — build on the v2 winner (nostop + slope + ms0.002) and
    add circuit breakers targeting 2025's long daily bleed."""
    base = {
        "stop_loss_pct": 0.0,
        "trend_slope_window_bars": 120, "trend_slope_min": 0.0,
        "min_score_threshold": 0.0020,
        "vol_regime_window_bars": 30, "vol_regime_max_pct": 0.0008,
    }
    combos: list[tuple[str, dict]] = []

    # Anchor re-run of v2 winner
    combos.append(("v2_winner", base))

    # Per-symbol loss block — 2/3/4 strikes
    for n in [2, 3, 4]:
        combos.append((f"psl{n}", {**base, "per_symbol_loss_block_count": n}))

    # Max-consecutive-loss block
    for n in [3, 4, 5]:
        combos.append((f"mcl{n}", {**base, "max_consecutive_losses": n}))

    # Daily-stop (pct of equity at which we bail for the day)
    for p in [0.004, 0.006, 0.008]:
        combos.append((f"dstop{p}", {**base, "daily_loss_stop_pct": p}))

    # Tighter entry cutoff (morning-only)
    for c in [90, 120]:
        combos.append((f"cutoff{c}", {**base, "entry_cutoff_bars": c}))

    # Stronger chop weight (alpha=1.0 instead of 0.5)
    combos.append(("chop_a1.0", {**base, "chop_weight_alpha": 1.0}))

    # Combine winners: slope + ms + vol + psl3 + daily_stop + tighter cutoff
    combos.append(("psl3_dstop0.006", {**base,
                                        "per_symbol_loss_block_count": 3,
                                        "daily_loss_stop_pct": 0.006}))
    combos.append(("psl3_dstop0.006_cutoff120", {**base,
                                                  "per_symbol_loss_block_count": 3,
                                                  "daily_loss_stop_pct": 0.006,
                                                  "entry_cutoff_bars": 120}))
    combos.append(("psl2_dstop0.004_cutoff90", {**base,
                                                 "per_symbol_loss_block_count": 2,
                                                 "daily_loss_stop_pct": 0.004,
                                                 "entry_cutoff_bars": 90}))
    return combos


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--symbols", nargs="+", default=RECOMMENDED_UNIVERSE)
    p.add_argument("--grid", action="store_true", help="Run built-in grid sweep")
    p.add_argument("--grid2", action="store_true", help="Run second (entry-quality) grid")
    p.add_argument("--grid3", action="store_true", help="Run third (circuit-breaker) grid")
    p.add_argument("--overrides", default=None, help="JSON dict of strategy overrides")
    p.add_argument("--out", default="results_combined_sweep/combined_sweep.csv")
    args = p.parse_args()

    base_cfg = load_config(args.config)

    if args.grid:
        combos = _build_grid()
    elif args.grid2:
        combos = _build_grid_v2()
    elif args.grid3:
        combos = _build_grid_v3()
    else:
        overrides = json.loads(args.overrides) if args.overrides else {}
        combos = [("user", overrides)]

    print(f"Running {len(combos)} combo(s) over {sum(1 for _ in DATA_DIRS)} years "
          f"on {args.symbols}")
    rows = []
    for i, (label, overrides) in enumerate(combos, 1):
        print(f"\n[{i}/{len(combos)}] {label}  overrides={overrides}")
        row = _run_combo(label, overrides, base_cfg, args.symbols)
        rows.append(row)
        print(f"  combined={row['combined_compound_pct']:+.2f}%  "
              f"2025={row['2025_compound_pct']:+.2f}%  "
              f"2026={row['2026_compound_pct']:+.2f}%  "
              f"trips={row['combined_round_trips']}")

    df = pd.DataFrame(rows)
    # Robust sort: worst-year first, combined second
    df = df.sort_values(["worst_year_pct", "combined_compound_pct"], ascending=[False, False])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print("\n=== RANKED BY WORST-YEAR RETURN ===")
    print(df[["label", "combined_compound_pct", "worst_year_pct",
              "2025_compound_pct", "2026_compound_pct",
              "combined_round_trips"]].head(12).to_string(index=False))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

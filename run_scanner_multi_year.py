"""run_scanner_multi_year.py — Scanner backtest across 2023..2026 on the 14-sym universe.

Wraps run_ytd_universe_scanner._run_one_day in a year loop so we can produce
a single daily-return CSV that matches the shape of run_orb_backtest.py /
run_xsm_backtest.py outputs (year, date, portfolio_return_pct, ...).
That way the multi-strategy correlation runner can ingest the scanner sleeve
on the same wider window we used for ORB and XSM.

Output layout
-------------
    <out-dir>/
        daily_scanner.csv      one row per (year, date) with portfolio_return_pct
        per_year_summary.csv   one row per year with compound, sharpe, worst, best
        per_symbol_contribution.csv   per-(year,symbol) breakdown
        run_metadata.json      inputs to the run

Usage
-----
    python3 run_scanner_multi_year.py --config config.yaml \
        --years 2023 2024 2025 2026 \
        --out-dir results_scanner_14sym
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import io
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from quantbot.config import load_config  # noqa: E402
from run_ytd_universe_scanner import (  # noqa: E402
    DayScannerResult,
    _find_csv,
    _load_symbol_data,
    _run_one_day,
)


DATA_DIRS: dict[str, Path] = {
    "2020": Path("data/market_data_2020"),
    "2021": Path("data/market_data_2021"),
    "2022": Path("data/market_data_2022"),
    "2023": Path("data/market_data_2023"),
    "2024": Path("data/market_data_2024"),
    "2025": Path("data/market_data_2025"),
    "2026": Path("data/market_data_2026_ytd"),
}

# 14-sym expanded universe — same one ORB + XSM run on.
EXPANDED_UNIVERSE_14: list[str] = [
    "XLK", "XLE", "XLV", "XLY",
    "XLF", "XLI", "XLB", "XLU",
    "XLP", "XLRE", "XLC",
    "GLD", "SPY", "QQQ",
]


@contextlib.contextmanager
def _silence_scanner():
    """Suppress per-bar scanner noise so the per-day printer stays readable."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield


def _load_universe(data_dir: Path, symbols: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        try:
            path = _find_csv(data_dir, sym)
        except FileNotFoundError:
            print(f"  ! {sym}: no CSV in {data_dir} — skipping")
            continue
        out[sym] = _load_symbol_data(path)
    return out


def _ann_sharpe(returns_pct: list[float]) -> float:
    n = len(returns_pct)
    if n < 2:
        return 0.0
    arr = pd.Series(returns_pct) / 100.0
    mu = arr.mean()
    sd = arr.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(mu / sd) * math.sqrt(252)


def _ann_vol_pct(returns_pct: list[float]) -> float:
    n = len(returns_pct)
    if n < 2:
        return 0.0
    arr = pd.Series(returns_pct) / 100.0
    sd = arr.std(ddof=1)
    return float(sd) * math.sqrt(252) * 100.0


def _compound(returns_pct: list[float]) -> float:
    eq = 1.0
    for r in returns_pct:
        eq *= 1.0 + float(r) / 100.0
    return (eq - 1.0) * 100.0


def _run_one_year(
    year: str,
    data_dir: Path,
    symbols: list[str],
    base_cfg: dict[str, Any],
    *,
    out_root: Path,
    silent_per_day: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run scanner per day for `year`. Returns (day_rows, contrib_rows).

    day_rows columns:
        year, date, portfolio_return_pct, round_trips, win_rate_pct, symbols_traded
    contrib_rows columns:
        year, symbol, days_selected, days_traded, round_trips, gross_pnl,
        winning_days, losing_days
    """
    if not data_dir.exists():
        print(f"  [{year}] data dir missing: {data_dir} — skipping")
        return [], []

    print(f"  [{year}] loading {len(symbols)} symbols from {data_dir}")
    symbol_data = _load_universe(data_dir, symbols)
    if not symbol_data:
        print(f"  [{year}] no usable CSVs found — skipping")
        return [], []

    strat = base_cfg["strategy"]
    bt = base_cfg["backtest"]

    scan_interval = int(strat.get("scan_interval_bars", 5))
    min_score = float(strat.get("min_score_threshold", 0.0))
    open_buffer_bars = int(strat.get("open_buffer_bars", 15))
    min_hold_bars = int(strat.get("min_hold_bars", 10))
    allow_mid_position_switch = bool(strat.get("allow_mid_position_switch", False))
    entry_cutoff_bars = int(strat.get("entry_cutoff_bars", 0))
    profit_giveback_pct = float(strat.get("profit_giveback_pct", 0.0))
    giveback_min_hold_bars = int(strat.get("giveback_min_hold_bars", 0))
    daily_stop_pct = float(strat.get("daily_loss_stop_pct", 0.0))
    max_consecutive_losses = int(strat.get("max_consecutive_losses", 0))
    max_per_symbol_losses = int(strat.get("per_symbol_loss_block_count", 0))
    score_column = str(strat.get("score_column", "ma_gap_cumsum"))
    atr_stop_mult = float(strat.get("atr_stop_mult", 0.0))

    all_dates = sorted({d for df in symbol_data.values() for d in df.index.normalize().unique()})
    # restrict to dates that fall in the calendar year (2026 partial-pull
    # data already does this naturally).
    target_year = int(year)
    trade_dates = [d for d in all_dates if d.year == target_year]
    print(f"  [{year}] {len(trade_dates)} trading dates "
          f"({trade_dates[0].date() if trade_dates else 'n/a'} -> "
          f"{trade_dates[-1].date() if trade_dates else 'n/a'})")

    daily_results: list[DayScannerResult] = []
    day_rows: list[dict[str, Any]] = []

    for trade_date in trade_dates:
        date_label = trade_date.strftime("%Y-%m-%d")
        cfg = copy.deepcopy(base_cfg)
        cfg["backtest"]["start"] = f"{date_label}T09:30:00"
        cfg["backtest"]["end"] = f"{date_label}T16:00:00"
        try:
            ctx = _silence_scanner() if silent_per_day else contextlib.nullcontext()
            with ctx:
                res = _run_one_day(
                    trade_date=trade_date,
                    symbol_data=symbol_data,
                    cfg=cfg,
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
            print(f"  [{year} {date_label}] ERROR: {exc}")
            continue

        if res is None:
            continue

        daily_results.append(res)
        s = res.summary
        symbols_traded = s.get("symbols_traded", [])
        if isinstance(symbols_traded, list):
            symbols_traded_str = "|".join(str(x) for x in symbols_traded)
        else:
            symbols_traded_str = str(symbols_traded)

        day_rows.append({
            "year":                  year,
            "date":                  date_label,
            "portfolio_return_pct":  round(float(s.get("total_return_pct", 0.0)), 6),
            "round_trips":           int(s.get("round_trips", 0)),
            "win_rate_pct":          round(float(s.get("win_rate_pct", 0.0)), 3),
            "symbols_traded":        symbols_traded_str,
        })

    # ------------- per-symbol contribution this year -------------------
    sym_stats: dict[str, dict[str, Any]] = {}
    for day in daily_results:
        active = set()
        if not day.equity_curve.empty and "active_symbol" in day.equity_curve.columns:
            active = {str(x) for x in day.equity_curve["active_symbol"].dropna().unique() if x}
        for sym in active:
            row = sym_stats.setdefault(sym, {
                "year": year, "symbol": sym, "days_selected": 0, "days_traded": 0,
                "round_trips": 0, "gross_pnl": 0.0, "winning_days": 0, "losing_days": 0,
            })
            row["days_selected"] += 1
        if day.trades.empty or "symbol" not in day.trades.columns:
            continue
        t = day.trades.copy().sort_values("date")
        for sym, sym_trades in t.groupby("symbol"):
            buys = sym_trades[sym_trades["side"] == "BUY"].reset_index(drop=True)
            sells = sym_trades[sym_trades["side"] == "SELL"].reset_index(drop=True)
            trips = min(len(buys), len(sells))
            if trips == 0:
                continue
            pnl = 0.0
            for i in range(trips):
                br, sr = buys.iloc[i], sells.iloc[i]
                pnl += (float(sr["price"]) - float(br["price"])) * float(br["shares"]) \
                    - float(br.get("fee", 0.0)) - float(sr.get("fee", 0.0))
            row = sym_stats.setdefault(sym, {
                "year": year, "symbol": sym, "days_selected": 0, "days_traded": 0,
                "round_trips": 0, "gross_pnl": 0.0, "winning_days": 0, "losing_days": 0,
            })
            row["days_traded"] += 1
            row["round_trips"] += int(trips)
            row["gross_pnl"] += float(pnl)
            if pnl > 0:
                row["winning_days"] += 1
            elif pnl < 0:
                row["losing_days"] += 1

    contrib_rows = []
    for sym, s in sorted(sym_stats.items(), key=lambda kv: kv[1]["gross_pnl"], reverse=True):
        contrib_rows.append({
            "year":          s["year"],
            "symbol":        s["symbol"],
            "days_selected": s["days_selected"],
            "days_traded":   s["days_traded"],
            "round_trips":   s["round_trips"],
            "gross_pnl":     round(s["gross_pnl"], 2),
            "winning_days":  s["winning_days"],
            "losing_days":   s["losing_days"],
        })

    rets = [r["portfolio_return_pct"] for r in day_rows]
    if rets:
        compound = _compound(rets)
        sharpe = _ann_sharpe(rets)
        vol = _ann_vol_pct(rets)
        win = sum(1 for r in rets if r > 0)
        loss = sum(1 for r in rets if r < 0)
        worst = min(rets)
        best = max(rets)
        print(f"  [{year}]  days={len(rets):>4d}  compound={compound:+6.2f}%  "
              f"sharpe={sharpe:+.2f}  vol={vol:.2f}%  "
              f"win/loss={win}/{loss}  worst={worst:+.2f}%  best={best:+.2f}%")
    else:
        print(f"  [{year}]  no clean days")

    return day_rows, contrib_rows


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True, help="Path to YAML config file")
    p.add_argument("--symbols", nargs="+", default=EXPANDED_UNIVERSE_14)
    p.add_argument("--years", nargs="+", default=None,
                   help=f"Years to run. Default: every available year in "
                        f"{list(DATA_DIRS.keys())}")
    p.add_argument("--out-dir", default="results_scanner_14sym")
    p.add_argument("--show-per-day", action="store_true",
                   help="Forward per-bar scanner prints (default: silent).")
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    if args.years is not None:
        active_years = {y: DATA_DIRS[y] for y in args.years if y in DATA_DIRS}
        missing = [y for y in args.years if y not in DATA_DIRS]
        if missing:
            print(f"WARN: requested years not in DATA_DIRS catalog: {missing}")
    else:
        active_years = {y: d for y, d in DATA_DIRS.items() if d.exists()}

    if not active_years:
        print("ERROR: no usable data folders found.", file=sys.stderr)
        return 2

    base_cfg = load_config(args.config)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print(f" Multi-year scanner backtest")
    print(f"  symbols  ({len(args.symbols)}) {' '.join(args.symbols)}")
    print(f"  years    {list(active_years.keys())}")
    print(f"  out_dir  {out_root.resolve()}")
    print("=" * 76)

    all_rows: list[dict[str, Any]] = []
    all_contrib: list[dict[str, Any]] = []

    for year, data_dir in active_years.items():
        print(f"\n--- year {year}  ({data_dir})")
        rows, contrib = _run_one_year(
            year=year,
            data_dir=data_dir,
            symbols=args.symbols,
            base_cfg=base_cfg,
            out_root=out_root,
            silent_per_day=not args.show_per_day,
        )
        all_rows.extend(rows)
        all_contrib.extend(contrib)

    if not all_rows:
        print("No daily rows produced.")
        return 1

    # Persist daily CSV
    daily_path = out_root / "daily_scanner.csv"
    fields = ["year", "date", "portfolio_return_pct", "round_trips",
              "win_rate_pct", "symbols_traded"]
    with daily_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)

    # Per-year summary
    per_year_rows: list[dict[str, Any]] = []
    by_year: dict[str, list[float]] = defaultdict(list)
    for r in all_rows:
        by_year[r["year"]].append(r["portfolio_return_pct"])
    for year, rets in sorted(by_year.items()):
        per_year_rows.append({
            "year": year,
            "days": len(rets),
            "compound_pct": round(_compound(rets), 4),
            "sum_pct": round(sum(rets), 4),
            "ann_sharpe": round(_ann_sharpe(rets), 4),
            "ann_vol_pct": round(_ann_vol_pct(rets), 4),
            "win_days": sum(1 for r in rets if r > 0),
            "loss_days": sum(1 for r in rets if r < 0),
            "best_day_pct": round(max(rets), 4),
            "worst_day_pct": round(min(rets), 4),
        })
    # Combined row across years (compounded)
    combined_eq = 1.0
    combined_rets: list[float] = []
    for r in per_year_rows:
        combined_eq *= 1.0 + r["compound_pct"] / 100.0
    for r in all_rows:
        combined_rets.append(r["portfolio_return_pct"])
    per_year_rows.append({
        "year": "combined",
        "days": sum(r["days"] for r in per_year_rows),
        "compound_pct": round((combined_eq - 1.0) * 100.0, 4),
        "sum_pct": round(sum(r["sum_pct"] for r in per_year_rows), 4),
        "ann_sharpe": round(_ann_sharpe(combined_rets), 4),
        "ann_vol_pct": round(_ann_vol_pct(combined_rets), 4),
        "win_days": sum(r["win_days"] for r in per_year_rows),
        "loss_days": sum(r["loss_days"] for r in per_year_rows),
        "best_day_pct": round(max(r["best_day_pct"] for r in per_year_rows), 4),
        "worst_day_pct": round(min(r["worst_day_pct"] for r in per_year_rows), 4),
    })

    summary_path = out_root / "per_year_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_year_rows[0].keys()))
        w.writeheader()
        w.writerows(per_year_rows)

    # Per-symbol contribution (per year)
    if all_contrib:
        contrib_path = out_root / "per_symbol_contribution.csv"
        with contrib_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_contrib[0].keys()))
            w.writeheader()
            w.writerows(all_contrib)

    # Run metadata
    (out_root / "run_metadata.json").write_text(json.dumps({
        "symbols": args.symbols,
        "years":   list(active_years.keys()),
        "config":  args.config,
    }, indent=2), encoding="utf-8")

    print("\n" + "=" * 76)
    print(" Per-year summary:")
    for r in per_year_rows:
        print(f"  {str(r['year']):<10s} days={r['days']:>4d}  "
              f"compound={r['compound_pct']:+6.2f}%  "
              f"sharpe={r['ann_sharpe']:+.2f}  "
              f"vol={r['ann_vol_pct']:>5.2f}%  "
              f"worst={r['worst_day_pct']:+.2f}%  best={r['best_day_pct']:+.2f}%")
    print(f"\nOutputs: {out_root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

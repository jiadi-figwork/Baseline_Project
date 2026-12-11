"""xs_ma_area.py — single-script run+report for XS MA-area v2.

Reads `config_xs_ma_area_v2.yaml` (or any YAML supplied via --config), runs
the full sweep, and writes:

  trades_<label>.csv, daily_<label>.csv, summary.csv
  oos_table.csv                   per-variant 2025/2026/ALL metrics
  symbol_summary.csv              per-(variant, symbol) contribution
  equity_curves.png               cumulative equity per variant (single panel)
  symbol_summary.png              symbol contribution heatmap × variants
  signal_charts/<variant>/best_NN_YYYY-MM-DD.png    top-N best days
  signal_charts/<variant>/worst_NN_YYYY-MM-DD.png   top-N worst days

Each best/worst day chart shows the top 9 contributing symbols on that day
with EMA(fast)/EMA(slow) overlays and ▲ entry / ▼ exit markers.

Quick start:
  python3 xs_ma_area.py --config config_xs_ma_area_v2.yaml

CLI flags from run_xs_ma_area_v2.py and compare_xs_ma_area_v2.py both still
work — they override config values.  Pass `--no-report` to skip the visuals
(useful if you want CSVs only and will plot later).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

# Reuse runner internals.
from run_xs_ma_area_v2 import (  # noqa: E402
    XSAreaConfig,
    _make_label,
    _run_one_year,
    _write_trades,
    _write_daily,
    _summarize,
    _load_config_file,
    _coerce_ma_pairs,
    _parse_ma_pair,
    _load_proba_lookup,
    ALLOCATION_FRACTION,
    K_MAX,
    HARD_STOP_PCT,
    TRAIL_ACTIVATION_PCT,
)
from run_dynamic_intraday import (  # noqa: E402
    DATA_DIRS,
    DEFAULT_COMMISSION_PCT,
    STOCKS_50_BY_ADV,
    _load_universe,
)

# Reuse report internals.
from compare_xs_ma_area_v2 import (  # noqa: E402
    _per_variant_metrics,
    _symbol_summary,
    _build_symbol_summary_chart,
    _build_day_chart,
    _parse_ma_from_label,
)


# ---------------------------------------------------------------------------
# Slim equity-curve chart (replaces the prior 4-panel report)
# ---------------------------------------------------------------------------
def _build_equity_chart(daily_by_label: dict[str, pd.DataFrame],
                        out_path: Path) -> None:
    """Single panel: cumulative equity ($1 → $X) per variant."""
    if not daily_by_label:
        return
    fig, ax = plt.subplots(figsize=(11, 6))
    cmap = plt.colormaps.get_cmap("tab10")
    labels = sorted(daily_by_label)

    has_2026 = False
    for i, label in enumerate(labels):
        d = daily_by_label[label].copy()
        if d.empty:
            continue
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values("date")
        rets = d["portfolio_return_pct"].astype(float) / 100.0
        eq = (1.0 + rets).cumprod()
        ax.plot(d["date"], eq, color=cmap(i % 10), label=label,
                 linewidth=1.4, alpha=0.9)
        if (d["date"].dt.year >= 2026).any():
            has_2026 = True

    if has_2026:
        ax.axvline(pd.Timestamp("2026-01-01"), color="#444",
                    linewidth=0.7, linestyle=":")
        ymin, ymax = ax.get_ylim()
        ax.text(pd.Timestamp("2026-01-01"), ymax * 0.99, " 2026",
                 fontsize=9, va="top", color="#444")

    ax.axhline(1.0, color="#888", linewidth=0.6)
    ax.set_title("XS MA-area v2 — cumulative equity per variant ($1 → $X)",
                 fontsize=12)
    ax.set_ylabel("Cumulative equity")
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    pre_args, _ = pre.parse_known_args()
    raw_cfg = _load_config_file(pre_args.config)
    data_cfg = (raw_cfg.get("data") or {})
    sweep_cfg = (raw_cfg.get("sweep") or {})
    strat_cfg = (raw_cfg.get("strategy") or {})
    report_cfg = (raw_cfg.get("report") or {})

    def_years = data_cfg.get("years", ["2025", "2026"])
    def_symbols = data_cfg.get("symbols", None)
    def_commission = data_cfg.get("commission_pct", DEFAULT_COMMISSION_PCT)
    def_outdir = data_cfg.get("out_dir", "results/results_xs_ma_area_v2")
    def_ma_pairs = _coerce_ma_pairs(sweep_cfg.get("ma_pairs",
                                                    [[5, 20], [9, 21], [10, 30]]))
    def_idx = list(sweep_cfg.get("idx_thresholds", [0.10, 0.20]))
    def_area = list(sweep_cfg.get("area_thresholds", [2.0, 5.0]))
    def_nbest = report_cfg.get("n_best_days", 5)
    def_nworst = report_cfg.get("n_worst_days", 5)

    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=pre_args.config,
                   help="YAML config file; CLI flags override.")
    p.add_argument("--symbols", nargs="+", default=def_symbols)
    p.add_argument("--years", nargs="+", default=def_years,
                   choices=list(DATA_DIRS.keys()))
    p.add_argument("--idx-thresholds", nargs="+", type=float, default=def_idx)
    p.add_argument("--area-thresholds", nargs="+", type=float, default=def_area)
    p.add_argument("--ma-pairs", nargs="+", type=_parse_ma_pair,
                   default=def_ma_pairs)
    p.add_argument("--commission-pct", type=float, default=def_commission)
    p.add_argument("--out-dir", default=def_outdir)
    p.add_argument("--allocation-fraction", type=float,
                   default=strat_cfg.get("allocation_fraction", ALLOCATION_FRACTION))
    p.add_argument("--k-max", type=int,
                   default=strat_cfg.get("k_max", K_MAX))
    p.add_argument("--hard-stop-pct", type=float,
                   default=strat_cfg.get("hard_stop_pct", HARD_STOP_PCT))
    p.add_argument("--trail-activation-pct", type=float,
                   default=strat_cfg.get("trail_activation_pct", TRAIL_ACTIVATION_PCT))
    p.add_argument("--warmup-minutes", type=int,
                   default=strat_cfg.get("warmup_minutes", 30))
    p.add_argument("--exit-minute-of-day", type=int,
                   default=strat_cfg.get("exit_minute_of_day", 15 * 60 + 55))
    # ATR-based dynamic stop sizing.
    p.add_argument("--exit-sizing-mode",
                   default=strat_cfg.get("exit_sizing_mode", "fixed"),
                   choices=["fixed", "atr"])
    p.add_argument("--atr-window-bars", type=int,
                   default=strat_cfg.get("atr_window_bars", 30))
    p.add_argument("--stop-atr-mult", type=float,
                   default=strat_cfg.get("stop_atr_mult", 8.5))
    p.add_argument("--trail-activation-atr-mult", type=float,
                   default=strat_cfg.get("trail_activation_atr_mult", 5.5))
    p.add_argument("--stop-pct-min", type=float,
                   default=strat_cfg.get("stop_pct_min", 0.10))
    p.add_argument("--stop-pct-max", type=float,
                   default=strat_cfg.get("stop_pct_max", 1.50))
    p.add_argument("--trail-activation-pct-min", type=float,
                   default=strat_cfg.get("trail_activation_pct_min", 0.10))
    p.add_argument("--trail-activation-pct-max", type=float,
                   default=strat_cfg.get("trail_activation_pct_max", 1.00))
    # Allocation scheme.
    p.add_argument("--allocation-mode",
                   default=strat_cfg.get("allocation_mode", "cash_fraction"),
                   choices=["cash_fraction", "slot"])
    p.add_argument("--slot-weights", nargs="+", type=float,
                   default=list(strat_cfg.get("slot_weights",
                                                [0.50, 0.25, 0.25])))
    # Chop suppression knobs.
    p.add_argument("--entry-confirmation-bars", type=int,
                   default=strat_cfg.get("entry_confirmation_bars", 2))
    p.add_argument("--symbol-cooldown-min", type=int,
                   default=strat_cfg.get("symbol_cooldown_min", 30))
    p.add_argument("--max-stops-per-symbol-per-day", type=int,
                   default=strat_cfg.get("max_stops_per_symbol_per_day", 2))
    # Probability-lookup gate.
    p.add_argument("--proba-threshold", type=float,
                   default=strat_cfg.get("proba_threshold", 0.0))
    p.add_argument("--proba-table-dir",
                   default=strat_cfg.get("proba_table_dir",
                                            "results/proba_lookup_50"))
    p.add_argument("--ranking-mode",
                   default=strat_cfg.get("ranking_mode", "area"),
                   choices=["area", "proba", "proba_x_area"])
    p.add_argument("--n-best", type=int, default=def_nbest)
    p.add_argument("--n-worst", type=int, default=def_nworst)
    p.add_argument("--no-report", action="store_true",
                   help="Skip visual generation; emit CSVs only.")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    symbols = args.symbols or STOCKS_50_BY_ADV

    if args.allocation_mode == "slot" and len(args.slot_weights) != args.k_max:
        raise SystemExit(
            f"slot_weights has {len(args.slot_weights)} entries but k_max is "
            f"{args.k_max}; lengths must match in slot mode.")

    # Load probability lookup once if the gate is enabled.
    proba_table, proba_edges = ({}, {})
    if args.proba_threshold and args.proba_threshold > 0:
        proba_table, proba_edges = _load_proba_lookup(args.proba_table_dir)
        if not proba_table:
            raise SystemExit(
                f"--proba-threshold={args.proba_threshold} requires a proba "
                f"lookup at {args.proba_table_dir} (proba_table.csv + "
                f"bin_edges.json).  Run proba_lookup.py first.")
        print(f"  loaded probability table: {len(proba_table):,} buckets from "
              f"{args.proba_table_dir}")

    print("=" * 86)
    print(f" XS MA-area v2 (run+report)  N_universe={len(symbols)}  years={args.years}")
    if args.config:
        print(f" config={args.config}")
    print(f" ma_pairs={args.ma_pairs}")
    print(f" idx_thresholds={args.idx_thresholds}  area_thresholds={args.area_thresholds}")
    if args.allocation_mode == "slot":
        print(f" k_max={args.k_max}  alloc=SLOT  weights={args.slot_weights}  "
              f"warmup={args.warmup_minutes}min  eod={args.exit_minute_of_day}min")
    else:
        print(f" k_max={args.k_max}  alloc=CASH({args.allocation_fraction})  "
              f"warmup={args.warmup_minutes}min  eod={args.exit_minute_of_day}min")
    if args.exit_sizing_mode == "atr":
        print(f" sizing=ATR  atr_window={args.atr_window_bars}bars  "
              f"stop_mult={args.stop_atr_mult} (clamp {args.stop_pct_min}–{args.stop_pct_max}%)  "
              f"trail_mult={args.trail_activation_atr_mult} "
              f"(clamp {args.trail_activation_pct_min}–{args.trail_activation_pct_max}%)")
    else:
        print(f" sizing=FIXED  hard_stop={args.hard_stop_pct}%  "
              f"trail_activation={args.trail_activation_pct}%")
    print(f" out_dir={out_dir}")
    print("=" * 86)

    # Build configs and run sweep.
    summary_rows: list[dict[str, Any]] = []
    daily_by_label: dict[str, pd.DataFrame] = {}
    trades_by_label: dict[str, pd.DataFrame] = {}

    for ma_fast, ma_slow in args.ma_pairs:
        for idx_th in args.idx_thresholds:
            for area_th in args.area_thresholds:
                cfg = XSAreaConfig(
                    label=_make_label(idx_th, area_th, ma_fast, ma_slow),
                    idx_threshold=idx_th,
                    area_threshold=area_th,
                    ma_fast=ma_fast, ma_slow=ma_slow,
                    exit_minute_of_day=args.exit_minute_of_day,
                    warmup_minutes=args.warmup_minutes,
                    allocation_fraction=args.allocation_fraction,
                    k_max=args.k_max,
                    hard_stop_pct=args.hard_stop_pct,
                    trail_activation_pct=args.trail_activation_pct,
                    exit_sizing_mode=args.exit_sizing_mode,
                    atr_window_bars=args.atr_window_bars,
                    stop_atr_mult=args.stop_atr_mult,
                    trail_activation_atr_mult=args.trail_activation_atr_mult,
                    stop_pct_min=args.stop_pct_min,
                    stop_pct_max=args.stop_pct_max,
                    trail_activation_pct_min=args.trail_activation_pct_min,
                    trail_activation_pct_max=args.trail_activation_pct_max,
                    allocation_mode=args.allocation_mode,
                    slot_weights=tuple(args.slot_weights),
                    entry_confirmation_bars=args.entry_confirmation_bars,
                    symbol_cooldown_min=args.symbol_cooldown_min,
                    max_stops_per_symbol_per_day=args.max_stops_per_symbol_per_day,
                    proba_threshold=args.proba_threshold,
                    proba_table=proba_table,
                    proba_edges=proba_edges,
                    ranking_mode=args.ranking_mode,
                )
                print(f"\n--- variant: {cfg.label}  "
                      f"ma={ma_fast}x{ma_slow}  idx>{idx_th}%  area>{area_th}%·bars ---")
                trades_by_year: dict[str, list] = {}
                daily_by_year: dict[str, list] = {}
                all_trades = []
                all_daily = []
                for y in args.years:
                    t, d = _run_one_year(y, symbols, cfg, args.commission_pct)
                    trades_by_year[y] = t
                    daily_by_year[y] = d
                    all_trades.extend(t)
                    all_daily.extend(d)
                    if d:
                        rets = pd.Series([r["portfolio_return_pct"] for r in d]) / 100.0
                        cmp_pct = ((1 + rets).prod() - 1) * 100
                        print(f"  {y}: days={len(d):4d}  trades={len(t):5d}  "
                              f"compound={cmp_pct:+.2f}%  best={rets.max()*100:+.2f}%  "
                              f"worst={rets.min()*100:+.2f}%")
                _write_trades(out_dir / f"trades_{cfg.label}.csv", all_trades)
                _write_daily(out_dir / f"daily_{cfg.label}.csv", all_daily)
                summary_rows.extend(_summarize(cfg.label, trades_by_year,
                                               daily_by_year, cfg))
                # Stash dataframes for the report stage.
                daily_by_label[cfg.label] = pd.DataFrame(all_daily)
                if all_trades:
                    rows = [{
                        "year": t.year, "date": t.date, "symbol": t.symbol,
                        "label": t.label,
                        "entry_time": t.entry_time, "entry_price": t.entry_price,
                        "exit_time": t.exit_time, "exit_price": t.exit_price,
                        "entry_index": t.entry_index, "entry_area": t.entry_area,
                        "high_since_entry": t.high_since_entry,
                        "weight": t.weight, "slot": t.slot,
                        "exit_reason": t.exit_reason,
                        "gross_pnl_pct": t.gross_pnl_pct,
                        "net_pnl_pct": t.net_pnl_pct,
                        "stop_pct": t.stop_pct,
                        "trail_act_pct": t.trail_act_pct,
                        "atr_pct_at_entry": t.atr_pct_at_entry,
                        "predicted_p": t.predicted_p,
                    } for t in all_trades]
                    df = pd.DataFrame(rows)
                    df["entry_time"] = pd.to_datetime(df["entry_time"])
                    df["exit_time"] = pd.to_datetime(df["exit_time"])
                    df["date"] = pd.to_datetime(df["date"])
                    df["year"] = df["year"].astype(str)
                    trades_by_label[cfg.label] = df
                else:
                    trades_by_label[cfg.label] = pd.DataFrame(columns=[
                        "year", "date", "symbol", "label", "entry_time",
                        "entry_price", "exit_time", "exit_price",
                        "entry_index", "entry_area", "high_since_entry",
                        "weight", "exit_reason", "gross_pnl_pct", "net_pnl_pct",
                    ])

    # summary.csv (raw runner output)
    pd.DataFrame(summary_rows).to_csv(out_dir / "summary.csv", index=False,
                                       float_format="%.4f")

    if args.no_report:
        print(f"\nCSVs written to {out_dir} (visuals skipped via --no-report).")
        return 0

    # ---- Report stage ----
    print("\n" + "=" * 86)
    print(" Generating report visuals...")
    print("=" * 86)

    # Tidy daily_by_label: ensure year str + date dt.
    for label in list(daily_by_label):
        d = daily_by_label[label]
        if d.empty:
            continue
        d = d.copy()
        d["year"] = d["year"].astype(str)
        d["date"] = pd.to_datetime(d["date"])
        daily_by_label[label] = d

    # 1) per-variant metrics + oos_table.csv
    rows = []
    for label, d in daily_by_label.items():
        rows.extend(_per_variant_metrics(d, label))
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "oos_table.csv", index=False, float_format="%.3f")

    # 2) per-symbol summary
    sym_rows = [_symbol_summary(trades_by_label[label], label)
                for label in trades_by_label]
    sym_summary = pd.concat([s for s in sym_rows if not s.empty],
                             ignore_index=True) if sym_rows else pd.DataFrame()
    if not sym_summary.empty:
        sym_summary.to_csv(out_dir / "symbol_summary.csv", index=False,
                            float_format="%.4f")

    # 3) equity curve (single panel)
    _build_equity_chart(daily_by_label, out_dir / "equity_curves.png")
    print(f"  wrote {out_dir/'equity_curves.png'}")

    # 4) symbol contribution heatmap
    _build_symbol_summary_chart(sym_summary, out_dir / "symbol_summary.png")
    print(f"  wrote {out_dir/'symbol_summary.png'}")

    # 5) best/worst N day signal charts per variant
    needed_years: set[str] = set()
    for d in daily_by_label.values():
        if d.empty:
            continue
        needed_years |= set(d["year"].unique())
    by_year_universes: dict[str, dict[str, pd.DataFrame]] = {}
    for y in needed_years:
        ddir = REPO_ROOT / DATA_DIRS[y]
        if not ddir.exists():
            continue
        print(f"  loading universe for {y} (for day charts)...")
        by_year_universes[y] = _load_universe(ddir, symbols)

    sig_root = out_dir / "signal_charts"
    sig_root.mkdir(exist_ok=True)
    for label in daily_by_label:
        ma_fast, ma_slow = _parse_ma_from_label(label)
        sig_dir = sig_root / label
        sig_dir.mkdir(exist_ok=True)
        for old in sig_dir.glob("*.png"):
            old.unlink()
        d = daily_by_label[label].copy().sort_values("date")
        t = trades_by_label[label]
        if d.empty or t.empty:
            print(f"  {label}: no trades, skipping signal charts")
            continue
        best = d.sort_values("portfolio_return_pct",
                              ascending=False).head(args.n_best)
        worst = d.sort_values("portfolio_return_pct",
                               ascending=True).head(args.n_worst)
        print(f"  {label} (ma {ma_fast}x{ma_slow}): "
              f"{len(best)} best + {len(worst)} worst day charts...")
        for rank, (_, row) in enumerate(best.iterrows(), start=1):
            d_, y_ = row["date"], row["year"]
            if y_ not in by_year_universes:
                continue
            td = t[t["date"] == d_]
            out = sig_dir / f"best_{rank:02d}_{d_.date().isoformat()}.png"
            _build_day_chart(d_, row["portfolio_return_pct"], td,
                             by_year_universes[y_], ma_fast, ma_slow,
                             f"BEST #{rank}  ({label})", out)
        for rank, (_, row) in enumerate(worst.iterrows(), start=1):
            d_, y_ = row["date"], row["year"]
            if y_ not in by_year_universes:
                continue
            td = t[t["date"] == d_]
            out = sig_dir / f"worst_{rank:02d}_{d_.date().isoformat()}.png"
            _build_day_chart(d_, row["portfolio_return_pct"], td,
                             by_year_universes[y_], ma_fast, ma_slow,
                             f"WORST #{rank}  ({label})", out)

    # ---- Final summary ----
    print("\n" + "=" * 100)
    print(" OOS-only metrics (2025 + 2026 YTD)")
    print("=" * 100)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print(f"\nCSVs:           {out_dir/'summary.csv'}")
    print(f"OOS table:      {out_dir/'oos_table.csv'}")
    print(f"Symbol table:   {out_dir/'symbol_summary.csv'}")
    print(f"Equity curve:   {out_dir/'equity_curves.png'}")
    print(f"Symbol viz:     {out_dir/'symbol_summary.png'}")
    print(f"Signal charts:  {sig_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

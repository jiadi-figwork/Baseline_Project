"""xs_ma_area_single.py — per-symbol single-position backtest.

Same entry/exit rules as run_xs_ma_area_v2 but each symbol runs as its own
independent "portfolio": k_max=1, allocation 100%, no cross-sectional
ranking.  Useful for benchmarking which symbols carry edge on their own
vs which only contribute via cross-sectional pairing with the rest.

Output mirrors the multi-variant report — but with symbols as the units:

  results/results_xs_ma_area_v2_single/
    trades_<SYM>.csv                per-symbol trade log
    daily_<SYM>.csv                 per-symbol daily P&L
    summary.csv                     raw runner output (one row per (year, sym))
    per_symbol_table.csv            (symbol × split) compound / sharpe / max_dd
    equity_curves.png               one line per symbol
    per_symbol_summary.png          bar chart of per-symbol compound returns
    signal_charts/<SYM>/best_NN_*.png   5 best days for that symbol
    signal_charts/<SYM>/worst_NN_*.png  5 worst days

Quick start:
    python3 xs_ma_area_single.py --config config_xs_ma_area_v2.yaml

Each symbol is treated as its own backtest with 100% capital.  When
flat the strategy waits for fresh_edge; when in a position the same
hard-stop / trail-activation / give-back / cross-down / EOD logic
applies.

Note that overall equity is not "stacking" across symbols — each is
its own $1→$X track.  If you want a portfolio P&L assuming you split
your capital evenly across N symbols and ran each, the equity curves
average naively (since all are gross of fees on the same $1 base).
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
from matplotlib.dates import DateFormatter

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from run_xs_ma_area_v2 import (  # noqa: E402
    XSAreaConfig,
    _run_one_year,
    _write_trades,
    _write_daily,
    _summarize,
    _load_config_file,
    _coerce_ma_pairs,
    _parse_ma_pair,
    _load_proba_lookup,
    ALLOCATION_FRACTION, K_MAX, HARD_STOP_PCT, TRAIL_ACTIVATION_PCT,
)
from run_dynamic_intraday import (  # noqa: E402
    DATA_DIRS, DEFAULT_COMMISSION_PCT, STOCKS_50_BY_ADV,
    _load_universe, _slice_rth, TRADING_DAYS_PER_YEAR,
)
from compare_xs_ma_area_v2 import _build_day_chart  # noqa: E402


# ---------------------------------------------------------------------------
# Per-symbol metrics
# ---------------------------------------------------------------------------
def _per_symbol_metrics(daily: pd.DataFrame, label: str,
                         years_of_interest: tuple[set[str], ...]) -> list[dict]:
    rows = []
    splits = (("2023", {"2023"}), ("2024", {"2024"}),
               ("2025", {"2025"}), ("2026", {"2026"}),
               ("ALL", {"2023", "2024", "2025", "2026"}))
    for split, ys in splits:
        sub = daily[daily.year.isin(ys)]
        if sub.empty:
            continue
        rets = sub.portfolio_return_pct.astype(float) / 100.0
        cmp_pct = ((1 + rets).prod() - 1) * 100
        std_daily = rets.std()
        ann_vol_pct = std_daily * np.sqrt(TRADING_DAYS_PER_YEAR) * 100
        sharpe = (rets.mean() / std_daily * np.sqrt(TRADING_DAYS_PER_YEAR)
                  if std_daily > 0 else float("nan"))
        cum = (1 + rets).cumprod()
        peak = cum.cummax()
        max_dd = ((cum / peak) - 1).min() * 100
        rows.append({
            "symbol": label, "split": split,
            "days": len(sub),
            "trades": int(sub.trades_today.sum()),
            "compound_pct": cmp_pct,
            "avg_daily_pct": rets.mean() * 100,
            "std_daily_pct": std_daily * 100,
            "vol_pct": ann_vol_pct,           # annualized: std_daily * sqrt(252) * 100
            "sharpe": sharpe,
            "win_days_pct": (rets > 0).mean() * 100,
            "max_dd_pct": max_dd,
            "best_day_pct": rets.max() * 100,
            "worst_day_pct": rets.min() * 100,
        })
    return rows


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def _plot_equity_curves(daily_by_sym: dict[str, pd.DataFrame],
                          out_path: Path) -> None:
    if not daily_by_sym:
        return
    fig, ax = plt.subplots(figsize=(12, 7))
    cmap = plt.colormaps.get_cmap("tab20")
    syms = sorted(daily_by_sym)
    for i, sym in enumerate(syms):
        d = daily_by_sym[sym].copy()
        if d.empty:
            continue
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values("date")
        rets = d.portfolio_return_pct.astype(float) / 100.0
        eq = (1.0 + rets).cumprod()
        ax.plot(d["date"], eq, color=cmap(i % 20), label=sym,
                 linewidth=1.2, alpha=0.85)
    for ystart in ("2024-01-01", "2025-01-01", "2026-01-01"):
        ax.axvline(pd.Timestamp(ystart), color="#444", linewidth=0.5,
                    linestyle=":", alpha=0.6)
    ax.axhline(1.0, color="#888", linewidth=0.5)
    ax.set_title("XS MA-area v2 — per-symbol equity ($1 → $X), single-position mode",
                  fontsize=12)
    ax.set_ylabel("Cumulative equity")
    ax.legend(fontsize=8, loc="best", ncols=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _plot_per_symbol_summary(table: pd.DataFrame, out_path: Path) -> None:
    if table.empty:
        return
    pv = (table[table.split == "ALL"]
            .set_index("symbol")["compound_pct"]
            .sort_values(ascending=True))
    pv25 = (table[table.split == "2025"]
              .set_index("symbol")["compound_pct"].reindex(pv.index))
    pv26 = (table[table.split == "2026"]
              .set_index("symbol")["compound_pct"].reindex(pv.index))
    pv23 = (table[table.split == "2023"]
              .set_index("symbol")["compound_pct"].reindex(pv.index))
    pv24 = (table[table.split == "2024"]
              .set_index("symbol")["compound_pct"].reindex(pv.index))

    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, 0.4 * len(pv))),
                              gridspec_kw={"width_ratios": [1, 2.2]})
    # left: combined ALL bar
    colors = ["#2ca02c" if v >= 0 else "#c0392b" for v in pv.values]
    axes[0].barh(range(len(pv)), pv.values, color=colors, edgecolor="black",
                  linewidth=0.4)
    axes[0].set_yticks(range(len(pv)))
    axes[0].set_yticklabels(pv.index, fontsize=8)
    axes[0].axvline(0, color="#444", linewidth=0.5)
    axes[0].set_title("Combined 4-year compound %", fontsize=10)
    axes[0].grid(True, alpha=0.3, axis="x")
    for i, v in enumerate(pv.values):
        axes[0].text(v, i, f" {v:+.1f}", va="center",
                      ha="left" if v >= 0 else "right", fontsize=7)

    # right: per-year bars
    n = len(pv)
    width = 0.20
    x = np.arange(n)
    for j, (yr, vals, c) in enumerate([
            ("2023", pv23, "#1f77b4"),
            ("2024", pv24, "#ff7f0e"),
            ("2025", pv25, "#2ca02c"),
            ("2026", pv26, "#d62728")]):
        axes[1].barh(x + (j - 1.5) * width, vals.fillna(0).values, width,
                      color=c, edgecolor="black", linewidth=0.3, label=yr)
    axes[1].set_yticks(range(n))
    axes[1].set_yticklabels([])
    axes[1].axvline(0, color="#444", linewidth=0.5)
    axes[1].set_title("Per-year compound %", fontsize=10)
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(True, alpha=0.3, axis="x")

    fig.suptitle("Per-symbol single-position backtest summary", fontsize=12,
                  y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    pre_args, _ = pre.parse_known_args()
    raw_cfg = _load_config_file(pre_args.config)
    data_cfg   = (raw_cfg.get("data") or {})
    sweep_cfg  = (raw_cfg.get("sweep") or {})
    strat_cfg  = (raw_cfg.get("strategy") or {})
    report_cfg = (raw_cfg.get("report") or {})

    def_years    = data_cfg.get("years", ["2023","2024","2025","2026"])
    def_symbols  = data_cfg.get("symbols", None)
    def_commission = data_cfg.get("commission_pct", DEFAULT_COMMISSION_PCT)
    def_outdir   = data_cfg.get("out_dir", "results/results_xs_ma_area_v2_single")
    if def_outdir == "results/results_xs_ma_area_v2":
        # Avoid clobbering the cross-sectional results dir.
        def_outdir = "results/results_xs_ma_area_v2_single"
    def_ma_pairs = _coerce_ma_pairs(sweep_cfg.get("ma_pairs", [[9,21]]))
    def_idx      = list(sweep_cfg.get("idx_thresholds", [0.20]))
    def_area     = list(sweep_cfg.get("area_thresholds", [2.0]))
    def_nbest    = report_cfg.get("n_best_days", 5)
    def_nworst   = report_cfg.get("n_worst_days", 5)

    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=pre_args.config)
    p.add_argument("--symbols", nargs="+", default=def_symbols)
    p.add_argument("--all-stocks", action="store_true",
                   help="Override config + --symbols and use the full "
                         "STOCKS_50_BY_ADV universe (50 large-cap names).")
    p.add_argument("--years", nargs="+", default=def_years,
                   choices=list(DATA_DIRS.keys()))
    p.add_argument("--idx-thresholds", nargs="+", type=float, default=def_idx)
    p.add_argument("--area-thresholds", nargs="+", type=float, default=def_area)
    p.add_argument("--ma-pairs", nargs="+", type=_parse_ma_pair,
                   default=def_ma_pairs)
    p.add_argument("--commission-pct", type=float, default=def_commission)
    p.add_argument("--out-dir", default=def_outdir)
    # Strategy params (exit sizing in particular).
    p.add_argument("--hard-stop-pct", type=float,
                   default=strat_cfg.get("hard_stop_pct", HARD_STOP_PCT))
    p.add_argument("--trail-activation-pct", type=float,
                   default=strat_cfg.get("trail_activation_pct", TRAIL_ACTIVATION_PCT))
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
    p.add_argument("--warmup-minutes", type=int,
                   default=strat_cfg.get("warmup_minutes", 30))
    p.add_argument("--exit-minute-of-day", type=int,
                   default=strat_cfg.get("exit_minute_of_day", 15*60+55))
    # Chop suppression knobs.
    p.add_argument("--entry-confirmation-bars", type=int,
                   default=strat_cfg.get("entry_confirmation_bars", 2))
    p.add_argument("--symbol-cooldown-min", type=int,
                   default=strat_cfg.get("symbol_cooldown_min", 30))
    p.add_argument("--max-stops-per-symbol-per-day", type=int,
                   default=strat_cfg.get("max_stops_per_symbol_per_day", 2))
    p.add_argument("--proba-threshold", type=float,
                   default=strat_cfg.get("proba_threshold", 0.0))
    p.add_argument("--proba-table-dir",
                   default=strat_cfg.get("proba_table_dir",
                                            "results/proba_lookup_50"))
    p.add_argument("--n-best", type=int, default=def_nbest)
    p.add_argument("--n-worst", type=int, default=def_nworst)
    p.add_argument("--no-report", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.all_stocks:
        symbols = list(STOCKS_50_BY_ADV)
    else:
        symbols = args.symbols or list(STOCKS_50_BY_ADV)

    # First (and only) MA pair / threshold combo from config — single-symbol
    # mode runs one parameter set across all symbols.
    ma_fast, ma_slow = args.ma_pairs[0]
    idx_th  = args.idx_thresholds[0]
    area_th = args.area_thresholds[0]

    print("=" * 86)
    print(f" XS MA-area v2 — SINGLE-SYMBOL MODE")
    print(f" symbols={len(symbols)}  years={args.years}")
    print(f" ma={ma_fast}x{ma_slow}  idx>{idx_th}%  area>{area_th}%·bars")
    if args.exit_sizing_mode == "atr":
        print(f" exit=ATR  stop_mult={args.stop_atr_mult}  trail_mult={args.trail_activation_atr_mult}")
    else:
        print(f" exit=FIXED  hard_stop={args.hard_stop_pct}%  trail_act={args.trail_activation_pct}%")
    print(f" allocation: K=1 (single position), weight=1.00 (100% capital)")
    print(f" out_dir={out_dir}")
    if args.proba_threshold and args.proba_threshold > 0:
        print(f" proba gate: ON  threshold={args.proba_threshold}  "
              f"table={args.proba_table_dir}")
    print("=" * 86)

    # Load probability lookup once if the gate is enabled.
    proba_table, proba_edges = ({}, {})
    if args.proba_threshold and args.proba_threshold > 0:
        proba_table, proba_edges = _load_proba_lookup(args.proba_table_dir)
        if not proba_table:
            raise SystemExit(
                f"--proba-threshold={args.proba_threshold} requires a proba "
                f"lookup at {args.proba_table_dir} (proba_table.csv + "
                f"bin_edges.json).  Run proba_lookup.py first.")
        print(f"  loaded probability table: {len(proba_table):,} buckets")

    summary_rows: list[dict[str, Any]] = []
    daily_by_sym: dict[str, pd.DataFrame] = {}
    trades_by_sym: dict[str, pd.DataFrame] = {}

    for sym in symbols:
        # Per-symbol config: K=1, slot mode with weight 1.00, only this sym.
        cfg = XSAreaConfig(
            label=sym,
            idx_threshold=idx_th, area_threshold=area_th,
            ma_fast=ma_fast, ma_slow=ma_slow,
            exit_minute_of_day=args.exit_minute_of_day,
            warmup_minutes=args.warmup_minutes,
            allocation_fraction=1.0,           # used only in cash_fraction mode
            k_max=1,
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
            allocation_mode="slot",
            slot_weights=(1.0,),
            entry_confirmation_bars=args.entry_confirmation_bars,
            symbol_cooldown_min=args.symbol_cooldown_min,
            max_stops_per_symbol_per_day=args.max_stops_per_symbol_per_day,
            proba_threshold=args.proba_threshold,
            proba_table=proba_table,
            proba_edges=proba_edges,
        )
        print(f"\n--- {sym} ---")
        trades_by_year: dict[str, list] = {}
        daily_by_year: dict[str, list] = {}
        all_trades: list = []
        all_daily: list[dict] = []
        for y in args.years:
            t, d = _run_one_year(y, [sym], cfg, args.commission_pct)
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
        _write_trades(out_dir / f"trades_{sym}.csv", all_trades)
        _write_daily(out_dir / f"daily_{sym}.csv", all_daily)
        summary_rows.extend(_summarize(sym, trades_by_year, daily_by_year, cfg))

        d_df = pd.DataFrame(all_daily)
        if not d_df.empty:
            d_df["year"] = d_df["year"].astype(str)
            d_df["date"] = pd.to_datetime(d_df["date"])
        daily_by_sym[sym] = d_df

        if all_trades:
            rows = [{
                "year": t.year, "date": pd.to_datetime(t.date),
                "symbol": t.symbol, "label": t.label,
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
            } for t in all_trades]
            tdf = pd.DataFrame(rows)
            tdf["year"] = tdf["year"].astype(str)
        else:
            tdf = pd.DataFrame()
        trades_by_sym[sym] = tdf

    pd.DataFrame(summary_rows).to_csv(out_dir / "summary.csv",
                                       index=False, float_format="%.4f")

    if args.no_report:
        print(f"\nCSVs in {out_dir} (visuals skipped via --no-report).")
        return 0

    # ---- Per-symbol metrics table ----
    metrics_rows: list[dict] = []
    for sym, d in daily_by_sym.items():
        if d.empty:
            continue
        metrics_rows.extend(_per_symbol_metrics(d, sym,
                                                 ({"2023"},{"2024"},
                                                  {"2025"},{"2026"})))
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(out_dir / "per_symbol_table.csv",
                       index=False, float_format="%.3f")

    # ---- Visuals ----
    print("\n" + "=" * 86)
    print(" Generating per-symbol report visuals...")
    print("=" * 86)
    _plot_equity_curves(daily_by_sym, out_dir / "equity_curves.png")
    print(f"  wrote {out_dir/'equity_curves.png'}")
    _plot_per_symbol_summary(metrics_df, out_dir / "per_symbol_summary.png")
    print(f"  wrote {out_dir/'per_symbol_summary.png'}")

    # ---- Best/worst day signal charts ----
    needed_years: set[str] = set()
    for d in daily_by_sym.values():
        if not d.empty:
            needed_years |= set(d["year"].unique())
    by_year_uni: dict[str, dict[str, pd.DataFrame]] = {}
    for y in needed_years:
        ddir = REPO / DATA_DIRS[y]
        if not ddir.exists():
            continue
        by_year_uni[y] = _load_universe(ddir, symbols)

    sig_root = out_dir / "signal_charts"
    sig_root.mkdir(exist_ok=True)
    for sym in symbols:
        d = daily_by_sym.get(sym)
        t = trades_by_sym.get(sym)
        if d is None or d.empty or t is None or t.empty:
            continue
        sig_dir = sig_root / sym
        sig_dir.mkdir(exist_ok=True)
        for old in sig_dir.glob("*.png"):
            old.unlink()
        d_sorted = d.sort_values("date")
        best = d_sorted.sort_values("portfolio_return_pct",
                                      ascending=False).head(args.n_best)
        worst = d_sorted.sort_values("portfolio_return_pct",
                                       ascending=True).head(args.n_worst)
        print(f"  {sym}: {len(best)} best + {len(worst)} worst day charts")
        for rank, (_, row) in enumerate(best.iterrows(), start=1):
            d_, y_ = row["date"], row["year"]
            if y_ not in by_year_uni:
                continue
            td = t[t["date"] == d_]
            out = sig_dir / f"best_{rank:02d}_{d_.date().isoformat()}.png"
            _build_day_chart(d_, row["portfolio_return_pct"], td,
                              by_year_uni[y_], ma_fast, ma_slow,
                              f"BEST #{rank}  ({sym})", out)
        for rank, (_, row) in enumerate(worst.iterrows(), start=1):
            d_, y_ = row["date"], row["year"]
            if y_ not in by_year_uni:
                continue
            td = t[t["date"] == d_]
            out = sig_dir / f"worst_{rank:02d}_{d_.date().isoformat()}.png"
            _build_day_chart(d_, row["portfolio_return_pct"], td,
                              by_year_uni[y_], ma_fast, ma_slow,
                              f"WORST #{rank}  ({sym})", out)

    # ---- Per-year consistency: pos_years and yearly_std ----
    yearly_pivot = (metrics_df[metrics_df.split.isin(["2023","2024","2025","2026"])]
                    .pivot(index="symbol", columns="split", values="compound_pct")
                    .fillna(0.0))
    pos_years = (yearly_pivot > 0).sum(axis=1).rename("pos_years")
    yearly_std = yearly_pivot.std(axis=1).rename("yearly_std")
    consistency = pd.concat([pos_years, yearly_std], axis=1).reset_index()

    pv_all = metrics_df[metrics_df.split == "ALL"].merge(consistency, on="symbol")
    # Persist the new columns into the on-disk per_symbol_table.csv too.
    enriched = metrics_df.merge(consistency, on="symbol", how="left")
    enriched.to_csv(out_dir / "per_symbol_table.csv",
                     index=False, float_format="%.3f")

    # ---- Console summary ----
    print("\n" + "=" * 110)
    print(" Per-symbol single-position 4-year summary (sorted by pos_years desc, then compound)")
    print("=" * 110)
    pv = pv_all.sort_values(["pos_years", "compound_pct"], ascending=[False, False])
    print(pv[["symbol","pos_years","yearly_std","days","trades",
              "compound_pct","sharpe","vol_pct",
              "max_dd_pct","win_days_pct","best_day_pct","worst_day_pct"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print(f"\nCSVs:                {out_dir/'summary.csv'}")
    print(f"Per-symbol metrics:   {out_dir/'per_symbol_table.csv'}")
    print(f"Equity curves:        {out_dir/'equity_curves.png'}")
    print(f"Per-symbol summary:   {out_dir/'per_symbol_summary.png'}")
    print(f"Signal charts:        {sig_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

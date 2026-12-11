"""compare_xs_ma_cross.py — IS/OOS comparison + best/worst-day signal charts.

Reads outputs of run_xs_ma_cross.py and produces:

  is_oos_table.csv  — per-variant IS vs OOS metrics (compound, sharpe, etc.)
  report.png        — 4-panel comparison
        A: equity curves of all variants + ORB-20 baseline
        B: IS vs OOS compound bar chart
        C: exit-reason composition per variant
        D: trade count vs avg-trade-pct (variant scatter)
  signal_charts/    — for the BEST variant (by OOS compound):
        best_NN_YYYY-MM-DD.png  (15 best portfolio-return days)
        worst_NN_YYYY-MM-DD.png (15 worst portfolio-return days)

Each signal chart shows up to 9 symbols (the largest contributors to the
day's P&L) with intraday close curve, EMA(9) and EMA(21) overlay, and
entry/exit markers (▲ entry green, ▼ exit colored by trade P&L).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from run_dynamic_intraday import (  # noqa: E402
    DATA_DIRS, _load_universe, _slice_rth, STOCKS_50_BY_ADV,
)

DEFAULT_DIR = REPO_ROOT / "results/results_xs_ma_cross"
ORB_BASELINE = REPO_ROOT / "results/results_orb_tuning/daily_vc_orb20.csv"

IS_YEARS = {"2023", "2024"}
OOS_YEARS = {"2025", "2026"}


# ---------------------------------------------------------------------------
# Loading & metrics
# ---------------------------------------------------------------------------
def _list_variants(dir_: Path) -> list[str]:
    return sorted([p.stem.replace("daily_", "")
                   for p in dir_.glob("daily_*.csv")])


def _load_daily(dir_: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(dir_ / f"daily_{label}.csv")
    df["year"] = df["year"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    return df


def _load_trades(dir_: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(dir_ / f"trades_{label}.csv")
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["exit_time"] = pd.to_datetime(df["exit_time"])
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["year"].astype(str)
    return df


def _is_oos_metrics(daily: pd.DataFrame, label: str) -> list[dict]:
    rows = []
    for split, years in (("IS", IS_YEARS), ("OOS", OOS_YEARS), ("ALL", IS_YEARS | OOS_YEARS)):
        sub = daily[daily["year"].isin(years)]
        if sub.empty:
            continue
        rets = sub["portfolio_return_pct"].astype(float) / 100.0
        cmp_pct = ((1.0 + rets).prod() - 1.0) * 100.0
        sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else np.nan
        cum = (1.0 + rets).cumprod()
        peak = cum.cummax()
        max_dd = (cum / peak - 1.0).min() * 100.0
        rows.append({
            "label": label,
            "split": split,
            "days": len(sub),
            "compound_pct": cmp_pct,
            "avg_daily_pct": rets.mean() * 100.0,
            "std_daily_pct": rets.std() * 100.0,
            "sharpe": sharpe,
            "win_days_pct": (rets > 0).mean() * 100.0,
            "max_dd_pct": max_dd,
            "best_day_pct": rets.max() * 100.0,
            "worst_day_pct": rets.min() * 100.0,
        })
    return rows


# ---------------------------------------------------------------------------
# Overall report (4 panels)
# ---------------------------------------------------------------------------
def _equity_curve(daily: pd.DataFrame) -> pd.Series:
    d = daily.sort_values("date")
    return (1.0 + d["portfolio_return_pct"].astype(float) / 100.0).cumprod()


def _build_overall_report(dir_: Path, all_daily: dict[str, pd.DataFrame],
                           all_trades: dict[str, pd.DataFrame],
                           summary: pd.DataFrame, out_path: Path) -> None:
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    cmap = plt.colormaps.get_cmap("tab10")
    colors = {label: cmap(i % 10) for i, label in enumerate(sorted(all_daily))}

    # ---- A: equity curves ----
    for label, d in all_daily.items():
        d2 = d.sort_values("date").reset_index(drop=True)
        eq = _equity_curve(d2)
        ax_a.plot(d2["date"], eq, color=colors[label], label=label,
                  linewidth=1.1, alpha=0.9)
    if ORB_BASELINE.exists():
        orb = pd.read_csv(ORB_BASELINE)
        orb["date"] = pd.to_datetime(orb["date"])
        eq = (1.0 + orb["portfolio_return_pct"].astype(float) / 100.0).cumprod()
        ax_a.plot(orb["date"], eq, color="#222", linestyle="--",
                  label="ORB-20 baseline", linewidth=1.0, alpha=0.7)
    ax_a.axvline(pd.Timestamp("2025-01-01"), color="#444",
                 linewidth=0.6, linestyle=":")
    ax_a.axhline(1.0, color="#888", linewidth=0.5)
    ax_a.set_title("Equity curves ($1 → $X)", fontsize=11)
    ax_a.set_ylabel("Cumulative equity")
    ax_a.legend(fontsize=7, loc="upper left", ncols=2)
    ax_a.grid(True, alpha=0.3)

    # ---- B: IS vs OOS compound ----
    pivot = summary[summary["split"].isin(["IS", "OOS"])].pivot(
        index="label", columns="split", values="compound_pct").fillna(0.0)
    pivot = pivot.sort_values("OOS", ascending=False) if "OOS" in pivot else pivot
    x = np.arange(len(pivot))
    width = 0.38
    if "IS" in pivot.columns:
        ax_b.bar(x - width/2, pivot["IS"], width, color="#76b8e8",
                 edgecolor="#1f4e8c", label="IS (2023-2024)")
    if "OOS" in pivot.columns:
        ax_b.bar(x + width/2, pivot["OOS"], width, color="#e8a576",
                 edgecolor="#a3551b", label="OOS (2025-2026)")
    ax_b.axhline(0, color="#444", linewidth=0.5)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(pivot.index, rotation=30, ha="right", fontsize=7)
    ax_b.set_ylabel("Compound return (%)")
    ax_b.set_title("IS vs OOS compound (sorted by OOS)")
    for i, lbl in enumerate(pivot.index):
        is_v = pivot.loc[lbl, "IS"] if "IS" in pivot.columns else 0
        oos_v = pivot.loc[lbl, "OOS"] if "OOS" in pivot.columns else 0
        ax_b.text(i - width/2, is_v, f"{is_v:+.1f}", ha="center",
                  va="bottom" if is_v >= 0 else "top", fontsize=6)
        ax_b.text(i + width/2, oos_v, f"{oos_v:+.1f}", ha="center",
                  va="bottom" if oos_v >= 0 else "top", fontsize=6)
    ax_b.legend(fontsize=8)
    ax_b.grid(True, alpha=0.3, axis="y")

    # ---- C: exit-reason composition ----
    rows = []
    for label, t in all_trades.items():
        if t.empty:
            continue
        comp = t["exit_reason"].value_counts(normalize=True) * 100
        for reason, pct in comp.items():
            rows.append({"label": label, "exit_reason": reason, "pct": pct})
    if rows:
        cdf = pd.DataFrame(rows)
        pivot_c = cdf.pivot(index="label", columns="exit_reason",
                            values="pct").fillna(0.0)
        # Stacked bar
        bot = np.zeros(len(pivot_c))
        reason_colors = {"index_below_entry": "#1f77b4",
                         "index_decay": "#9467bd",
                         "cross_down": "#ff7f0e",
                         "stop": "#c0392b",
                         "time_cutoff": "#2ca02c",
                         "session_end": "#777"}
        for reason in pivot_c.columns:
            ax_c.bar(pivot_c.index, pivot_c[reason], bottom=bot, label=reason,
                     color=reason_colors.get(reason, "#888"),
                     edgecolor="white", linewidth=0.5)
            bot += pivot_c[reason].values
        ax_c.set_ylabel("% of trades")
        ax_c.set_title("Exit-reason composition by variant")
        ax_c.tick_params(axis="x", labelrotation=30, labelsize=7)
        ax_c.legend(fontsize=7, loc="upper right")
        ax_c.grid(True, alpha=0.3, axis="y")

    # ---- D: trade count vs avg trade pct ----
    overall = summary[summary["split"] == "ALL"]
    for _, r in overall.iterrows():
        # need trade count
        n = len(all_trades[r["label"]])
        avg = r.get("avg_daily_pct", 0)  # fallback
        ax_d.scatter(n, r["compound_pct"], color=colors[r["label"]],
                     s=80, alpha=0.85, edgecolors="black", linewidths=0.5)
        ax_d.text(n, r["compound_pct"], f"  {r['label']}", fontsize=7,
                  va="center")
    ax_d.set_xlabel("Total trades (4 years)")
    ax_d.set_ylabel("Compound return % (4 years)")
    ax_d.set_title("Trade count vs total compound — variant trade-off")
    ax_d.axhline(0, color="#444", linewidth=0.5)
    ax_d.grid(True, alpha=0.3)

    fig.suptitle("XS MA-cross momentum — variant comparison "
                 "(stocks50, K=10, weight by index)", fontsize=13, y=0.995)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-day signal chart
# ---------------------------------------------------------------------------
def _build_day_chart(date: pd.Timestamp, year: str, port_ret: float,
                     trades_today: pd.DataFrame, universe: dict[str, pd.DataFrame],
                     ma_fast: int, ma_slow: int,
                     rank_label: str, out_path: Path) -> None:
    """Render a day's intraday charts with entry/exit markers."""
    if trades_today.empty:
        return
    # Per-symbol contribution to portfolio P&L
    contrib = trades_today.groupby("symbol").apply(
        lambda g: (g["weight"] * g["net_pnl_pct"]).sum()
    ).sort_values(key=lambda s: s.abs(), ascending=False)
    top_syms = contrib.head(9).index.tolist()
    n = len(top_syms)
    if n == 0:
        return
    # Lay out grid
    n_cols = 3 if n > 1 else 1
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(4.5 * n_cols, 2.7 * n_rows),
                              squeeze=False)

    for idx, sym in enumerate(top_syms):
        r, c = idx // n_cols, idx % n_cols
        ax = axes[r][c]
        if sym not in universe:
            ax.set_visible(False)
            continue
        rth = _slice_rth(universe[sym], date)
        if rth.empty:
            ax.set_visible(False)
            continue
        close = rth["Close"].astype(float)
        ema_f = close.ewm(span=ma_fast, adjust=False).mean()
        ema_s = close.ewm(span=ma_slow, adjust=False).mean()
        ax.plot(close.index, close.values, color="#222", linewidth=0.8,
                label="close")
        ax.plot(ema_f.index, ema_f.values, color="#1f77b4", linewidth=0.8,
                linestyle="--", alpha=0.7, label=f"EMA{ma_fast}")
        ax.plot(ema_s.index, ema_s.values, color="#ff7f0e", linewidth=0.8,
                linestyle="--", alpha=0.7, label=f"EMA{ma_slow}")
        # Markers for this symbol's trades
        sym_trades = trades_today[trades_today["symbol"] == sym]
        sym_pnl = (sym_trades["weight"] * sym_trades["net_pnl_pct"]).sum()
        for _, t in sym_trades.iterrows():
            ax.plot(t["entry_time"], t["entry_price"], marker="^",
                    color="#2ca02c", markersize=8, markeredgecolor="black",
                    markeredgewidth=0.5, zorder=5)
            exit_color = "#2ca02c" if t["net_pnl_pct"] > 0 else "#c0392b"
            ax.plot(t["exit_time"], t["exit_price"], marker="v",
                    color=exit_color, markersize=8, markeredgecolor="black",
                    markeredgewidth=0.5, zorder=5)
        ax.set_title(f"{sym}  contrib={sym_pnl:+.3f}%  n={len(sym_trades)}",
                     fontsize=9)
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.xaxis.set_major_formatter(DateFormatter("%H:%M"))
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=6, loc="upper left")

    # Hide unused axes
    for idx in range(n, n_rows * n_cols):
        r, c = idx // n_cols, idx % n_cols
        axes[r][c].set_visible(False)

    fig.suptitle(f"{rank_label}  ·  {date.date().isoformat()}  ·  "
                 f"day return = {port_ret:+.3f}%  ·  {len(trades_today)} trades  ·  "
                 f"{len(contrib)} symbols traded",
                 fontsize=11, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--in-dir", default=str(DEFAULT_DIR),
                   help="Folder containing run_xs_ma_cross outputs")
    p.add_argument("--n-best", type=int, default=15,
                   help="Number of best days to chart (default 15)")
    p.add_argument("--n-worst", type=int, default=15,
                   help="Number of worst days to chart (default 15)")
    p.add_argument("--top-symbols", type=int, default=9,
                   help="Top N contributing symbols per day chart (default 9)")
    args = p.parse_args()

    in_dir = Path(args.in_dir)
    if not in_dir.exists():
        print(f"ERROR: {in_dir} does not exist")
        return 1

    variants = _list_variants(in_dir)
    if not variants:
        print(f"ERROR: no daily_*.csv found in {in_dir}")
        return 1
    print(f"Variants found: {variants}")

    all_daily: dict[str, pd.DataFrame] = {}
    all_trades: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict] = []
    for label in variants:
        all_daily[label] = _load_daily(in_dir, label)
        all_trades[label] = _load_trades(in_dir, label)
        summary_rows.extend(_is_oos_metrics(all_daily[label], label))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(in_dir / "is_oos_table.csv", index=False, float_format="%.3f")

    # Build overall report
    _build_overall_report(in_dir, all_daily, all_trades, summary,
                          in_dir / "report.png")

    # Pick winner = best OOS compound
    oos = summary[summary["split"] == "OOS"]
    winner = oos.sort_values("compound_pct", ascending=False).iloc[0]["label"] \
        if not oos.empty else variants[0]
    print(f"\nBest OOS variant: {winner}")
    print("-" * 80)
    print(summary[summary["label"] == winner].to_string(index=False,
                                                          float_format=lambda v: f"{v:.3f}"))

    # Best/worst days for winner — chart with markers
    daily = all_daily[winner].copy().sort_values("date")
    trades = all_trades[winner]
    sig_dir = in_dir / "signal_charts"
    sig_dir.mkdir(exist_ok=True)
    # Clear stale charts
    for old in sig_dir.glob("*.png"):
        old.unlink()

    best = daily.sort_values("portfolio_return_pct", ascending=False).head(args.n_best)
    worst = daily.sort_values("portfolio_return_pct", ascending=True).head(args.n_worst)

    print(f"\nGenerating {args.n_best} best + {args.n_worst} worst day charts...")
    # We need to re-load minute bars per year to render the charts.
    by_year_universes: dict[str, dict[str, pd.DataFrame]] = {}
    needed_years = set(best["year"]) | set(worst["year"])
    for y in needed_years:
        ddir = REPO_ROOT / DATA_DIRS[y]
        if not ddir.exists():
            continue
        by_year_universes[y] = _load_universe(ddir, STOCKS_50_BY_ADV)

    for rank, (_, row) in enumerate(best.iterrows(), start=1):
        date = row["date"]
        year = row["year"]
        port_ret = row["portfolio_return_pct"]
        if year not in by_year_universes:
            continue
        td = trades[trades["date"] == date]
        out = sig_dir / f"best_{rank:02d}_{date.date().isoformat()}.png"
        _build_day_chart(date, year, port_ret, td, by_year_universes[year],
                         9, 21, f"BEST #{rank}  ({winner})", out)
    for rank, (_, row) in enumerate(worst.iterrows(), start=1):
        date = row["date"]
        year = row["year"]
        port_ret = row["portfolio_return_pct"]
        if year not in by_year_universes:
            continue
        td = trades[trades["date"] == date]
        out = sig_dir / f"worst_{rank:02d}_{date.date().isoformat()}.png"
        _build_day_chart(date, year, port_ret, td, by_year_universes[year],
                         9, 21, f"WORST #{rank}  ({winner})", out)

    print("\nFull summary:")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nIS/OOS table: {in_dir / 'is_oos_table.csv'}")
    print(f"Overall report: {in_dir / 'report.png'}")
    print(f"Signal charts: {sig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

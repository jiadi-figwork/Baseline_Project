"""compare_xs_ma_area_v2.py — Reports for XS MA-area strategy v2.

Adapted from compare_xs_ma_area.py to handle v2 schema:
  - no `slot` column on trades
  - exit reasons are now: hard_stop, give_back, cross_down, time_cutoff,
    session_end (no more stop_no_progress)
  - MA periods may differ across variants; we parse them from the label

Reads outputs of run_xs_ma_area_v2.py and produces:

  oos_table.csv            — per-variant 2025/2026/combined metrics
  symbol_summary.csv       — per-(variant, symbol) trade count, compound, win rate
  report.png               — 4-panel overall report
        A: equity curves of all variants
        B: 2025 vs 2026 compound bar chart
        C: exit-reason composition per variant (stacked bar)
        D: trade count vs total compound scatter
  symbol_summary.png       — symbol contribution heatmap across variants
                             (rows = symbols, cols = variants, color = contrib%)
  signal_charts/<variant>/best_NN_YYYY-MM-DD.png  (5 best days)
  signal_charts/<variant>/worst_NN_YYYY-MM-DD.png (5 worst days)

Each signal chart shows up to 9 contributing symbols (largest |contribution|),
each with intraday close + EMA(fast)/EMA(slow) overlay + entry/exit markers.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from run_dynamic_intraday import (  # noqa: E402
    DATA_DIRS, _load_universe, _slice_rth, STOCKS_50_BY_ADV,
)

DEFAULT_DIR = REPO_ROOT / "results/results_xs_ma_area_v2"

# Exit-reason ordering / colours (v2 reasons)
EXIT_ORDER = ["hard_stop", "give_back", "cross_down", "time_cutoff", "session_end"]
EXIT_COLORS = {
    "hard_stop":   "#c0392b",
    "give_back":   "#9467bd",
    "cross_down":  "#1f77b4",
    "time_cutoff": "#2ca02c",
    "session_end": "#777777",
}

LABEL_RE = re.compile(r"xs_ma(\d+)x(\d+)_idx(\d+)_area(\d+)")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _list_variants(dir_: Path) -> list[str]:
    return sorted([p.stem.replace("daily_", "")
                   for p in dir_.glob("daily_*.csv")])


def _parse_ma_from_label(label: str) -> tuple[int, int]:
    m = LABEL_RE.match(label)
    if not m:
        return 9, 21  # fallback
    return int(m.group(1)), int(m.group(2))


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


def _per_variant_metrics(daily: pd.DataFrame, label: str) -> list[dict]:
    rows = []
    for split, years in (("2025", {"2025"}), ("2026", {"2026"}),
                         ("ALL", {"2025", "2026"})):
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


def _symbol_summary(trades: pd.DataFrame, label: str) -> pd.DataFrame:
    """Aggregate per-symbol stats from a variant's trades dataframe."""
    if trades.empty:
        return pd.DataFrame()
    agg = trades.groupby("symbol", group_keys=False).apply(
        lambda g: pd.Series({
            "trades": len(g),
            "win_trades": int((g["net_pnl_pct"] > 0).sum()),
            "win_rate_pct": float((g["net_pnl_pct"] > 0).mean() * 100.0),
            # Total weighted contribution to portfolio (sum of weight*net_pnl)
            "total_contrib_pct": float((g["weight"] * g["net_pnl_pct"]).sum()),
            "avg_trade_pct": float(g["net_pnl_pct"].mean()),
            "best_trade_pct": float(g["net_pnl_pct"].max()),
            "worst_trade_pct": float(g["net_pnl_pct"].min()),
            "avg_weight": float(g["weight"].mean()),
        })).reset_index()
    agg.insert(0, "label", label)
    agg = agg.sort_values("total_contrib_pct", ascending=False)
    return agg


# ---------------------------------------------------------------------------
# Overall report (4 panels)
# ---------------------------------------------------------------------------
def _equity_curve(daily: pd.DataFrame) -> pd.Series:
    d = daily.sort_values("date")
    return (1.0 + d["portfolio_return_pct"].astype(float) / 100.0).cumprod()


def _build_overall_report(all_daily: dict[str, pd.DataFrame],
                          all_trades: dict[str, pd.DataFrame],
                          summary: pd.DataFrame, out_path: Path) -> None:
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    cmap = plt.colormaps.get_cmap("tab10")
    labels_sorted = sorted(all_daily)
    colors = {label: cmap(i % 10) for i, label in enumerate(labels_sorted)}

    # ---- A: equity curves ----
    for label in labels_sorted:
        d = all_daily[label].sort_values("date").reset_index(drop=True)
        eq = _equity_curve(d)
        ax_a.plot(d["date"], eq, color=colors[label], label=label,
                  linewidth=1.1, alpha=0.9)
    ax_a.axvline(pd.Timestamp("2026-01-01"), color="#444",
                 linewidth=0.6, linestyle=":")
    ax_a.text(pd.Timestamp("2026-01-01"), ax_a.get_ylim()[1] * 0.99, " 2026",
              fontsize=8, va="top", color="#444")
    ax_a.axhline(1.0, color="#888", linewidth=0.5)
    ax_a.set_title("Equity curves ($1 → $X), 2025 + 2026 YTD", fontsize=11)
    ax_a.set_ylabel("Cumulative equity")
    ax_a.legend(fontsize=7, loc="upper left", ncols=2)
    ax_a.grid(True, alpha=0.3)

    # ---- B: 2025 vs 2026 compound ----
    pivot = summary[summary["split"].isin(["2025", "2026"])].pivot(
        index="label", columns="split", values="compound_pct").fillna(0.0)
    if "2025" in pivot.columns:
        pivot = pivot.sort_values("2025", ascending=False)
    x = np.arange(len(pivot))
    width = 0.38
    if "2025" in pivot.columns:
        ax_b.bar(x - width / 2, pivot["2025"], width, color="#76b8e8",
                 edgecolor="#1f4e8c", label="2025")
    if "2026" in pivot.columns:
        ax_b.bar(x + width / 2, pivot["2026"], width, color="#e8a576",
                 edgecolor="#a3551b", label="2026 YTD")
    ax_b.axhline(0, color="#444", linewidth=0.5)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(pivot.index, rotation=20, ha="right", fontsize=7)
    ax_b.set_ylabel("Compound return (%)")
    ax_b.set_title("2025 vs 2026 YTD compound (sorted by 2025)")
    for i, lbl in enumerate(pivot.index):
        v25 = pivot.loc[lbl, "2025"] if "2025" in pivot.columns else 0.0
        v26 = pivot.loc[lbl, "2026"] if "2026" in pivot.columns else 0.0
        ax_b.text(i - width / 2, v25, f"{v25:+.1f}", ha="center",
                  va="bottom" if v25 >= 0 else "top", fontsize=7)
        ax_b.text(i + width / 2, v26, f"{v26:+.1f}", ha="center",
                  va="bottom" if v26 >= 0 else "top", fontsize=7)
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
        bot = np.zeros(len(pivot_c))
        order = [r for r in EXIT_ORDER if r in pivot_c.columns]
        for reason in order:
            ax_c.bar(pivot_c.index, pivot_c[reason], bottom=bot, label=reason,
                     color=EXIT_COLORS.get(reason, "#888"),
                     edgecolor="white", linewidth=0.5)
            bot += pivot_c[reason].values
        ax_c.set_ylabel("% of trades")
        ax_c.set_title("Exit-reason composition by variant")
        ax_c.tick_params(axis="x", labelrotation=20, labelsize=7)
        ax_c.legend(fontsize=7, loc="upper right")
        ax_c.grid(True, alpha=0.3, axis="y")

    # ---- D: trade count vs compound ----
    overall = summary[summary["split"] == "ALL"]
    for _, r in overall.iterrows():
        n = len(all_trades[r["label"]])
        ax_d.scatter(n, r["compound_pct"], color=colors[r["label"]],
                     s=80, alpha=0.85, edgecolors="black", linewidths=0.5)
        ax_d.text(n, r["compound_pct"], f"  {r['label']}", fontsize=7,
                  va="center")
    ax_d.set_xlabel("Total trades (2025 + 2026 YTD)")
    ax_d.set_ylabel("Compound return % (2025 + 2026 YTD)")
    ax_d.set_title("Trade count vs total compound — variant trade-off")
    ax_d.axhline(0, color="#444", linewidth=0.5)
    ax_d.grid(True, alpha=0.3)

    fig.suptitle("XS MA-area v2 — variant comparison "
                 "(stocks50, K=3, 50%-of-cash alloc, hard −0.5% stop, +0.3% trail activation)",
                 fontsize=12, y=0.995)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Symbol-summary heatmap
# ---------------------------------------------------------------------------
def _build_symbol_summary_chart(sym_summary: pd.DataFrame,
                                out_path: Path,
                                top_n: int = 30) -> None:
    if sym_summary.empty:
        return
    # Pivot to symbols × variants matrix of total_contrib_pct.
    pv = sym_summary.pivot_table(index="symbol", columns="label",
                                  values="total_contrib_pct",
                                  aggfunc="sum").fillna(0.0)
    # Order rows by mean contribution across variants (descending).
    pv["__mean__"] = pv.mean(axis=1)
    pv = pv.sort_values("__mean__", ascending=False)
    # Keep top_n + bottom_n to keep the picture readable.
    if len(pv) > top_n:
        bot_n = min(15, max(0, len(pv) - top_n))
        keep = pd.concat([pv.head(top_n - bot_n), pv.tail(bot_n)])
        pv = keep
    pv = pv.drop(columns="__mean__")

    # Trade-count matrix for annotation
    tc = sym_summary.pivot_table(index="symbol", columns="label",
                                  values="trades",
                                  aggfunc="sum").fillna(0).reindex(pv.index)
    tc = tc[pv.columns]

    n_rows = len(pv)
    n_cols = len(pv.columns)
    fig_h = max(6.0, n_rows * 0.28)
    fig_w = max(8.0, 1.4 + n_cols * 1.6)
    fig, (ax_h, ax_b) = plt.subplots(1, 2, figsize=(fig_w + 5, fig_h),
                                      gridspec_kw={"width_ratios": [n_cols, 4],
                                                   "wspace": 0.05})

    vmax = max(abs(pv.values.min()), abs(pv.values.max()), 1e-6)
    im = ax_h.imshow(pv.values, aspect="auto", cmap="RdYlGn",
                      vmin=-vmax, vmax=vmax)
    ax_h.set_xticks(range(n_cols))
    ax_h.set_xticklabels(pv.columns, rotation=30, ha="right", fontsize=7)
    ax_h.set_yticks(range(n_rows))
    ax_h.set_yticklabels(pv.index, fontsize=7)
    for i in range(n_rows):
        for j in range(n_cols):
            v = pv.values[i, j]
            n = int(tc.values[i, j])
            if abs(v) > vmax * 0.05:
                color = "white" if abs(v) > vmax * 0.55 else "black"
                ax_h.text(j, i, f"{v:+.2f}\n({n})", ha="center", va="center",
                           fontsize=5.5, color=color)
    ax_h.set_title("Per-symbol total weighted contribution % "
                   "(annotated with trade count)", fontsize=10)
    cbar = fig.colorbar(im, ax=ax_h, fraction=0.04, pad=0.02)
    cbar.set_label("contribution %", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    # ---- Right panel: mean contribution bar chart ----
    means = pv.mean(axis=1)
    bar_colors = ["#2ca02c" if v >= 0 else "#c0392b" for v in means.values]
    ax_b.barh(range(n_rows), means.values, color=bar_colors,
              edgecolor="black", linewidth=0.4)
    ax_b.invert_yaxis()
    ax_b.set_yticks(range(n_rows))
    ax_b.set_yticklabels([])
    ax_b.axvline(0, color="#444", linewidth=0.5)
    ax_b.set_title("Mean contrib % across variants", fontsize=10)
    ax_b.tick_params(axis="x", labelsize=7)
    ax_b.grid(True, alpha=0.3, axis="x")
    for i, v in enumerate(means.values):
        ax_b.text(v, i, f" {v:+.2f}", va="center",
                  ha="left" if v >= 0 else "right", fontsize=6)

    fig.suptitle("Symbol contribution summary (XS MA-area v2)",
                  fontsize=12, y=1.00)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-day signal chart with markers
# ---------------------------------------------------------------------------
def _build_day_chart(date: pd.Timestamp, port_ret: float,
                     trades_today: pd.DataFrame,
                     universe: dict[str, pd.DataFrame],
                     ma_fast: int, ma_slow: int,
                     rank_label: str, out_path: Path) -> None:
    if trades_today.empty:
        return
    contrib = (trades_today.groupby("symbol")
               .apply(lambda g: (g["weight"] * g["net_pnl_pct"]).sum(),
                      include_groups=False)
               .sort_values(key=lambda s: s.abs(), ascending=False))
    top_syms = contrib.head(9).index.tolist()
    n = len(top_syms)
    if n == 0:
        return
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

    for idx in range(n, n_rows * n_cols):
        r, c = idx // n_cols, idx % n_cols
        axes[r][c].set_visible(False)

    fig.suptitle(f"{rank_label}  ·  {date.date().isoformat()}  ·  "
                 f"day return = {port_ret:+.3f}%  ·  "
                 f"{len(trades_today)} trades  ·  "
                 f"{len(contrib)} symbols traded",
                 fontsize=11, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def _load_config_file(path: str | None) -> dict:
    if not path:
        return {}
    if yaml is None:
        raise RuntimeError("--config given but PyYAML is not installed; "
                            "`pip install pyyaml` or drop the flag.")
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def main() -> int:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    pre_args, _ = pre.parse_known_args()
    raw_cfg = _load_config_file(pre_args.config)
    data_cfg = (raw_cfg.get("data") or {})
    report_cfg = (raw_cfg.get("report") or {})

    def_indir = data_cfg.get("out_dir", str(DEFAULT_DIR))
    def_nbest = report_cfg.get("n_best_days", 5)
    def_nworst = report_cfg.get("n_worst_days", 5)

    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=pre_args.config,
                   help="YAML config file; CLI flags override its values.")
    p.add_argument("--in-dir", default=def_indir,
                   help="Folder containing run_xs_ma_area_v2 outputs")
    p.add_argument("--n-best", type=int, default=def_nbest,
                   help="Number of best days to chart per variant (default 5)")
    p.add_argument("--n-worst", type=int, default=def_nworst,
                   help="Number of worst days to chart per variant (default 5)")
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
    sym_rows: list[pd.DataFrame] = []
    for label in variants:
        all_daily[label] = _load_daily(in_dir, label)
        all_trades[label] = _load_trades(in_dir, label)
        summary_rows.extend(_per_variant_metrics(all_daily[label], label))
        sym_rows.append(_symbol_summary(all_trades[label], label))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(in_dir / "oos_table.csv", index=False, float_format="%.3f")
    sym_summary = pd.concat(sym_rows, ignore_index=True) if sym_rows else pd.DataFrame()
    if not sym_summary.empty:
        sym_summary.to_csv(in_dir / "symbol_summary.csv", index=False,
                           float_format="%.4f")

    # Overall report
    _build_overall_report(all_daily, all_trades, summary,
                          in_dir / "report.png")

    # Symbol-summary visual
    _build_symbol_summary_chart(sym_summary, in_dir / "symbol_summary.png")

    # Pre-load universes for needed years
    needed_years: set[str] = set()
    for d in all_daily.values():
        needed_years |= set(d["year"].unique())
    by_year_universes: dict[str, dict[str, pd.DataFrame]] = {}
    for y in needed_years:
        ddir = REPO_ROOT / DATA_DIRS[y]
        if not ddir.exists():
            continue
        print(f"Loading universe for {y} ...")
        by_year_universes[y] = _load_universe(ddir, STOCKS_50_BY_ADV)

    # Per-variant best/worst day charts
    sig_root = in_dir / "signal_charts"
    sig_root.mkdir(exist_ok=True)
    for label in variants:
        ma_fast, ma_slow = _parse_ma_from_label(label)
        sig_dir = sig_root / label
        sig_dir.mkdir(exist_ok=True)
        for old in sig_dir.glob("*.png"):
            old.unlink()
        daily = all_daily[label].copy().sort_values("date")
        trades = all_trades[label]
        best = daily.sort_values("portfolio_return_pct",
                                  ascending=False).head(args.n_best)
        worst = daily.sort_values("portfolio_return_pct",
                                   ascending=True).head(args.n_worst)
        print(f"  {label} (ma {ma_fast}x{ma_slow}): "
              f"charting {len(best)} best + {len(worst)} worst days...")
        for rank, (_, row) in enumerate(best.iterrows(), start=1):
            d_ = row["date"]
            y_ = row["year"]
            if y_ not in by_year_universes:
                continue
            td = trades[trades["date"] == d_]
            out = sig_dir / f"best_{rank:02d}_{d_.date().isoformat()}.png"
            _build_day_chart(d_, row["portfolio_return_pct"], td,
                             by_year_universes[y_], ma_fast, ma_slow,
                             f"BEST #{rank}  ({label})", out)
        for rank, (_, row) in enumerate(worst.iterrows(), start=1):
            d_ = row["date"]
            y_ = row["year"]
            if y_ not in by_year_universes:
                continue
            td = trades[trades["date"] == d_]
            out = sig_dir / f"worst_{rank:02d}_{d_.date().isoformat()}.png"
            _build_day_chart(d_, row["portfolio_return_pct"], td,
                             by_year_universes[y_], ma_fast, ma_slow,
                             f"WORST #{rank}  ({label})", out)

    # Print summary
    print("\n" + "=" * 100)
    print("OOS-only metrics (2025 + 2026 YTD)")
    print("=" * 100)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if not sym_summary.empty:
        print("\nTop-10 symbol contributions per variant (by total weighted contrib %):")
        for label in variants:
            sub = sym_summary[sym_summary["label"] == label].head(10)
            print(f"\n--- {label} ---")
            print(sub[["symbol", "trades", "win_rate_pct",
                       "total_contrib_pct", "avg_trade_pct",
                       "best_trade_pct", "worst_trade_pct"]]
                  .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print(f"\nOOS table:        {in_dir / 'oos_table.csv'}")
    print(f"Symbol summary:   {in_dir / 'symbol_summary.csv'}")
    print(f"Symbol viz:       {in_dir / 'symbol_summary.png'}")
    print(f"Overall report:   {in_dir / 'report.png'}")
    print(f"Signal charts:    {sig_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

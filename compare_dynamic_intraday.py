"""compare_dynamic_intraday.py — 4-strategy IS/OOS comparison report.

Reads outputs of run_dynamic_intraday.py (4 dynamic intraday strategies on
stocks50 × 4 years) plus the vc_orb20 baseline, and produces:

  * is_oos_table.csv  — per-strategy IS vs OOS metrics
  * report.png        — 4-panel diagnostic:
        A: equity curves overlay (4 dynamic strategies + vc_orb20 baseline)
        B: per-strategy daily-return boxplot, IS vs OOS side-by-side
        C: daily-return correlation heatmap (5 strategies)
        D: per-strategy IS/OOS compound bar chart

Conventions:
  IS  = 2023, 2024     (training-period observation, NOT used for tuning here)
  OOS = 2025, 2026YTD  (true out-of-sample)
  All daily returns are 1/50 portfolio convention (per-strategy mean of 50
  per-symbol returns).  Equity curves are cumulative compound from $1.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parent
DYN_DIR = REPO_ROOT / "results/results_dynamic_intraday"
ORB_BASELINE = REPO_ROOT / "results/results_orb_tuning/daily_vc_orb20.csv"
OUT_DIR = DYN_DIR  # save report alongside the strategy CSVs

IS_YEARS = {"2023", "2024"}
OOS_YEARS = {"2025", "2026"}

# Strategy labels written by run_dynamic_intraday.py
STRATEGIES = ["ma9x21", "donch60", "vwapbreak", "vwaprev_z20", "madonch9_60"]
LABELS = {
    "ma9x21":       "MA cross 9x21",
    "donch60":      "Donchian 60",
    "vwapbreak":    "VWAP-break",
    "vwaprev_z20":  "VWAP-rev z20",
    "madonch9_60":  "MA+Donch confluence",
    "vc_orb20":     "ORB-20 (baseline)",
}
COLORS = {
    "ma9x21":       "#1f77b4",
    "donch60":      "#ff7f0e",
    "vwapbreak":    "#2ca02c",
    "vwaprev_z20":  "#d62728",
    "madonch9_60":  "#9467bd",
    "vc_orb20":     "#7f7f7f",
}


def _load_daily(label: str) -> pd.DataFrame:
    """Return [year, date, return_pct] for a given strategy label."""
    if label == "vc_orb20":
        df = pd.read_csv(ORB_BASELINE)
    else:
        df = pd.read_csv(DYN_DIR / f"daily_{label}.csv")
    df = df.rename(columns={"portfolio_return_pct": "ret_pct"})
    df["year"] = df["year"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    return df[["year", "date", "ret_pct"]].copy()


def _split_metrics(daily: pd.DataFrame, label: str) -> list[dict]:
    rows: list[dict] = []
    for split, years in (("IS", IS_YEARS), ("OOS", OOS_YEARS)):
        sub = daily[daily["year"].isin(years)]
        if sub.empty:
            continue
        rets = sub["ret_pct"].astype(float) / 100.0
        compound = (1.0 + rets).prod() - 1.0
        sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else np.nan
        cum = (1.0 + rets).cumprod()
        peak = cum.cummax()
        max_dd = (cum / peak - 1.0).min() * 100.0
        rows.append({
            "strategy": label,
            "split": split,
            "days": len(sub),
            "compound_pct": compound * 100.0,
            "avg_daily_pct": rets.mean() * 100.0,
            "std_daily_pct": rets.std() * 100.0,
            "sharpe": sharpe,
            "win_days_pct": (rets > 0).mean() * 100.0,
            "max_dd_pct": max_dd,
            "best_day_pct": rets.max() * 100.0,
            "worst_day_pct": rets.min() * 100.0,
        })
    return rows


def _equity_curve(daily: pd.DataFrame) -> pd.Series:
    """Cumulative $1-equity curve indexed by date."""
    daily = daily.sort_values("date").reset_index(drop=True)
    return (1.0 + daily["ret_pct"].astype(float) / 100.0).cumprod()


def _build_panel_a(ax, all_daily: dict[str, pd.DataFrame]) -> None:
    for label in [*STRATEGIES, "vc_orb20"]:
        d = all_daily[label].sort_values("date").reset_index(drop=True)
        eq = _equity_curve(d)
        ax.plot(d["date"], eq, color=COLORS[label], label=LABELS[label],
                linewidth=1.0 if label == "vc_orb20" else 1.2,
                linestyle="--" if label == "vc_orb20" else "-",
                alpha=0.9 if label != "vc_orb20" else 0.7)
    # IS/OOS divider
    divider = pd.Timestamp("2025-01-01")
    ax.axvline(divider, color="#444", linewidth=0.6, linestyle=":")
    ax.text(divider, ax.get_ylim()[1] * 0.99, " OOS →", fontsize=8, va="top",
            color="#444")
    ax.set_title("Equity curves (1/50 portfolio, $1 → $X)", fontsize=11)
    ax.set_ylabel("Cumulative equity ($)")
    ax.axhline(1.0, color="#888", linewidth=0.5)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)


def _build_panel_b(ax, all_daily: dict[str, pd.DataFrame]) -> None:
    """Boxplot: daily-return distribution, IS vs OOS, per strategy."""
    data = []
    labels = []
    colors = []
    for label in STRATEGIES:
        d = all_daily[label]
        is_data = d.loc[d["year"].isin(IS_YEARS), "ret_pct"].astype(float)
        oos_data = d.loc[d["year"].isin(OOS_YEARS), "ret_pct"].astype(float)
        data.append(is_data)
        data.append(oos_data)
        labels.append(f"{LABELS[label]}\nIS")
        labels.append(f"{LABELS[label]}\nOOS")
        colors.append(COLORS[label])
        colors.append(COLORS[label])
    bp = ax.boxplot(data, labels=labels, showfliers=False, patch_artist=True,
                    widths=0.7)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax.axhline(0, color="#444", linewidth=0.5)
    ax.set_title("Daily-return distribution per strategy (IS vs OOS, %)")
    ax.set_ylabel("Daily portfolio return (%)")
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(True, alpha=0.3, axis="y")


def _build_panel_c(ax, all_daily: dict[str, pd.DataFrame]) -> None:
    """Correlation heatmap of daily portfolio returns (5 strategies, OOS only)."""
    cols = []
    for label in [*STRATEGIES, "vc_orb20"]:
        d = all_daily[label]
        oos = d[d["year"].isin(OOS_YEARS)].set_index("date")["ret_pct"]
        oos.name = LABELS[label]
        cols.append(oos)
    df = pd.concat(cols, axis=1).dropna(how="any")
    corr = df.corr()

    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(corr.index, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if abs(v) > 0.5 else "black", fontsize=8)
    ax.set_title(f"OOS daily-return correlation (n={len(df)} days)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _build_panel_d(ax, summary: pd.DataFrame) -> None:
    """Grouped bar chart: IS vs OOS compound %, per strategy."""
    pivot = summary.pivot(index="strategy", columns="split",
                          values="compound_pct")
    # Order rows
    order = [*STRATEGIES, "vc_orb20"]
    pivot = pivot.reindex([s for s in order if s in pivot.index])

    x = np.arange(len(pivot))
    width = 0.38
    is_vals = pivot.get("IS", pd.Series([np.nan] * len(pivot))).values
    oos_vals = pivot.get("OOS", pd.Series([np.nan] * len(pivot))).values
    ax.bar(x - width/2, is_vals, width, color="#76b8e8", edgecolor="#1f4e8c",
           label="IS (2023-2024)")
    ax.bar(x + width/2, oos_vals, width, color="#e8a576", edgecolor="#a3551b",
           label="OOS (2025-2026)")
    ax.axhline(0, color="#444", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[s] for s in pivot.index], rotation=20,
                       ha="right", fontsize=8)
    ax.set_ylabel("Compound return (%)")
    ax.set_title("IS vs OOS compound — does the edge survive?")
    # Annotate bar values
    for i, (iv, ov) in enumerate(zip(is_vals, oos_vals)):
        if not np.isnan(iv):
            ax.text(i - width/2, iv, f"{iv:+.1f}", ha="center",
                    va="bottom" if iv >= 0 else "top", fontsize=7)
        if not np.isnan(ov):
            ax.text(i + width/2, ov, f"{ov:+.1f}", ha="center",
                    va="bottom" if ov >= 0 else "top", fontsize=7)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")


def main() -> int:
    if not DYN_DIR.exists():
        print(f"ERROR: missing {DYN_DIR}; run run_dynamic_intraday.py first")
        return 1
    if not ORB_BASELINE.exists():
        print(f"WARNING: vc_orb20 baseline not found at {ORB_BASELINE}; "
              "report will skip the baseline overlay")

    # Load daily series
    all_daily: dict[str, pd.DataFrame] = {}
    for label in STRATEGIES:
        path = DYN_DIR / f"daily_{label}.csv"
        if not path.exists():
            print(f"ERROR: missing {path}")
            return 1
        all_daily[label] = _load_daily(label)
    if ORB_BASELINE.exists():
        all_daily["vc_orb20"] = _load_daily("vc_orb20")

    # Build summary table
    rows: list[dict] = []
    for label in [*STRATEGIES] + (["vc_orb20"] if "vc_orb20" in all_daily else []):
        rows.extend(_split_metrics(all_daily[label], label))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "is_oos_table.csv", index=False, float_format="%.3f")

    # Build report figure
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    _build_panel_a(ax_a, all_daily)
    _build_panel_b(ax_b, all_daily)
    _build_panel_c(ax_c, all_daily)
    _build_panel_d(ax_d, summary)

    fig.suptitle("Dynamic intraday strategies — IS/OOS comparison "
                 "(stocks50, 1/50 portfolio)", fontsize=13, y=0.995)
    out_png = OUT_DIR / "report.png"
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Print
    print("=" * 100)
    print("Dynamic intraday — IS/OOS comparison")
    print("=" * 100)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print(f"IS/OOS table: {OUT_DIR / 'is_oos_table.csv'}")
    print(f"Report:       {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

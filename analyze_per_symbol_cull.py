"""analyze_per_symbol_cull.py — per-symbol watchlist culling analysis.

Reads daily_volconfirm15.csv from the existing stocks50 baseline run, splits
the per-symbol contributions into IS (2023-2024) and OOS (2025-2026), and
asks the question:

    "If I drop the worst-N stocks based on IS contribution, do the
     remaining symbols actually do better OOS — or am I just curve-fitting?"

For each cull threshold N ∈ {0, 5, 10, 15, 20, 25}, this script:
  1. Identifies the bottom-N symbols by IS sum-of-daily-contribution
  2. Re-aggregates the OOS portfolio with those symbols masked to 0%
     (and renormalizes the equal-weight denominator to N - culled)
  3. Reports OOS compound, OOS worst-day, OOS win-day count

If OOS performance improves monotonically with N, the cull is real.
If it plateaus or degrades, we're overfitting — every-symbol equal-weight
is the right choice.

Outputs
-------
  results/results_orb_per_symbol_cull/cull_table.csv
  results/results_orb_per_symbol_cull/cull_report.png

Usage
-----
    python3 analyze_per_symbol_cull.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parent
TRAIN_YEARS = {"2023", "2024"}
TEST_YEARS = {"2025", "2026"}

# How many stocks to consider culling.  0 means full universe (sanity).
CULL_THRESHOLDS = [0, 3, 5, 8, 10, 12, 15, 20, 25]


def _load_daily(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["year"] = df["year"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    return df


def _per_symbol_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.endswith("_ret_pct") and c != "portfolio_return_pct"]


def _per_symbol_is_contribution(df: pd.DataFrame, symbols_cols: list[str]) -> pd.Series:
    """For IS years only, sum the per-symbol % returns / N (which is the
    portfolio contribution under equal-weight no-trade-is-0 math)."""
    is_df = df[df["year"].isin(TRAIN_YEARS)]
    if is_df.empty:
        return pd.Series(dtype=float)
    n = float(len(symbols_cols))
    sums = is_df[symbols_cols].sum() / n
    sums.index = [c.replace("_ret_pct", "") for c in sums.index]
    return sums.sort_values()


def _recompute_portfolio_with_cull(
    df: pd.DataFrame,
    symbols_cols_keep: list[str],
) -> pd.DataFrame:
    """Recompute portfolio_return_pct, equal-weighted across the kept set.

    A no-trade name contributes 0% (matches the original aggregator).
    """
    n_keep = float(len(symbols_cols_keep))
    if n_keep == 0:
        return df.assign(portfolio_return_pct=0.0)
    daily_sum = df[symbols_cols_keep].sum(axis=1)
    return df.assign(portfolio_return_pct=daily_sum / n_keep)


def _compound_pct(returns_pct: pd.Series) -> float:
    eq = (1.0 + returns_pct / 100.0).prod()
    return (eq - 1.0) * 100.0


def _build_cull_table(daily_path: Path, thresholds: list[int]) -> pd.DataFrame:
    df = _load_daily(daily_path)
    symbol_cols = _per_symbol_columns(df)
    is_contrib = _per_symbol_is_contribution(df, symbol_cols)
    if is_contrib.empty:
        raise ValueError("No in-sample years (2023, 2024) found in daily CSV")

    # Order: weakest IS contributors first, so dropping bottom-N drops them.
    weakest_first = is_contrib.index.tolist()

    rows: list[dict] = []
    for n_cull in thresholds:
        culled = set(weakest_first[:n_cull])
        keep_cols = [f"{s}_ret_pct" for s in is_contrib.index if s not in culled]
        rec = _recompute_portfolio_with_cull(df, keep_cols)
        # Aggregate
        is_rec = rec[rec["year"].isin(TRAIN_YEARS)]
        oos_rec = rec[rec["year"].isin(TEST_YEARS)]
        is_compound = _compound_pct(is_rec["portfolio_return_pct"])
        oos_compound = _compound_pct(oos_rec["portfolio_return_pct"])
        is_worst = float(is_rec["portfolio_return_pct"].min())
        oos_worst = float(oos_rec["portfolio_return_pct"].min())
        is_win_days = int((is_rec["portfolio_return_pct"] > 0).sum())
        oos_win_days = int((oos_rec["portfolio_return_pct"] > 0).sum())
        rows.append({
            "n_culled": n_cull,
            "n_kept": len(keep_cols),
            "culled_names": " ".join(sorted(culled)),
            "is_compound": is_compound,
            "oos_compound": oos_compound,
            "is_worst_day": is_worst,
            "oos_worst_day": oos_worst,
            "is_win_days": is_win_days,
            "oos_win_days": oos_win_days,
        })

    return pd.DataFrame(rows), is_contrib


def _plot_cull_report(table: pd.DataFrame, is_contrib: pd.Series, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.22, height_ratios=[1.4, 1.0])
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    # ---- A: per-symbol IS contribution bars (sorted) ------------------------
    syms = is_contrib.index.tolist()
    vals = is_contrib.values
    colors = ["#c0392b" if v < 0 else "#1f8a3d" for v in vals]
    ax_a.bar(syms, vals, color=colors, edgecolor="black", linewidth=0.4)
    ax_a.axhline(0, color="#444", linewidth=0.7)
    ax_a.set_title("IS (2023-2024) per-symbol contribution to volconfirm15 portfolio", fontsize=11)
    ax_a.set_ylabel("Total contribution (%)")
    ax_a.tick_params(axis="x", rotation=70, labelsize=7)
    ax_a.grid(True, alpha=0.3, axis="y")

    # ---- B: cull-threshold sweep (compound vs N) ---------------------------
    ax_b.plot(table["n_culled"], table["is_compound"],
              marker="o", linestyle="--", color="#76b8e8", label="IS compound")
    ax_b.plot(table["n_culled"], table["oos_compound"],
              marker="o", linestyle="-",  color="#1f4e8c", label="OOS compound")
    ax_b.axhline(0, color="#444", linewidth=0.5)
    ax_b.set_xlabel("Number of stocks culled (worst IS contributors first)")
    ax_b.set_ylabel("Compound return (%)")
    ax_b.set_title("Compound return vs cull threshold")
    ax_b.legend(loc="best", fontsize=9)
    ax_b.grid(True, alpha=0.3)

    # ---- C: cull-threshold sweep (worst-day) -------------------------------
    ax_c.plot(table["n_culled"], table["is_worst_day"],
              marker="o", linestyle="--", color="#ec7d76", label="IS worst day")
    ax_c.plot(table["n_culled"], table["oos_worst_day"],
              marker="o", linestyle="-",  color="#a31919", label="OOS worst day")
    ax_c.axhline(0, color="#444", linewidth=0.5)
    ax_c.set_xlabel("Number of stocks culled")
    ax_c.set_ylabel("Worst single-day return (%)")
    ax_c.set_title("Tail behavior vs cull threshold")
    ax_c.legend(loc="best", fontsize=9)
    ax_c.grid(True, alpha=0.3)

    fig.suptitle(
        "Per-symbol cull analysis — does dropping bad IS contributors actually help OOS?",
        fontsize=13, y=0.995)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--daily-csv",
                   default="results/results_orb_stocks50/daily_volconfirm15.csv",
                   help="Daily ledger CSV from a 4-year stocks50 run")
    p.add_argument("--out-dir", default="results/results_orb_per_symbol_cull",
                   help="Output folder")
    args = p.parse_args()

    daily_path = REPO_ROOT / args.daily_csv
    out_dir = REPO_ROOT / args.out_dir

    if not daily_path.exists():
        print(f"ERROR: missing {daily_path}")
        return 1

    table, is_contrib = _build_cull_table(daily_path, CULL_THRESHOLDS)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "cull_table.csv", index=False, float_format="%.3f")
    _plot_cull_report(table, is_contrib, out_dir / "cull_report.png")

    print("=" * 90)
    print(f"Per-symbol cull analysis on {daily_path.name}")
    print(f"Universe size: {len(is_contrib)}.  IS = {sorted(TRAIN_YEARS)}.  OOS = {sorted(TEST_YEARS)}.")
    print("=" * 90)
    print(f"{'culled':>7s}  {'kept':>5s}  {'IS%':>7s}  {'OOS%':>7s}  "
          f"{'IS_worst':>9s}  {'OOS_worst':>10s}")
    print("-" * 90)
    for _, r in table.iterrows():
        print(f"{int(r['n_culled']):>7d}  {int(r['n_kept']):>5d}  "
              f"{r['is_compound']:>7.2f}  {r['oos_compound']:>7.2f}  "
              f"{r['is_worst_day']:>9.2f}  {r['oos_worst_day']:>10.2f}")
    print("=" * 90)
    print(f"\nWorst 5 IS contributors: {is_contrib.head(5).to_dict()}")
    print(f"\nTable: {out_dir / 'cull_table.csv'}")
    print(f"Plot:  {out_dir / 'cull_report.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

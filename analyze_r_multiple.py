"""analyze_r_multiple.py — R-multiple diagnostic for vc_orb20.

For every trade, compute:
    R          = |entry - stop| / entry        (initial risk taken, %)
    R_multiple = net_pnl_pct / R               (signed outcome in R-units)

Outputs (results/results_orb_r_multiple/):
    r_multiple_table.csv   — summary stats split IS / OOS / by exit_reason
    r_multiple_report.png  — 4-panel diagnostic
        A: histogram of R-multiples, IS vs OOS overlay
        B: exit-reason composition (stop / time_cutoff / target / etc.)
        C: scatter of R (initial risk %) vs R_multiple realized
        D: cumulative R contribution by R-multiple bucket (IS vs OOS)

Why this matters:
    - Clean stops -> losers cluster at exactly -1R
    - Stops with slippage -> losers spread below -1R
    - Truncated winners -> winners pile up between 0 and +1R, almost none past +2R
    - Real edge -> right tail extends past +2R
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parent
TRAIN_YEARS = {"2023", "2024"}
TEST_YEARS = {"2025", "2026"}

TRADES_CSV = REPO_ROOT / "results/results_orb_tuning/trades_vc_orb20.csv"
OUT_DIR = REPO_ROOT / "results/results_orb_r_multiple"


def _load_trades(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["year"] = df["year"].astype(str)
    df["split"] = np.where(df["year"].isin(TRAIN_YEARS), "IS",
                  np.where(df["year"].isin(TEST_YEARS), "OOS", "OTHER"))
    # R = initial risk, in % of entry price.  Long-only strategy => entry > stop.
    risk = (df["entry_price"] - df["stop_price"]).abs() / df["entry_price"] * 100.0
    df["R_pct"] = risk
    # Guard against zero-risk anomalies
    safe_R = risk.replace(0, np.nan)
    df["R_multiple"] = df["net_pnl_pct"] / safe_R
    return df


def _split_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for split in ("IS", "OOS"):
        sub = df[df["split"] == split]
        if sub.empty:
            continue
        rows.append({
            "split": split,
            "n_trades": len(sub),
            "avg_R_pct": sub["R_pct"].mean(),
            "avg_R_multiple": sub["R_multiple"].mean(),
            "median_R_multiple": sub["R_multiple"].median(),
            "win_rate_pct": (sub["R_multiple"] > 0).mean() * 100.0,
            "avg_winner_R": sub.loc[sub["R_multiple"] > 0, "R_multiple"].mean(),
            "avg_loser_R": sub.loc[sub["R_multiple"] < 0, "R_multiple"].mean(),
            "pct_losers_beyond_-1R": (sub["R_multiple"] < -1).mean() * 100.0,
            "pct_winners_beyond_+1R": (sub["R_multiple"] > 1).mean() * 100.0,
            "pct_winners_beyond_+2R": (sub["R_multiple"] > 2).mean() * 100.0,
            "max_R_multiple": sub["R_multiple"].max(),
            "min_R_multiple": sub["R_multiple"].min(),
            # Profit factor in R-units
            "profit_factor_R": (
                sub.loc[sub["R_multiple"] > 0, "R_multiple"].sum()
                / abs(sub.loc[sub["R_multiple"] < 0, "R_multiple"].sum())
            ),
            "expectancy_R": sub["R_multiple"].mean(),
        })
    return pd.DataFrame(rows)


def _exit_reason_table(df: pd.DataFrame) -> pd.DataFrame:
    # Exit-reason breakdown with avg R-multiple per reason, split by IS/OOS.
    grp = df.groupby(["split", "exit_reason"]).agg(
        n=("R_multiple", "size"),
        avg_R_multiple=("R_multiple", "mean"),
        avg_pnl_pct=("net_pnl_pct", "mean"),
    ).reset_index()
    grp = grp[grp["split"].isin(["IS", "OOS"])]
    return grp.sort_values(["split", "n"], ascending=[True, False])


def _plot_report(df: pd.DataFrame, summary: pd.DataFrame, exit_tbl: pd.DataFrame,
                 out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.25)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ---- A: R-multiple histogram, IS vs OOS overlay -----------------------
    bins = np.linspace(-3, 5, 81)
    is_data = df.loc[df["split"] == "IS", "R_multiple"].dropna().clip(-3, 5)
    oos_data = df.loc[df["split"] == "OOS", "R_multiple"].dropna().clip(-3, 5)
    ax_a.hist(is_data, bins=bins, alpha=0.45, color="#76b8e8",
              edgecolor="#1f4e8c", label=f"IS (n={len(is_data):,})", density=True)
    ax_a.hist(oos_data, bins=bins, alpha=0.45, color="#e8a576",
              edgecolor="#a3551b", label=f"OOS (n={len(oos_data):,})", density=True)
    ax_a.axvline(-1, color="#c0392b", linestyle="--", linewidth=1, label="-1R (stop)")
    ax_a.axvline(0, color="#444", linewidth=0.5)
    ax_a.axvline(1, color="#1f8a3d", linestyle="--", linewidth=1, label="+1R")
    ax_a.set_title("R-multiple distribution (vc_orb20)", fontsize=11)
    ax_a.set_xlabel("R-multiple (clipped at [-3, +5])")
    ax_a.set_ylabel("density")
    ax_a.legend(loc="upper right", fontsize=8)
    ax_a.grid(True, alpha=0.3)

    # ---- B: exit-reason composition, stacked by split ---------------------
    pivot = exit_tbl.pivot(index="exit_reason", columns="split", values="n").fillna(0)
    pivot = pivot.sort_values("OOS", ascending=False) if "OOS" in pivot.columns else pivot
    x = np.arange(len(pivot))
    width = 0.38
    if "IS" in pivot.columns:
        ax_b.bar(x - width/2, pivot["IS"], width, color="#76b8e8",
                 edgecolor="#1f4e8c", label="IS")
    if "OOS" in pivot.columns:
        ax_b.bar(x + width/2, pivot["OOS"], width, color="#e8a576",
                 edgecolor="#a3551b", label="OOS")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(pivot.index, rotation=20, ha="right", fontsize=9)
    ax_b.set_ylabel("trade count")
    ax_b.set_title("Exit-reason composition")
    ax_b.legend(fontsize=8)
    ax_b.grid(True, alpha=0.3, axis="y")

    # ---- C: R_pct (risk taken) vs R_multiple realized, OOS only ----------
    oos_df = df[df["split"] == "OOS"].copy()
    sample = oos_df.sample(min(4000, len(oos_df)), random_state=0)
    win_mask = sample["R_multiple"] > 0
    ax_c.scatter(sample.loc[~win_mask, "R_pct"], sample.loc[~win_mask, "R_multiple"],
                 s=4, alpha=0.25, color="#c0392b", label="losers")
    ax_c.scatter(sample.loc[win_mask, "R_pct"], sample.loc[win_mask, "R_multiple"],
                 s=4, alpha=0.25, color="#1f8a3d", label="winners")
    ax_c.axhline(-1, color="#c0392b", linestyle="--", linewidth=0.8)
    ax_c.axhline(0, color="#444", linewidth=0.5)
    ax_c.axhline(1, color="#1f8a3d", linestyle="--", linewidth=0.8)
    ax_c.set_xlabel("Initial risk R (% of entry)")
    ax_c.set_ylabel("Realized R-multiple")
    ax_c.set_ylim(-3, 5)
    ax_c.set_title("Risk taken vs outcome (OOS sample, n≤4k)")
    ax_c.legend(fontsize=8, loc="upper right")
    ax_c.grid(True, alpha=0.3)

    # ---- D: cumulative R contribution by bucket --------------------------
    bucket_edges = [-np.inf, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, np.inf]
    bucket_labels = ["<-2", "-2…-1.5", "-1.5…-1", "-1…-0.5", "-0.5…0",
                     "0…0.5", "0.5…1", "1…1.5", "1.5…2", "2…3", ">3"]
    df["R_bucket"] = pd.cut(df["R_multiple"], bins=bucket_edges, labels=bucket_labels)
    contrib = df.groupby(["split", "R_bucket"], observed=True)["R_multiple"].sum().unstack("split").fillna(0)
    contrib = contrib.reindex(bucket_labels)
    x = np.arange(len(contrib))
    if "IS" in contrib.columns:
        ax_d.bar(x - width/2, contrib["IS"], width, color="#76b8e8",
                 edgecolor="#1f4e8c", label="IS")
    if "OOS" in contrib.columns:
        ax_d.bar(x + width/2, contrib["OOS"], width, color="#e8a576",
                 edgecolor="#a3551b", label="OOS")
    ax_d.axhline(0, color="#444", linewidth=0.5)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(bucket_labels, rotation=30, ha="right", fontsize=8)
    ax_d.set_ylabel("Σ R-multiple in bucket")
    ax_d.set_title("Where the P&L lives — Σ R contribution by bucket")
    ax_d.legend(fontsize=8)
    ax_d.grid(True, alpha=0.3, axis="y")

    fig.suptitle("vc_orb20 — R-multiple diagnostic (IS = 2023-2024, OOS = 2025-2026)",
                 fontsize=13, y=0.995)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    if not TRADES_CSV.exists():
        print(f"ERROR: missing {TRADES_CSV}")
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = _load_trades(TRADES_CSV)
    summary = _split_summary(df)
    exit_tbl = _exit_reason_table(df)

    # Persist tables
    summary.to_csv(OUT_DIR / "r_multiple_summary.csv", index=False, float_format="%.4f")
    exit_tbl.to_csv(OUT_DIR / "r_multiple_exit_reasons.csv", index=False, float_format="%.4f")
    _plot_report(df, summary, exit_tbl, OUT_DIR / "r_multiple_report.png")

    # Print
    print("=" * 100)
    print(f"vc_orb20 R-multiple diagnostic — {len(df):,} trades total")
    print("=" * 100)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print("Exit-reason composition:")
    print(exit_tbl.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print(f"Summary table:    {OUT_DIR / 'r_multiple_summary.csv'}")
    print(f"Exit-reason CSV:  {OUT_DIR / 'r_multiple_exit_reasons.csv'}")
    print(f"Plot:             {OUT_DIR / 'r_multiple_report.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""report_orb_tuning.py — IS / OOS comparison for the volconfirm15 tuning sweep.

Reads two summary.csv files:
  * results/results_orb_stocks50/summary.csv          (baselines: vanilla15,
                                                       volconfirm15, vol2x,
                                                       vanilla30, …)
  * results/results_orb_tuning/summary.csv            (the tuning sweep:
                                                       vc_vm125, vc_vm175,
                                                       vc_orb5, vc_be1r, …)

Splits per-year compound into IN-SAMPLE (2023-2024) and OUT-OF-SAMPLE
(2025-2026 YTD), recomputes combined-period statistics for each split,
and ranks variants by OOS compound (the honest metric).

Outputs
-------
  results/results_orb_tuning/tuning_table.csv     — full IS/OOS ledger
  results/results_orb_tuning/tuning_report.png    — 4-panel diagnostic

Usage
-----
    python3 report_orb_tuning.py
    python3 report_orb_tuning.py --baseline-dir results/results_orb_stocks50 \
                                 --tuning-dir results/results_orb_tuning
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parent

# Years that count as in-sample (training) vs out-of-sample (testing).
TRAIN_YEARS = {"2023", "2024"}
TEST_YEARS = {"2025", "2026"}

# Variants we want to import from the baseline run as anchors / reference.
BASELINE_LABELS = ["vanilla15", "volconfirm15", "vol2x", "vanilla30"]

# Tuning axes — used to color the scatter and to build per-axis sweep curves.
AXIS_OF: dict[str, str] = {
    # Anchors
    "vanilla15":     "anchor",
    "volconfirm15":  "anchor",
    "vol2x":         "anchor",
    "vanilla30":     "anchor",
    # Vol multiplier
    "vc_vm125":   "vol_mult",
    "vc_vm175":   "vol_mult",
    "vc_vm225":   "vol_mult",
    "vc_vm25":    "vol_mult",
    # ORB minutes
    "vc_orb5":    "orb_minutes",
    "vc_orb10":   "orb_minutes",
    "vc_orb20":   "orb_minutes",
    # Entry cutoff
    "vc_cutoff11": "entry_cutoff",
    "vc_cutoff12": "entry_cutoff",
    "vc_cutoff13": "entry_cutoff",
    # Breakeven trail
    "vc_be1r":    "breakeven",
    "vc_be15r":   "breakeven",
    "vc_be2r":    "breakeven",
}

# x-axis value used by per-axis sweep curves (panel C of the report).
SWEEP_X: dict[str, float] = {
    # vol mult sweep
    "volconfirm15": 1.5, "vol2x": 2.0,
    "vc_vm125": 1.25, "vc_vm175": 1.75, "vc_vm225": 2.25, "vc_vm25": 2.5,
    # ORB minutes sweep
    "vc_orb5": 5,  "vc_orb10": 10, "vc_orb20": 20,
    # entry cutoff sweep (in hours)
    "vc_cutoff11": 11, "vc_cutoff12": 12, "vc_cutoff13": 13,
    # breakeven trail sweep (in R)
    "vc_be1r": 1.0, "vc_be15r": 1.5, "vc_be2r": 2.0,
}


def _read_summary(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["year"] = df["year"].astype(str)
    return df


def _split_compound(df: pd.DataFrame, label: str) -> dict[str, float]:
    """Return {is_compound, oos_compound, full_compound, is_worst, oos_worst,
    is_trades, oos_trades, is_win_rate, oos_win_rate} for one variant."""
    rows = df[df["variant"] == label]
    yearly = rows[rows["year"].isin(TRAIN_YEARS | TEST_YEARS)]
    out: dict[str, float] = {}

    def _agg(years_keep: set[str], prefix: str) -> None:
        sub = yearly[yearly["year"].isin(years_keep)]
        if sub.empty:
            out[f"{prefix}_compound"] = float("nan")
            out[f"{prefix}_worst_day"] = float("nan")
            out[f"{prefix}_trades"] = 0
            out[f"{prefix}_win_rate"] = float("nan")
            out[f"{prefix}_days"] = 0
            return
        eq = 1.0
        for _, r in sub.iterrows():
            eq *= 1.0 + float(r["compound_pct"]) / 100.0
        out[f"{prefix}_compound"] = (eq - 1.0) * 100.0
        out[f"{prefix}_worst_day"] = float(sub["worst_day_pct"].min())
        out[f"{prefix}_trades"] = int(sub["trade_count"].sum())
        win = int(sub["win_trades"].sum())
        tot = int(sub["trade_count"].sum())
        out[f"{prefix}_win_rate"] = (100.0 * win / tot) if tot else float("nan")
        out[f"{prefix}_days"] = int(sub["days"].sum())

    _agg(TRAIN_YEARS, "is")
    _agg(TEST_YEARS, "oos")
    _agg(TRAIN_YEARS | TEST_YEARS, "full")
    return out


def _build_table(baseline_dir: Path, tuning_dir: Path) -> pd.DataFrame:
    base = _read_summary(baseline_dir / "summary.csv")
    tune = _read_summary(tuning_dir / "summary.csv")
    if base.empty and tune.empty:
        raise FileNotFoundError("Neither baseline nor tuning summary.csv found")

    # Pull baselines from baseline_dir, all other variants from tuning_dir.
    rows: list[dict[str, float | str]] = []
    seen: set[str] = set()
    for label in BASELINE_LABELS:
        if base.empty or label not in set(base["variant"].unique()):
            continue
        rows.append({"variant": label, "axis": AXIS_OF.get(label, "anchor"),
                     **_split_compound(base, label)})
        seen.add(label)
    if not tune.empty:
        for label in tune["variant"].unique():
            if label in seen:
                continue
            rows.append({"variant": str(label), "axis": AXIS_OF.get(str(label), "?"),
                         **_split_compound(tune, str(label))})

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Rank by OOS compound (the honest metric).  Ties broken by IS compound.
    df = df.sort_values(["oos_compound", "is_compound"], ascending=False).reset_index(drop=True)
    return df


def _write_table(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "variant", "axis",
        "is_compound", "oos_compound", "full_compound",
        "is_worst_day", "oos_worst_day",
        "is_win_rate", "oos_win_rate",
        "is_trades", "oos_trades",
    ]
    df.to_csv(out_path, columns=cols, index=False, float_format="%.3f")


def _plot_report(df: pd.DataFrame, out_path: Path) -> None:
    """4-panel report:
        A — IS vs OOS scatter, color = axis
        B — IS / OOS bars sorted by OOS
        C — Per-axis sweep curves (IS dashed, OOS solid)
        D — Risk/return: OOS worst-day vs OOS compound, bubble = trades
    """
    if df.empty:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)

    AXES_ORDER = ["anchor", "vol_mult", "orb_minutes", "entry_cutoff", "breakeven", "?"]
    AXIS_COLORS = {
        "anchor":       "#444444",
        "vol_mult":     "#1f77b4",
        "orb_minutes":  "#ff7f0e",
        "entry_cutoff": "#2ca02c",
        "breakeven":    "#9467bd",
        "?":            "#888888",
    }

    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.25)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ---- A: IS vs OOS scatter -----------------------------------------------
    for axis_name in AXES_ORDER:
        sub = df[df["axis"] == axis_name]
        if sub.empty:
            continue
        ax_a.scatter(sub["is_compound"], sub["oos_compound"],
                     s=80, c=AXIS_COLORS[axis_name], label=axis_name,
                     edgecolor="black", linewidth=0.5, alpha=0.85)
        for _, r in sub.iterrows():
            ax_a.annotate(r["variant"], (r["is_compound"], r["oos_compound"]),
                          fontsize=7, xytext=(4, 3), textcoords="offset points")

    # 45-degree line: variants on this line generalize equally well to OOS.
    if not df.empty:
        lo = float(min(df["is_compound"].min(), df["oos_compound"].min())) - 1
        hi = float(max(df["is_compound"].max(), df["oos_compound"].max())) + 1
        ax_a.plot([lo, hi], [lo, hi], color="#888", linewidth=0.7, linestyle="--")
    ax_a.axhline(0, color="#444", linewidth=0.5)
    ax_a.axvline(0, color="#444", linewidth=0.5)
    ax_a.set_xlabel("IS compound (2023-2024) %")
    ax_a.set_ylabel("OOS compound (2025-2026) %")
    ax_a.set_title("Generalization scatter — above diagonal = OOS > IS")
    ax_a.legend(loc="best", fontsize=8)
    ax_a.grid(True, alpha=0.3)

    # ---- B: IS/OOS paired bar chart sorted by OOS --------------------------
    df_b = df.sort_values("oos_compound", ascending=True).reset_index(drop=True)
    y = np.arange(len(df_b))
    bar_h = 0.4
    ax_b.barh(y - bar_h / 2, df_b["is_compound"], height=bar_h,
              label="IS (2023-2024)", color="#76b8e8", edgecolor="black", linewidth=0.4)
    ax_b.barh(y + bar_h / 2, df_b["oos_compound"], height=bar_h,
              label="OOS (2025-2026)", color="#1f4e8c", edgecolor="black", linewidth=0.4)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(df_b["variant"], fontsize=8)
    ax_b.axvline(0, color="#444", linewidth=0.5)
    ax_b.set_xlabel("Compound return (%)")
    ax_b.set_title("IS / OOS compound by variant (sorted by OOS)")
    ax_b.legend(loc="lower right", fontsize=8)
    ax_b.grid(True, alpha=0.3, axis="x")

    # ---- C: per-axis sweep curves ------------------------------------------
    # For each non-anchor axis, plot IS (dashed) and OOS (solid) as a function
    # of the swept knob value.  Anchors are scattered as a single horizontal
    # reference line where applicable.
    sweep_axes = ["vol_mult", "orb_minutes", "entry_cutoff", "breakeven"]
    sweep_xlabels = {
        "vol_mult":     "volume multiplier",
        "orb_minutes":  "ORB window (min)",
        "entry_cutoff": "entry cutoff (hour of day)",
        "breakeven":    "breakeven trigger (R)",
    }
    for axis_name in sweep_axes:
        sub = df[df["axis"] == axis_name].copy()
        if sub.empty:
            continue
        sub["x"] = sub["variant"].map(SWEEP_X).astype(float)
        sub = sub.dropna(subset=["x"]).sort_values("x")
        if sub.empty:
            continue
        color = AXIS_COLORS[axis_name]
        ax_c.plot(sub["x"], sub["is_compound"],
                  marker="o", linestyle="--", color=color, alpha=0.7,
                  label=f"{axis_name} (IS)")
        ax_c.plot(sub["x"], sub["oos_compound"],
                  marker="o", linestyle="-",  color=color,
                  label=f"{axis_name} (OOS)")
    # Reference: volconfirm15 anchor (the variant we're tuning around).
    anchor = df[df["variant"] == "volconfirm15"]
    if not anchor.empty:
        ax_c.axhline(float(anchor.iloc[0]["oos_compound"]),
                     color="#444", linestyle=":", linewidth=1,
                     label="volconfirm15 OOS anchor")
    ax_c.axhline(0, color="#444", linewidth=0.5)
    ax_c.set_xlabel("Swept-knob value")
    ax_c.set_ylabel("Compound return (%)")
    ax_c.set_title("Per-axis sweep — does any knob beat the anchor on OOS?")
    ax_c.legend(loc="best", fontsize=7, ncol=2)
    ax_c.grid(True, alpha=0.3)

    # ---- D: OOS risk/return scatter ----------------------------------------
    for axis_name in AXES_ORDER:
        sub = df[df["axis"] == axis_name]
        if sub.empty:
            continue
        sizes = (sub["oos_trades"].clip(lower=200) / 25.0).values
        ax_d.scatter(sub["oos_worst_day"], sub["oos_compound"],
                     s=sizes, c=AXIS_COLORS[axis_name], label=axis_name,
                     edgecolor="black", linewidth=0.5, alpha=0.7)
        for _, r in sub.iterrows():
            ax_d.annotate(r["variant"], (r["oos_worst_day"], r["oos_compound"]),
                          fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax_d.axhline(0, color="#444", linewidth=0.5)
    ax_d.axvline(0, color="#444", linewidth=0.5, linestyle=":")
    ax_d.set_xlabel("OOS worst day (%)")
    ax_d.set_ylabel("OOS compound (%)")
    ax_d.set_title("OOS risk/return — NW corner is best")
    ax_d.legend(loc="best", fontsize=8)
    ax_d.grid(True, alpha=0.3)

    fig.suptitle("ORB tuning sweep — volconfirm15 anchor, IS=2023-2024, OOS=2025-2026",
                 fontsize=13, y=0.995)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--baseline-dir", default="results/results_orb_stocks50",
                   help="Folder with the baseline summary.csv (vanilla15, volconfirm15, …)")
    p.add_argument("--tuning-dir", default="results/results_orb_tuning",
                   help="Folder with the tuning summary.csv (vc_* variants)")
    p.add_argument("--out-dir", default="results/results_orb_tuning",
                   help="Where to write the comparison table + PNG")
    args = p.parse_args()

    baseline_dir = REPO_ROOT / args.baseline_dir
    tuning_dir = REPO_ROOT / args.tuning_dir
    out_dir = REPO_ROOT / args.out_dir

    df = _build_table(baseline_dir, tuning_dir)
    if df.empty:
        print("No data — both summary.csv files were empty / missing.")
        return 1

    table_path = out_dir / "tuning_table.csv"
    png_path = out_dir / "tuning_report.png"
    _write_table(df, table_path)
    _plot_report(df, png_path)

    # Pretty print
    print("=" * 90)
    print(f"{'variant':<18s}  {'axis':<14s}  {'IS%':>7s}  {'OOS%':>7s}  "
          f"{'OOSworst':>9s}  {'OOSwin%':>8s}  {'OOStr':>6s}")
    print("-" * 90)
    for _, r in df.iterrows():
        print(f"{r['variant']:<18s}  {r['axis']:<14s}  "
              f"{r['is_compound']:>7.2f}  {r['oos_compound']:>7.2f}  "
              f"{r['oos_worst_day']:>9.2f}  {r['oos_win_rate']:>8.2f}  "
              f"{int(r['oos_trades']):>6d}")
    print("=" * 90)
    print(f"\nTable: {table_path}")
    print(f"Plot:  {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

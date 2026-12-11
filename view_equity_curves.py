"""Quick viewer for results/backtest_v1/equity_curves.pkl.

Prints a one-line summary of each (τ, K) curve and renders a comparison
chart (PNG) so all 10 curves can be eyeballed at once.

USAGE
-----
    python3 view_equity_curves.py
    python3 view_equity_curves.py --only K=1
    python3 view_equity_curves.py --pkl results/backtest_v1/equity_curves.pkl
"""
from __future__ import annotations
import argparse, pickle
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent

# Shared style — finance palette
NAVY  = "#1E2761"
TEAL  = "#1C7293"
GOLD  = "#F5B700"
GREEN = "#10B981"
RED   = "#EF4444"
PURPLE = "#7C3AED"
GREY  = "#94A3B8"
MUTED = "#64748B"
LIGHT = "#E2E8F0"

# Different color per (τ, K) — chosen to read well on white background
CURVE_COLORS = {
    (0.00, 1): "#94A3B8",   # grey-blue (baseline)
    (0.00, 4): "#1C7293",   # teal
    (0.55, 1): "#F59E0B",   # amber
    (0.55, 4): "#F5B700",   # gold
    (0.60, 1): "#10B981",   # green — best K=1
    (0.60, 4): "#059669",   # darker green
    (0.65, 1): "#7C3AED",   # purple
    (0.65, 4): "#5B21B6",
    (0.70, 1): "#EF4444",   # red — most selective
    (0.70, 4): "#B91C1C",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default="results/backtest_v1/equity_curves.pkl")
    ap.add_argument("--only", default=None,
                     help="Filter, e.g. 'K=1' or 'K=4' or 'tau=0.60'")
    ap.add_argument("--png", default="results/backtest_v1/equity_curves.png")
    args = ap.parse_args()

    pkl_path = REPO / args.pkl
    with pkl_path.open("rb") as f:
        curves = pickle.load(f)

    # ---- Summary table ----
    print(f"Loaded {len(curves)} equity curves from {pkl_path}\n")
    print(f"  {'τ':>5}  {'K':>3}  {'n_points':>8}  "
          f"{'start':>10}  {'end':>10}  {'compound':>9}  {'max_dd':>8}")
    rows = []
    for (tau, K), eq in sorted(curves.items()):
        if eq.empty:
            print(f"  {tau:>5.2f}  {K:>3}  {0:>8}  (empty)")
            continue
        peak = eq.cummax()
        dd = (eq / peak - 1.0)
        max_dd = float(dd.min())
        print(f"  {tau:>5.2f}  {K:>3}  {len(eq):>8,}  "
              f"{eq.iloc[0]:>10.4f}  {eq.iloc[-1]:>10.4f}  "
              f"{(eq.iloc[-1]-1.0)*100:>+7.2f}%  {max_dd*100:>+7.2f}%")
        rows.append({"tau": tau, "K": K, "eq": eq, "max_dd": max_dd})

    # ---- Chart ----
    keys = sorted(curves.keys())
    if args.only:
        if "K=" in args.only:
            k = int(args.only.split("=")[1])
            keys = [k_ for k_ in keys if k_[1] == k]
        elif "tau=" in args.only:
            t = float(args.only.split("=")[1])
            keys = [k_ for k_ in keys if abs(k_[0] - t) < 1e-6]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#475569",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
    })
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for (tau, K) in keys:
        eq = curves[(tau, K)]
        if eq.empty:
            continue
        color = CURVE_COLORS.get((tau, K), "#94A3B8")
        style = "-" if K == 1 else "--"
        lw = 2.0 if (tau, K) == (0.60, 1) else 1.5
        label = f"τ={tau:.2f}, K={K}  ({(eq.iloc[-1]-1)*100:+5.1f}%)"
        ax.plot(eq.index, eq.values, color=color, linestyle=style, lw=lw,
                 label=label, alpha=0.9)
    ax.axhline(1.0, color=GREY, lw=0.7, linestyle="--", alpha=0.6)
    ax.set_xlabel("Trade timestamp", color=MUTED, fontsize=10)
    ax.set_ylabel("Equity ($1 → $X)", color=MUTED, fontsize=10)
    ax.set_title("Model-gated backtest — equity curves across thresholds",
                  fontsize=14, fontweight="bold", color=NAVY, pad=12)
    ax.grid(True, color=LIGHT, linestyle="--", lw=0.5, axis="y")
    leg = ax.legend(loc="upper left", framealpha=0.95, fontsize=8,
                     ncol=2, title="(threshold, K positions, total return)")
    plt.setp(leg.get_title(), fontsize=9, color=MUTED)
    fig.tight_layout()
    out = REPO / args.png
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n→ chart written to {out}")


if __name__ == "__main__":
    main()

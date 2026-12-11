"""stage5d_adaptive.py — reactive adaptive position sizing.

Instead of a predictive gate that decides whether to trade tomorrow, this
uses a control-theory approach that scales position size based on the
strategy's OWN realised recent performance:

  size_multiplier(t) = f(rolling Sharpe over last N net returns)

  Sharpe ≥ +threshold_hi     →  1.00  (full size)
  Sharpe ≥ 0                  →  0.50
  Sharpe ≥ -threshold_lo     →  0.25
  Sharpe < -threshold_lo     →  0.00  (no trade this bar)

Doesn't need to predict which years are bad — it reacts to observed
performance.  Trade-off: throttles late (after some losses), stays
throttled through recovery.

Two run modes:
  ROTATIONAL — each hold-out year starts fresh (matches Stage 5b/5c layout)
  CHRONOLOGICAL — sizer carries across 2023→2024→2025→2026 (matches real deployment)

USAGE
-----
    python3 stage5d_adaptive.py
    python3 stage5d_adaptive.py --window 30 --sharpe-hi 0.5
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from quantbot.features import FEATURE_COLS as BASE_FEATURES  # noqa: E402
from train_model_v3 import GBTClassifier, TreeNode  # noqa: E402
from train_and_backtest_xs import fit_pair_xs, FEATURE_COLS_XS  # noqa: E402
from stage5_audit import (  # noqa: E402
    make_super_score, load_triggers_xs,
)
from stage5b_audit import apply_regime_filters, train_ensemble  # noqa: E402

sys.modules["__main__"].TreeNode = TreeNode
ROUND_TRIP = 0.0001


# ---------------------------------------------------------------------------
@dataclass
class SizerConfig:
    window: int = 40            # last N trades — larger for stability
    cold_start_size: float = 1.0   # trust the strategy during warmup
    cold_start_n: int = 20      # trades before throttle activates
    floor: float = 0.25         # NEVER zero out — keep tasting the signal
    ceiling: float = 1.0        # never bet bigger than nominal
    metric: str = "avg"         # avg return per trade (more stable than sharpe)
    # avg-return mode thresholds
    scale_pt: float = 0.001     # +10bp/trade → full size


def compute_multiplier(recent: list[float], cfg: SizerConfig) -> float:
    """Continuous multiplier ∈ [floor, ceiling] based on rolling performance.

    - Cold-start: use cold_start_size until we have cold_start_n trades
    - After: multiplier scales linearly with recent average return.
      floor at cfg.floor (never zero — always keep tasting the signal)
      ceiling at cfg.ceiling
    - This is a *continuous* throttle rather than discrete buckets,
      which avoids whipsaw at threshold boundaries.
    """
    if len(recent) < cfg.cold_start_n:
        return cfg.cold_start_size
    w = recent[-cfg.window:]
    if cfg.metric == "sharpe":
        avg = float(np.mean(w))
        std = float(np.std(w)) + 1e-9
        # Sharpe of 0 → 0.5, Sharpe of 0.5 → 1.0
        mult = 0.5 + avg / std
    else:  # avg
        avg = float(np.mean(w))
        # Zero-return → floor+0.25; scale_pt → 1.0; negative → floor
        mult = 0.5 + avg / cfg.scale_pt * 0.5
    return float(max(cfg.floor, min(cfg.ceiling, mult)))


# ---------------------------------------------------------------------------
def simulate_adaptive(triggers: pd.DataFrame, score_col: str,
                       threshold: float, k_max: int,
                       cfg: SizerConfig,
                       carry_state: list[float] | None = None,
                       carry_equity: float = 1.0,
                       ) -> tuple[list[dict], pd.Series, list[float], float]:
    """Pooled-capital sim with adaptive per-trade sizing.

    carry_state: list of prior net_rets (used to warm up the sizer if we're
        continuing from a previous year — for chronological mode).  If None,
        the sizer starts cold.
    Returns (trades, equity_curve, ending_recent_state, ending_equity).
    """
    df = triggers.loc[triggers[score_col] >= threshold].copy()
    df = df.sort_values(["timestamp", score_col],
                          ascending=[True, False]).reset_index(drop=True)

    open_trades: list[dict] = []
    trades: list[dict] = []
    equity = float(carry_equity)
    recent: list[float] = list(carry_state) if carry_state else []

    if len(df) == 0:
        return trades, pd.Series([equity], index=[pd.Timestamp("2023-01-01")]), recent, equity

    eq_times: list[pd.Timestamp] = [pd.to_datetime(df["timestamp"].iloc[0])]
    eq_vals: list[float] = [equity]

    for _, row in df.iterrows():
        ts = pd.to_datetime(row["timestamp"])
        open_trades = [t for t in open_trades if t["exit_ts"] > ts]
        if len(open_trades) >= k_max:
            continue
        if row["symbol"] in {t["symbol"] for t in open_trades}:
            continue
        if pd.isna(row["y_ret"]) or pd.isna(row["y_bars_held"]):
            continue
        mult = compute_multiplier(recent, cfg)
        if mult <= 0:
            # Sizer throttled to zero — record decision but no trade
            continue
        bars = int(row["y_bars_held"])
        net = float(row["y_ret"]) - ROUND_TRIP
        size = mult / k_max
        equity *= (1.0 + size * net)
        trades.append({"timestamp": ts, "symbol": row["symbol"],
                        "score": float(row[score_col]),
                        "size_mult": mult, "net_ret": net,
                        "bars_held": bars,
                        "outcome": row["y_outcome"]})
        open_trades.append({"exit_ts": ts + pd.Timedelta(minutes=bars),
                              "symbol": row["symbol"]})
        recent.append(net)
        eq_times.append(ts); eq_vals.append(equity)
    return trades, pd.Series(eq_vals, index=eq_times), recent, equity


# ---------------------------------------------------------------------------
def year_stats(trades: list[dict], eq: pd.Series, year: str,
                 equity_start: float, equity_end: float) -> dict:
    if not trades:
        return {"year": year, "n": 0, "compound_year": 0.0, "ann": 0.0,
                "wr": 0.0, "max_dd": 0.0, "avg_size": 0.0}
    # Compound within-year is equity_end / equity_start - 1
    comp = (equity_end / equity_start) - 1.0 if equity_start > 0 else 0.0
    # Approximate 1-yr = 250 trading days; scale
    span_days = (eq.index[-1] - eq.index[0]).days or 1
    ann = (1.0 + comp) ** (365.0 / span_days) - 1.0 if span_days > 0 else 0.0
    wr = sum(1 for t in trades if t["outcome"] == "win") / len(trades)
    peak = eq.cummax()
    dd = (eq / peak - 1.0).min()
    avg_size = float(np.mean([t["size_mult"] for t in trades]))
    return {"year": year, "n": len(trades),
            "compound_year": float(comp), "ann": float(ann),
            "wr": float(wr), "max_dd": float(dd),
            "avg_size": avg_size}


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xs-path",   default="results/feature_matrix_v1/triggers_with_xs.pkl.gz")
    ap.add_argument("--out-dir",   default="results/stage5d_audit")
    ap.add_argument("--beta",      type=float, default=0.7)
    ap.add_argument("--alpha",     type=float, default=0.6)
    ap.add_argument("--tau",       type=float, default=0.58)
    ap.add_argument("--k",         type=int,   default=1)
    ap.add_argument("--window",    type=int,   default=40)
    ap.add_argument("--floor",     type=float, default=0.25)
    ap.add_argument("--ceiling",   type=float, default=1.0)
    ap.add_argument("--cold-start-size", type=float, default=1.0)
    ap.add_argument("--cold-start-n",    type=int,   default=20)
    ap.add_argument("--metric",    default="avg", choices=["sharpe","avg"])
    ap.add_argument("--scale-pt",  type=float, default=0.001)
    args = ap.parse_args()

    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = SizerConfig(window=args.window,
                        cold_start_size=args.cold_start_size,
                        cold_start_n=args.cold_start_n,
                        floor=args.floor,
                        ceiling=args.ceiling,
                        metric=args.metric,
                        scale_pt=args.scale_pt)

    print(f"Adaptive sizer config: window={cfg.window}  metric={cfg.metric}  "
          f"floor={cfg.floor}  ceiling={cfg.ceiling}  "
          f"cold_start={cfg.cold_start_size}@{cfg.cold_start_n}trades  "
          f"scale_pt={cfg.scale_pt}")

    df = load_triggers_xs(REPO / args.xs_path)
    print(f"Loaded {len(df):,} trigger rows")

    # ================ ROTATIONAL HOLD-OUT ================
    print(f"\n{'='*70}\n  ROTATIONAL (each hold-out starts fresh)\n{'='*70}")

    years = ["2023", "2024", "2025", "2026"]
    rot_rows = []
    yearly_eq: dict[str, pd.Series] = {}
    for hold in years:
        train_years = [y for y in years if y != hold]
        v3b, v4b, v3x, v4x = train_ensemble(df, train_years)

        te = df.loc[(df["year"] == hold) & (df["ret_5"] >= 0.01)].copy()
        te["_score"] = make_super_score(v3b, v4b, v3x, v4x, te,
                                            args.beta, args.alpha)
        te_f, _ = apply_regime_filters(te)

        trades, eq, _, eq_end = simulate_adaptive(
            te_f, "_score", args.tau, args.k, cfg,
            carry_state=None, carry_equity=1.0)
        s = year_stats(trades, eq, hold, 1.0, eq_end)
        rot_rows.append(s)
        yearly_eq[hold] = eq
        print(f"  {hold}  n={s['n']:>4}  ann={s['ann']*100:>+7.2f}%  "
              f"DD={s['max_dd']*100:>+7.2f}%  wr={s['wr']*100:.1f}%  "
              f"avg_size={s['avg_size']:.2f}")

    rot = pd.DataFrame(rot_rows)
    rot.to_csv(out_dir / "rotational_adaptive.csv", index=False)
    min_ann = rot["ann"].min(); mean_ann = rot["ann"].mean()
    n_pos = int((rot["ann"] > 0).sum())
    worst_dd = rot["max_dd"].min()
    print(f"\n  ACCEPTANCE (rotational):")
    print(f"    min-year annualized  : {min_ann*100:+.2f}%  "
          f"({'✓ ≥ 0%' if min_ann >= 0 else '✗ NEGATIVE'})")
    print(f"    mean-year annualized : {mean_ann*100:+.2f}%")
    print(f"    positive years       : {n_pos}/{len(rot)}")
    print(f"    worst drawdown       : {worst_dd*100:+.2f}%")

    # ================ CHRONOLOGICAL (deployment-mode) ================
    print(f"\n{'='*70}\n  CHRONOLOGICAL (sizer carries state 2023→2026)\n{'='*70}")
    print("  This is the actual-deployment simulation: sizer state at year")
    print("  end feeds into the next year.  Uses ONE model trained on 2023-24,")
    print("  applied to 2025-26.  Bootstrapped in-sample on 2023-24 with warm-up.")

    # Train on 2023-24, apply chronologically 2023→2026
    v3b, v4b, v3x, v4x = train_ensemble(df, ["2023", "2024"])
    chron_rows = []; chron_eq_parts = []
    running_state: list[float] = []
    running_eq = 1.0
    for y in years:
        te = df.loc[(df["year"] == y) & (df["ret_5"] >= 0.01)].copy()
        te["_score"] = make_super_score(v3b, v4b, v3x, v4x, te,
                                            args.beta, args.alpha)
        te_f, _ = apply_regime_filters(te)
        eq_start = running_eq
        trades, eq, running_state, running_eq = simulate_adaptive(
            te_f, "_score", args.tau, args.k, cfg,
            carry_state=running_state, carry_equity=running_eq)
        s = year_stats(trades, eq, y, eq_start, running_eq)
        chron_rows.append(s)
        chron_eq_parts.append(eq)
        print(f"  {y}  n={s['n']:>4}  in-year ann={s['ann']*100:>+7.2f}%  "
              f"eq={running_eq:.4f}  compound={s['compound_year']*100:>+7.2f}%  "
              f"avg_size={s['avg_size']:.2f}")

    chron = pd.DataFrame(chron_rows)
    chron.to_csv(out_dir / "chronological_adaptive.csv", index=False)
    print(f"\n  Chronological deployment simulation:")
    total_comp = running_eq - 1.0
    print(f"    total compound (3+yr) : {total_comp*100:+.2f}%")
    print(f"    per-year decomposition:")
    for r in chron_rows:
        print(f"      {r['year']}:  compound={r['compound_year']*100:>+7.2f}%  "
              f"ann={r['ann']*100:>+7.2f}%  n={r['n']}  avg_size={r['avg_size']:.2f}")
    min_year_chron = min(r["compound_year"] for r in chron_rows)
    print(f"    worst single-year compound : {min_year_chron*100:+.2f}%")

    # ================ Progression comparison ================
    print(f"\n Stage-by-stage MIN-YEAR annualized progression:")
    print(f"    Stage 5   (bare)                  : -27.42%")
    print(f"    Stage 5b  (regime filters)        : -20.02%")
    print(f"    Stage 5c  (+ regime meta-gate)    : -17.85%")
    print(f"    Stage 5d  (+ adaptive sizing)     : {min_ann*100:+.2f}%")

    # ================ Render ================
    NAVY = "#1E2761"; TEAL = "#1C7293"; GOLD = "#F5B700"
    GREEN = "#10B981"; RED = "#EF4444"; MUTED = "#64748B"; LIGHT = "#E2E8F0"
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#475569", "axes.labelcolor": "#475569",
        "xtick.color": "#475569", "ytick.color": "#475569",
    })
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

    # Left: rotational bar chart — Stage 5c vs Stage 5d
    ax = axes[0]
    # Stage 5c values (hardcoded from prior run)
    stage5c_ann = {"2023": 0.0233, "2024": -0.1785, "2025": 0.0253, "2026": 0.2311}
    xs = np.arange(len(years))
    prev = [stage5c_ann[y] * 100 for y in years]
    now  = [rot.loc[rot["year"] == y, "ann"].iloc[0] * 100 for y in years]
    ax.bar(xs - 0.22, prev, width=0.44, color=MUTED, alpha=0.75,
             label="Stage 5c (regime gate)")
    ax.bar(xs + 0.22, now, width=0.44, color=NAVY, alpha=0.95,
             label="Stage 5d (adaptive sizer)")
    for i in range(len(years)):
        ax.text(i - 0.22, prev[i] + (1 if prev[i] >= 0 else -3),
                 f"{prev[i]:+.1f}%", ha="center", fontsize=8.5, color=MUTED)
        ax.text(i + 0.22, now[i] + (1 if now[i] >= 0 else -3),
                 f"{now[i]:+.1f}%", ha="center", fontsize=8.5, color=NAVY,
                 fontweight="bold")
    ax.axhline(0, color=RED, lw=0.8, alpha=0.6)
    ax.axhline(10, color=GREEN, lw=0.5, linestyle=":", alpha=0.5)
    ax.set_xticks(xs); ax.set_xticklabels(years)
    ax.set_xlabel("Hold-out year")
    ax.set_ylabel("Annualized return (%)")
    ax.set_title("Rotational hold-out — Stage 5c vs Stage 5d",
                    fontsize=12, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, axis="y", color=LIGHT, linestyle="--", lw=0.5)

    # Right: chronological equity curve
    ax = axes[1]
    if chron_eq_parts:
        # Combine into a single continuous curve (aligned via running equity)
        combined = pd.concat(chron_eq_parts).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]
        ax.plot(combined.index, combined.values, color=NAVY, lw=2.0,
                 label=f"Deployed 2023→2026  compound={total_comp*100:+.1f}%")
    ax.axhline(1.0, color=MUTED, lw=0.7, linestyle="--", alpha=0.6)
    for i, y in enumerate(years):
        color = GREEN if chron_rows[i]["compound_year"] > 0 else RED
        ax.axvline(pd.Timestamp(f"{y}-01-01"), color=color, alpha=0.2, lw=0.8)
        ax.text(pd.Timestamp(f"{y}-06-01"), ax.get_ylim()[1] * 0.95,
                 f"{y}: {chron_rows[i]['compound_year']*100:+.1f}%",
                 ha="center", fontsize=9,
                 color=GREEN if chron_rows[i]["compound_year"] > 0 else RED,
                 fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Equity")
    ax.set_title("Chronological deployment (sizer carries state)",
                    fontsize=12, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, color=LIGHT, linestyle="--", lw=0.5)

    fig.suptitle("Stage 5d — Adaptive Position Sizing",
                    fontsize=13.5, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "audit5d_panel.png", dpi=150, bbox_inches="tight",
                 facecolor="white")
    plt.close(fig)

    # Summary
    summary = {
        "sizer_config": {
            "window": cfg.window, "metric": cfg.metric,
            "floor": cfg.floor, "ceiling": cfg.ceiling,
            "cold_start_size": cfg.cold_start_size,
            "cold_start_n": cfg.cold_start_n,
            "scale_pt": cfg.scale_pt,
        },
        "rotational": {
            "min_ann":  float(min_ann),
            "mean_ann": float(mean_ann),
            "years_positive": n_pos,
            "worst_dd": float(worst_dd),
        },
        "chronological": {
            "total_compound": float(total_comp),
            "per_year": chron_rows,
        },
        "verdict": ("DEPLOY-READY" if min_ann >= 0 and mean_ann >= 0.10
                     else "MARGINAL" if min_ann >= -0.05
                     else "NOT READY"),
    }
    with (out_dir / "audit5d_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n→ outputs in {out_dir}")


if __name__ == "__main__":
    main()

"""stage5b_audit.py — regime filters + rotational hold-out audit.

Applies the two fixes identified in Stage 5:

  F1  Skip trades when SPY 30-min ATR percentile is in the mid range
      (0.33 ≤ atr ≤ 0.66) — kills the losing chop regime
  F2  Skip trades when SPY is up ≥ +0.15% in the last 30 min
      — kills the beta-riding drift losses

Then runs the rigorous acceptance test:

  Rotational hold-out — for each year in {2023, 2024, 2025, 2026}:
      train the super-ensemble on the OTHER three years
      test on the held-out year with regime filters applied
      record annualised return

The MINIMUM year is the real robustness metric.  A deploy-ready strategy
should have min-year ≥ 0% at bare minimum, ideally ≥ 10%.

Also compares:
  - No filters, no 2024 in training (Stage 5 baseline)  → -27% on 2024
  - Filters ON, no 2024 in training                      → ?
  - Filters ON, 2024 in training                          → ?
  - Rotational hold-out on all 4 years                    → ?

USAGE
-----
    python3 stage5b_audit.py
"""
from __future__ import annotations
import argparse, json, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from quantbot.features import FEATURE_COLS as BASE_FEATURES  # noqa: E402
from train_model_v3 import GBTClassifier, TreeNode  # noqa: E402
from train_and_backtest_xs import fit_pair_xs, FEATURE_COLS_XS  # noqa: E402
from stage5_audit import (  # noqa: E402
    simulate_pooled_var, stats, make_super_score, load_triggers_xs,
)

sys.modules["__main__"].TreeNode = TreeNode


# ---------------------------------------------------------------------------
def apply_regime_filters(df: pd.DataFrame,
                          block_mid_vol: bool = True,
                          block_spy_up: bool = True,
                          spy_up_threshold: float = 0.0015,
                          vol_lo: float = 0.33,
                          vol_hi: float = 0.66) -> pd.DataFrame:
    """Return only rows where BOTH regime filters PASS (i.e. no skip)."""
    out = df.copy()
    n0 = len(out)
    if block_mid_vol and "spy_atr_pct_60" in out.columns:
        keep = ~((out["spy_atr_pct_60"] > vol_lo) &
                  (out["spy_atr_pct_60"] < vol_hi))
        out = out.loc[keep]
    n1 = len(out)
    if block_spy_up and "spy_ret_30" in out.columns:
        keep = out["spy_ret_30"] <= spy_up_threshold
        out = out.loc[keep]
    n2 = len(out)
    return out, {"before": n0, "after_vol_filter": n1, "after_spy_filter": n2}


# ---------------------------------------------------------------------------
def train_ensemble(df: pd.DataFrame, train_years: list[str]
                    ) -> tuple[GBTClassifier, ...]:
    """Return (v3b, v4b, v3x, v4x) trained on the specified years."""
    tr_b = df.loc[(df["year"].isin(train_years)) & (df["ret_5"] >= 0.0075)]
    tr_s = df.loc[(df["year"].isin(train_years)) & (df["ret_5"] >= 0.01)]
    v3b, v4b = fit_pair_xs(tr_b, tr_s, BASE_FEATURES)
    v3x, v4x = fit_pair_xs(tr_b, tr_s, FEATURE_COLS_XS)
    return v3b, v4b, v3x, v4x


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xs-path", default="results/feature_matrix_v1/triggers_with_xs.pkl.gz")
    ap.add_argument("--out-dir", default="results/stage5b_audit")
    ap.add_argument("--beta",    type=float, default=0.7)
    ap.add_argument("--alpha",   type=float, default=0.6)
    ap.add_argument("--tau",     type=float, default=0.58)
    ap.add_argument("--k",       type=int,   default=1)
    args = ap.parse_args()
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_triggers_xs(REPO / args.xs_path)
    print(f"Loaded {len(df):,} trigger rows spanning "
          f"{df['timestamp'].min().date()} → {df['timestamp'].max().date()}")

    # ===================================================================
    # Baseline: previous Stage 5 result (no filters, no 2024 in train)
    # ===================================================================
    print(f"\n{'='*70}\n  BASELINE (Stage 5 setup, no filters)\n{'='*70}")
    print("  train {2023, 2025, 2026}, test 2024, no filters")
    v3b, v4b, v3x, v4x = train_ensemble(df, ["2023", "2025", "2026"])
    te_2024 = df.loc[(df["year"] == "2024") & (df["ret_5"] >= 0.01)].copy()
    te_2024["_score"] = make_super_score(v3b, v4b, v3x, v4x, te_2024,
                                            args.beta, args.alpha)
    tr, eq = simulate_pooled_var(te_2024, "_score", args.tau, args.k, 0.0001)
    s0 = stats(tr, eq, "no-filter 2024")
    print(f"    n={s0['n']}  ann={s0['ann']*100:+.2f}%  wr={s0['wr']*100:.1f}%  "
          f"DD={s0['max_dd']*100:+.2f}%")

    # ===================================================================
    # Test regime filters (same model, filter the test set)
    # ===================================================================
    print(f"\n{'='*70}\n  APPLY REGIME FILTERS TO SAME MODEL\n{'='*70}")
    te_2024_f, cnt = apply_regime_filters(te_2024)
    print(f"  filter counts: {cnt['before']:,} → "
          f"{cnt['after_vol_filter']:,} (after mid-vol) → "
          f"{cnt['after_spy_filter']:,} (after SPY-up)  "
          f"[{cnt['after_spy_filter']/cnt['before']*100:.0f}% survive]")
    tr, eq = simulate_pooled_var(te_2024_f, "_score", args.tau, args.k, 0.0001)
    s1 = stats(tr, eq, "filter-only 2024")
    print(f"    n={s1['n']}  ann={s1['ann']*100:+.2f}%  wr={s1['wr']*100:.1f}%  "
          f"DD={s1['max_dd']*100:+.2f}%")

    # ===================================================================
    # ROTATIONAL HOLD-OUT — the definitive robustness test
    # ===================================================================
    print(f"\n{'='*70}\n  ROTATIONAL HOLD-OUT WITH FILTERS ON\n{'='*70}")
    print(f"  For each year: train on OTHER 3, test held-out year with filters.\n")

    rot_rows = []
    yearly_curves = {}
    for hold in ["2023", "2024", "2025", "2026"]:
        train_years = [y for y in ["2023","2024","2025","2026"] if y != hold]
        v3b_h, v4b_h, v3x_h, v4x_h = train_ensemble(df, train_years)

        te = df.loc[(df["year"] == hold) & (df["ret_5"] >= 0.01)].copy()
        te["_score"] = make_super_score(v3b_h, v4b_h, v3x_h, v4x_h, te,
                                           args.beta, args.alpha)
        # With filters
        te_f, _ = apply_regime_filters(te)
        tr_f, eq_f = simulate_pooled_var(te_f, "_score", args.tau, args.k, 0.0001)
        s_f = stats(tr_f, eq_f, f"{hold} filters-on")
        # Without filters (control)
        tr_nf, eq_nf = simulate_pooled_var(te, "_score", args.tau, args.k, 0.0001)
        s_nf = stats(tr_nf, eq_nf, f"{hold} no-filter")

        rot_rows.append({
            "hold_year":      hold,
            "n_no_filter":    s_nf["n"], "ann_no_filter": s_nf["ann"],
            "dd_no_filter":   s_nf["max_dd"],
            "n_with_filter":  s_f["n"],  "ann_with_filter": s_f["ann"],
            "dd_with_filter": s_f["max_dd"],
            "wr_with_filter": s_f["wr"],
        })
        yearly_curves[hold] = (eq_nf, eq_f)
        print(f"  {hold}:  no-filter  n={s_nf['n']:>4} ann={s_nf['ann']*100:>+7.2f}%  "
              f"DD={s_nf['max_dd']*100:>+7.2f}%   |"
              f"  filtered  n={s_f['n']:>4} ann={s_f['ann']*100:>+7.2f}%  "
              f"DD={s_f['max_dd']*100:>+7.2f}%  wr={s_f['wr']*100:.1f}%")

    rot = pd.DataFrame(rot_rows)
    rot.to_csv(out_dir / "rotational_holdout.csv", index=False)

    print(f"\n  ACCEPTANCE METRICS  (with regime filters):")
    min_ann = rot["ann_with_filter"].min()
    max_dd  = rot["dd_with_filter"].min()
    mean_ann = rot["ann_with_filter"].mean()
    n_positive = int((rot["ann_with_filter"] > 0).sum())
    print(f"    minimum-year annualized  : {min_ann*100:+.2f}%  "
          f"({'✓ ≥ 0%' if min_ann >= 0 else '✗ NEGATIVE'})")
    print(f"    mean-of-years annualized : {mean_ann*100:+.2f}%")
    print(f"    years with positive ann  : {n_positive}/4")
    print(f"    worst drawdown           : {max_dd*100:+.2f}%")

    # ===================================================================
    # Comparison: 2024 hold-out — filter-only, retrain+filter, no filter
    # ===================================================================
    print(f"\n{'='*70}\n  2024 HOLD-OUT ROBUSTNESS COMPARISON\n{'='*70}")
    print(f"  {'variant':<40}  {'n':>5}  {'ann':>8}  {'DD':>8}")
    print(f"  {'A. Stage 5 baseline (no filter)':<40}  {s0['n']:>5}  "
          f"{s0['ann']*100:>+7.2f}%  {s0['max_dd']*100:>+7.2f}%")
    print(f"  {'B. Add filters (same model)':<40}  {s1['n']:>5}  "
          f"{s1['ann']*100:>+7.2f}%  {s1['max_dd']*100:>+7.2f}%")
    r24 = rot.loc[rot["hold_year"] == "2024"].iloc[0]
    print(f"  {'C. Rotational (filters + retrain)':<40}  {int(r24['n_with_filter']):>5}  "
          f"{r24['ann_with_filter']*100:>+7.2f}%  {r24['dd_with_filter']*100:>+7.2f}%")

    # ===================================================================
    # Bootstrap CI on the survivor strategy
    # ===================================================================
    print(f"\n{'='*70}\n  BOOTSTRAP CI ON FILTERED 2025-26 (deploy proxy)\n{'='*70}")
    v3b, v4b, v3x, v4x = train_ensemble(df, ["2023", "2024"])
    te_2526 = df.loc[(df["year"].isin(["2025","2026"])) & (df["ret_5"] >= 0.01)].copy()
    te_2526["_score"] = make_super_score(v3b, v4b, v3x, v4x, te_2526,
                                              args.beta, args.alpha)
    te_2526_f, cnt = apply_regime_filters(te_2526)
    tr, eq = simulate_pooled_var(te_2526_f, "_score", args.tau, args.k, 0.0001)
    s_dep = stats(tr, eq, "filtered 2025-26")
    print(f"  Filtered 2025-26: n={s_dep['n']}  compound={s_dep['compound']*100:+.2f}%  "
          f"ann={s_dep['ann']*100:+.2f}%  wr={s_dep['wr']*100:.1f}%  "
          f"DD={s_dep['max_dd']*100:+.2f}%")

    trade_rets = np.array([t["net_ret"] for t in tr])
    span_days = (eq.index[-1] - eq.index[0]).days
    n_boot = 2000
    rng = np.random.default_rng(42)
    boot_ann = []; boot_dd = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(trade_rets), len(trade_rets))
        rets = trade_rets[idx]
        cum = np.cumprod(1.0 + rets)
        comp = cum[-1] - 1.0
        ann = (1.0 + comp) ** (365.0 / span_days) - 1.0
        peak = np.maximum.accumulate(cum)
        dd = (cum / peak - 1.0).min()
        boot_ann.append(ann); boot_dd.append(dd)
    boot_ann = np.array(boot_ann); boot_dd = np.array(boot_dd)
    print(f"    bootstrap mean  : {boot_ann.mean()*100:+.2f}%")
    print(f"    bootstrap std   : {boot_ann.std()*100:+.2f}%")
    print(f"    95% CI          : [{np.quantile(boot_ann,0.025)*100:+.2f}%, "
          f"{np.quantile(boot_ann,0.975)*100:+.2f}%]")
    print(f"    P(ann > 0)      : {(boot_ann > 0).mean()*100:.2f}%")
    print(f"    P(ann > 10%)    : {(boot_ann > 0.10).mean()*100:.2f}%")
    print(f"    P(ann > 15%)    : {(boot_ann > 0.15).mean()*100:.2f}%")

    # ===================================================================
    # Cost sensitivity on the filtered strategy
    # ===================================================================
    print(f"\n{'='*70}\n  COST SENSITIVITY (filtered strategy)\n{'='*70}")
    print(f"  {'round-trip':>10}  {'n':>5}  {'ann':>8}  {'DD':>8}")
    cost_rows = []
    for cost_bps in (1, 2, 3, 5, 7, 10):
        rt = cost_bps / 10000.0
        tr, eq = simulate_pooled_var(te_2526_f, "_score",
                                        args.tau, args.k, rt)
        s = stats(tr, eq, f"cost={cost_bps}bp")
        cost_rows.append({**s, "cost_bps": cost_bps})
        print(f"  {cost_bps:>7}bp    {s['n']:>4}  "
              f"{s['ann']*100:>+7.2f}%  {s['max_dd']*100:>+7.2f}%")
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(out_dir / "cost_sensitivity_filtered.csv", index=False)
    positive = cost_df.loc[cost_df["ann"] > 0]
    break_even = positive["cost_bps"].max() if len(positive) else 0
    print(f"    break-even cost : {break_even} bp round-trip")

    # ===================================================================
    # Render 3-panel chart
    # ===================================================================
    NAVY = "#1E2761"; TEAL = "#1C7293"; GOLD = "#F5B700"
    GREEN = "#10B981"; RED = "#EF4444"; MUTED = "#64748B"; LIGHT = "#E2E8F0"
    PURPLE = "#7C3AED"
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#475569", "axes.labelcolor": "#475569",
        "xtick.color": "#475569", "ytick.color": "#475569",
    })
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))

    # Panel 1: rotational hold-out bar chart
    ax = axes[0]
    years = rot["hold_year"].tolist()
    xs = np.arange(len(years))
    ax.bar(xs - 0.20, rot["ann_no_filter"] * 100, width=0.40,
             color=MUTED, alpha=0.7, label="no filters")
    ax.bar(xs + 0.20, rot["ann_with_filter"] * 100, width=0.40,
             color=NAVY, alpha=0.9, label="filters ON")
    for i, y in enumerate(years):
        ax.text(i - 0.20, rot["ann_no_filter"].iloc[i] * 100 + 1,
                 f"{rot['ann_no_filter'].iloc[i]*100:+.1f}%",
                 ha="center", fontsize=8.5, color=MUTED)
        ax.text(i + 0.20, rot["ann_with_filter"].iloc[i] * 100 + 1,
                 f"{rot['ann_with_filter'].iloc[i]*100:+.1f}%",
                 ha="center", fontsize=8.5, color=NAVY, fontweight="bold")
    ax.axhline(0, color=RED, lw=0.8, alpha=0.6)
    ax.axhline(15, color=GREEN, lw=0.5, linestyle=":", alpha=0.5)
    ax.set_xticks(xs); ax.set_xticklabels(years)
    ax.set_xlabel("Hold-out year")
    ax.set_ylabel("Annualized return (%)")
    ax.set_title("T4: Rotational hold-out per year",
                    fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, axis="y", color=LIGHT, linestyle="--", lw=0.5)

    # Panel 2: bootstrap CI on filtered strategy
    ax = axes[1]
    ax.hist(boot_ann * 100, bins=40, color=TEAL, alpha=0.7, edgecolor="white")
    ax.axvline(s_dep["ann"] * 100, color=NAVY, lw=2.0,
                label=f"observed = {s_dep['ann']*100:+.1f}%")
    ax.axvline(np.quantile(boot_ann, 0.025) * 100, color=GOLD, lw=1.2, linestyle="--",
                label=f"95% CI [{np.quantile(boot_ann,0.025)*100:+.1f}%, "
                      f"{np.quantile(boot_ann,0.975)*100:+.1f}%]")
    ax.axvline(np.quantile(boot_ann, 0.975) * 100, color=GOLD, lw=1.2, linestyle="--")
    ax.axvline(0, color=RED, lw=0.7, alpha=0.5)
    ax.set_xlabel("Annualized return (%)")
    ax.set_ylabel("Frequency")
    ax.set_title("T3: Bootstrap CI (filtered)",
                    fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, axis="y", color=LIGHT, linestyle="--", lw=0.5)

    # Panel 3: 2024 comparison
    ax = axes[2]
    # Get the three 2024 equity curves
    eq_nf_2024, eq_f_same_2024 = yearly_curves["2024"]
    # eq_nf_2024 is from rotational (retrained) so shows the FIXED model on 2024
    ax.plot(eq_nf_2024.index, eq_nf_2024.values, color=MUTED, lw=1.5,
             label=f"C. No filters, retrained  {(eq_nf_2024.iloc[-1]-1)*100:+.1f}%")
    ax.plot(eq_f_same_2024.index, eq_f_same_2024.values, color=NAVY, lw=2.3,
             label=f"D. Filters + retrained  {(eq_f_same_2024.iloc[-1]-1)*100:+.1f}%")
    ax.axhline(1.0, color=MUTED, lw=0.7, linestyle="--", alpha=0.6)
    ax.set_xlabel("Trade timestamp (2024)")
    ax.set_ylabel("Equity")
    ax.set_title("T1b: 2024 hold-out — after fixes",
                    fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, color=LIGHT, linestyle="--", lw=0.5)

    fig.suptitle("Stage 5b Robustness Audit — After Regime Filters + Retraining",
                    fontsize=13.5, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "audit5b_panel.png", dpi=150, bbox_inches="tight",
                 facecolor="white")
    plt.close(fig)

    # Save summary
    summary = {
        "regime_filters_on":           True,
        "acceptance_min_year_ann":     float(min_ann),
        "acceptance_mean_year_ann":    float(mean_ann),
        "acceptance_years_positive":   n_positive,
        "acceptance_worst_dd":         float(max_dd),
        "deploy_proxy_ann":            float(s_dep["ann"]),
        "deploy_proxy_bootstrap_p05":  float(np.quantile(boot_ann, 0.025)),
        "deploy_proxy_bootstrap_p95":  float(np.quantile(boot_ann, 0.975)),
        "deploy_proxy_p_positive":     float((boot_ann > 0).mean()),
        "deploy_proxy_p_over_10pct":   float((boot_ann > 0.10).mean()),
        "break_even_cost_bps":         int(break_even),
        "rotational_holdout":          rot_rows,
    }
    with (out_dir / "audit5b_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n→ outputs in {out_dir}")

    verdict = ("✓ DEPLOY-READY" if min_ann >= 0 and mean_ann >= 0.10
                else "◐ MARGINAL" if min_ann >= -0.05
                else "✗ NOT READY")
    print(f"\nVERDICT: {verdict}")
    print(f"  min-year ann: {min_ann*100:+.2f}%  |  "
          f"mean ann: {mean_ann*100:+.2f}%  |  "
          f"P(deploy > 10%): {(boot_ann > 0.10).mean()*100:.1f}%")


if __name__ == "__main__":
    main()

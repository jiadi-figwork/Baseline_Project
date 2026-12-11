"""stage5_audit.py — robustness audit of the +27.87% strategy.

Three tests, each of which could kill or validate the strategy:

  T1  Adversarial 2024 hold-out
      Retrain super-ensemble on {2023, 2025, 2026}, test on 2024 (the
      chop year the model has never seen).  If the strategy holds up,
      that's real robustness evidence.  If it collapses, 2025-26 was
      a lucky test period.

  T2  Trading-cost sensitivity
      Sweep round-trip cost from 1bp (backtest assumption) to 15bp.
      Report where the strategy hits break-even.

  T3  Bootstrap CI on the +27.87% number
      Trade-level resample with pooled compounding (K=1).  Reports 95%
      CI on annualised return.  Also breaks out per-regime performance
      based on SPY 30-min ATR percentile at trade time.

USAGE
-----
    python3 stage5_audit.py
"""
from __future__ import annotations
import argparse, sys, time, pickle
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

sys.modules["__main__"].TreeNode = TreeNode


# ---------------------------------------------------------------------------
def load_triggers_xs(path: Path) -> pd.DataFrame:
    df = pd.read_pickle(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["year"] = df["year"].astype(str)
    return df


def simulate_pooled_var(triggers: pd.DataFrame, score_col: str,
                          threshold: float, k_max: int,
                          round_trip: float) -> tuple[list, pd.Series]:
    """Pooled-capital sim with configurable round-trip cost."""
    df = triggers.loc[triggers[score_col] >= threshold].copy()
    df = df.sort_values(["timestamp", score_col],
                          ascending=[True, False]).reset_index(drop=True)
    open_trades: list[dict] = []
    trades = []
    equity = 1.0
    eq_times = [df["timestamp"].iloc[0] if len(df) else pd.Timestamp("2024-01-01")]
    eq_vals = [1.0]
    for _, row in df.iterrows():
        ts = row["timestamp"]
        open_trades = [t for t in open_trades if t["exit_ts"] > ts]
        if len(open_trades) >= k_max:
            continue
        if row["symbol"] in {t["symbol"] for t in open_trades}:
            continue
        if pd.isna(row["y_ret"]) or pd.isna(row["y_bars_held"]):
            continue
        bars = int(row["y_bars_held"])
        net = float(row["y_ret"]) - round_trip
        equity *= (1.0 + (1.0 / k_max) * net)
        trades.append({"timestamp": ts, "symbol": row["symbol"],
                        "score": float(row[score_col]),
                        "net_ret": net, "gross_ret": float(row["y_ret"]),
                        "bars_held": bars, "outcome": row["y_outcome"]})
        open_trades.append({"exit_ts": ts + pd.Timedelta(minutes=bars),
                              "symbol": row["symbol"]})
        eq_times.append(ts); eq_vals.append(equity)
    return trades, pd.Series(eq_vals, index=eq_times)


def stats(trades: list, eq: pd.Series, label: str) -> dict:
    if not trades or eq.empty:
        return {"label": label, "n": 0, "compound": 0.0, "ann": 0.0,
                "wr": 0.0, "max_dd": 0.0}
    span = (eq.index[-1] - eq.index[0]).days or 1
    compound = float(eq.iloc[-1] - 1.0)
    ann = (1.0 + compound) ** (365.0 / span) - 1.0 if span > 0 else 0.0
    wr = sum(1 for t in trades if t["outcome"] == "win") / len(trades)
    peak = eq.cummax()
    dd = (eq / peak - 1.0)
    return {"label": label, "n": len(trades),
            "compound": compound, "ann": float(ann),
            "wr": wr, "max_dd": float(dd.min())}


# ---------------------------------------------------------------------------
def make_super_score(v3b, v4b, v3x, v4x, df: pd.DataFrame,
                       beta: float = 0.7, alpha: float = 0.6) -> np.ndarray:
    """Reproduce the winning super-ensemble score for any DataFrame."""
    Xb = df[BASE_FEATURES     ].to_numpy()
    Xx = df[FEATURE_COLS_XS   ].to_numpy()
    p_base = alpha * v3b.predict_proba(Xb) + (1 - alpha) * v4b.predict_proba(Xb)
    p_xs   = alpha * v3x.predict_proba(Xx) + (1 - alpha) * v4x.predict_proba(Xx)
    return (1 - beta) * p_base + beta * p_xs


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xs-path", default="results/feature_matrix_v1/triggers_with_xs.pkl.gz")
    ap.add_argument("--out-dir", default="results/stage5_audit")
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

    # =====================================================================
    # T1: Adversarial 2024 hold-out
    # =====================================================================
    print(f"\n{'='*70}\n  T1: ADVERSARIAL 2024 HOLD-OUT\n{'='*70}")
    print("  Train on {2023, 2025, 2026}, test on 2024 (unseen chop year)")

    tr_broad_adv = df.loc[(df["year"].isin(["2023","2025","2026"])) & (df["ret_5"] >= 0.0075)]
    tr_spec_adv  = df.loc[(df["year"].isin(["2023","2025","2026"])) & (df["ret_5"] >= 0.01)]
    te_spec_adv  = df.loc[(df["year"] == "2024") & (df["ret_5"] >= 0.01)].copy()
    print(f"  train_broad={len(tr_broad_adv):,}  train_spec={len(tr_spec_adv):,}  "
          f"test_2024={len(te_spec_adv):,}")

    print(f"  fitting BASE + XS pairs on non-2024 data...")
    v3b_a, v4b_a = fit_pair_xs(tr_broad_adv, tr_spec_adv, BASE_FEATURES)
    v3x_a, v4x_a = fit_pair_xs(tr_broad_adv, tr_spec_adv, FEATURE_COLS_XS)
    te_spec_adv["_score"] = make_super_score(v3b_a, v4b_a, v3x_a, v4x_a,
                                                te_spec_adv, args.beta, args.alpha)

    tr, eq = simulate_pooled_var(te_spec_adv, "_score", args.tau, args.k, 0.0001)
    s_adv = stats(tr, eq, "2024 hold-out (super-ensemble)")
    print(f"\n  2024 hold-out result:")
    print(f"    n={s_adv['n']:,}  compound={s_adv['compound']*100:+.2f}%  "
          f"ann={s_adv['ann']*100:+.2f}%  wr={s_adv['wr']*100:.1f}%  "
          f"DD={s_adv['max_dd']*100:+.2f}%")

    # Also baseline (no model) on 2024 for context
    te_broad_adv = df.loc[(df["year"] == "2024") & (df["ret_5"] >= 0.0075)].copy()
    te_broad_adv["_score"] = 0.0
    tr_b, eq_b = simulate_pooled_var(te_broad_adv, "_score", -1.0, 2, 0.0001)
    s_adv_base = stats(tr_b, eq_b, "2024 baseline (no model, X=0.75%)")
    print(f"  2024 baseline (X=0.75%, no model):")
    print(f"    n={s_adv_base['n']:,}  compound={s_adv_base['compound']*100:+.2f}%  "
          f"ann={s_adv_base['ann']*100:+.2f}%  DD={s_adv_base['max_dd']*100:+.2f}%")

    lift = s_adv["ann"] - s_adv_base["ann"]
    print(f"\n  → 2024 lift vs baseline: {lift*100:+.2f}pp  "
          f"({'✓ POSITIVE' if lift > 0 else '✗ NEGATIVE'})")

    # =====================================================================
    # T2: Trading-cost sensitivity  (on the original 2025-26 test)
    # =====================================================================
    print(f"\n{'='*70}\n  T2: TRADING-COST SENSITIVITY\n{'='*70}")
    print("  Sweep round-trip cost on the +27.87% 2025-26 strategy.")

    # Retrain the original super-ensemble (train 2023-24, test 2025-26)
    tr_b_std = df.loc[(df["year"].isin(["2023","2024"])) & (df["ret_5"] >= 0.0075)]
    tr_s_std = df.loc[(df["year"].isin(["2023","2024"])) & (df["ret_5"] >= 0.01)]
    te_s_std = df.loc[(df["year"].isin(["2025","2026"])) & (df["ret_5"] >= 0.01)].copy()
    v3b, v4b = fit_pair_xs(tr_b_std, tr_s_std, BASE_FEATURES)
    v3x, v4x = fit_pair_xs(tr_b_std, tr_s_std, FEATURE_COLS_XS)
    te_s_std["_score"] = make_super_score(v3b, v4b, v3x, v4x, te_s_std,
                                             args.beta, args.alpha)

    print(f"\n  {'round-trip':>10}  {'as bps':>7}  {'n':>5}  {'ann':>8}  "
          f"{'wr':>6}  {'maxDD':>8}  {'per-trade':>10}")
    cost_rows = []
    for cost_bps in (1, 2, 3, 5, 7, 10, 15, 20):
        rt = cost_bps / 10000.0
        tr, eq = simulate_pooled_var(te_s_std, "_score", args.tau, args.k, rt)
        s = stats(tr, eq, f"cost={cost_bps}bp")
        avg_net = np.mean([t["net_ret"] for t in tr]) * 1e4 if tr else 0.0
        cost_rows.append({**s, "cost_bps": cost_bps, "avg_bps": avg_net})
        print(f"  {cost_bps:>7}bp   {cost_bps:>7}    {s['n']:>5,}  "
              f"{s['ann']*100:>+7.2f}%  {s['wr']*100:>5.1f}%  "
              f"{s['max_dd']*100:>+7.2f}%  {avg_net:>+8.1f}bp")
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(out_dir / "cost_sensitivity.csv", index=False)

    # Break-even cost
    positive = cost_df.loc[cost_df["ann"] > 0]
    if len(positive):
        break_even = positive["cost_bps"].max()
        print(f"\n  Break-even round-trip cost: {break_even}bp "
              f"(strategy still profitable up to that level)")

    # =====================================================================
    # T3: Bootstrap CI + regime analysis
    # =====================================================================
    print(f"\n{'='*70}\n  T3: BOOTSTRAP CI + REGIME ANALYSIS\n{'='*70}")

    # Re-simulate at production cost (1bp) to get the trade series
    trades, eq = simulate_pooled_var(te_s_std, "_score", args.tau, args.k, 0.0001)
    s_orig = stats(trades, eq, "original")
    print(f"  Original: n={s_orig['n']:,}  ann={s_orig['ann']*100:+.2f}%  "
          f"compound={s_orig['compound']*100:+.2f}%  DD={s_orig['max_dd']*100:+.2f}%")

    trade_rets = np.array([t["net_ret"] for t in trades])
    span_days = (eq.index[-1] - eq.index[0]).days
    n_boot = 2000
    rng = np.random.default_rng(42)
    boot_ann = []; boot_dd = []
    for _ in range(n_boot):
        # trade-level bootstrap: draw N trades with replacement
        idx = rng.integers(0, len(trade_rets), len(trade_rets))
        rets = trade_rets[idx]
        # Compound (K=1 → size = 1.0)
        cumulative = np.cumprod(1.0 + rets)
        compound = cumulative[-1] - 1.0
        ann = (1.0 + compound) ** (365.0 / span_days) - 1.0
        peak = np.maximum.accumulate(cumulative)
        dd = (cumulative / peak - 1.0).min()
        boot_ann.append(ann); boot_dd.append(dd)
    boot_ann = np.array(boot_ann); boot_dd = np.array(boot_dd)

    print(f"\n  Bootstrap ({n_boot} resamples of {len(trade_rets):,} trades):")
    print(f"    annualized return")
    print(f"      mean            {boot_ann.mean()*100:>+7.2f}%")
    print(f"      std             {boot_ann.std()*100:>+7.2f}%")
    print(f"      95% CI          [{np.quantile(boot_ann,0.025)*100:>+.2f}%, "
          f"{np.quantile(boot_ann,0.975)*100:>+.2f}%]")
    print(f"      P(ann > 0)      {(boot_ann > 0).mean()*100:>7.2f}%")
    print(f"      P(ann > 15%)    {(boot_ann > 0.15).mean()*100:>7.2f}%")
    print(f"      P(ann > 20%)    {(boot_ann > 0.20).mean()*100:>7.2f}%")
    print(f"    max drawdown")
    print(f"      mean            {boot_dd.mean()*100:>+7.2f}%")
    print(f"      95% CI          [{np.quantile(boot_dd,0.025)*100:>+.2f}%, "
          f"{np.quantile(boot_dd,0.975)*100:>+.2f}%]")

    # Save bootstrap distributions
    pd.DataFrame({"ann": boot_ann, "max_dd": boot_dd}).to_csv(
        out_dir / "bootstrap_distribution.csv", index=False)

    # ----- Regime analysis -----
    print(f"\n  Regime breakdown  (SPY 30-min ATR percentile at trade time):")
    # Attach spy_atr_pct_60 to trades via the feature matrix
    tdf = pd.DataFrame(trades)
    tdf["timestamp"] = pd.to_datetime(tdf["timestamp"])
    # Join with test_spec_std to get spy_atr_pct_60 etc.
    key_cols = ["timestamp", "symbol", "spy_atr_pct_60",
                  "universe_breadth_30", "spy_ret_30"]
    keys_ok = [c for c in key_cols if c in te_s_std.columns]
    lookup = te_s_std[keys_ok].copy()
    tdf = tdf.merge(lookup, on=["timestamp", "symbol"], how="left")

    # 3 regimes by SPY ATR percentile
    tdf["vol_regime"] = pd.cut(tdf["spy_atr_pct_60"],
                                    bins=[-0.01, 0.33, 0.66, 1.01],
                                    labels=["low_vol", "mid_vol", "high_vol"])
    # 3 regimes by SPY direction (30-min return)
    tdf["dir_regime"] = pd.cut(tdf["spy_ret_30"],
                                    bins=[-1.0, -0.002, 0.002, 1.0],
                                    labels=["spy_down", "spy_flat", "spy_up"])

    def _regime_stats(g):
        n = len(g)
        wr = (g["outcome"] == "win").mean()
        avg = g["net_ret"].mean() * 1e4
        return pd.Series({"n": n, "win_rate": wr, "avg_bps": avg,
                            "compound": (1 + g["net_ret"]).prod() - 1})

    print(f"\n  By SPY volatility regime:")
    print(f"    {'regime':<12}  {'n':>5}  {'wr':>6}  {'avg_bps':>9}  {'compound':>9}")
    for r, g in tdf.groupby("vol_regime", observed=True):
        s = _regime_stats(g)
        print(f"    {str(r):<12}  {int(s['n']):>5}  "
              f"{s['win_rate']*100:>5.1f}%  {s['avg_bps']:>+7.1f}bp  "
              f"{s['compound']*100:>+7.2f}%")

    print(f"\n  By SPY direction (last 30 min):")
    print(f"    {'regime':<12}  {'n':>5}  {'wr':>6}  {'avg_bps':>9}  {'compound':>9}")
    for r, g in tdf.groupby("dir_regime", observed=True):
        s = _regime_stats(g)
        print(f"    {str(r):<12}  {int(s['n']):>5}  "
              f"{s['win_rate']*100:>5.1f}%  {s['avg_bps']:>+7.1f}bp  "
              f"{s['compound']*100:>+7.2f}%")

    tdf.to_csv(out_dir / "trades_with_regime.csv", index=False)

    # ----- Render 3-panel chart -----
    print(f"\nRendering audit chart...")
    NAVY = "#1E2761"; TEAL = "#1C7293"; GOLD = "#F5B700"
    GREEN = "#10B981"; RED = "#EF4444"; MUTED = "#64748B"; LIGHT = "#E2E8F0"
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#475569", "axes.labelcolor": "#475569",
        "xtick.color": "#475569", "ytick.color": "#475569",
    })
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: bootstrap ann distribution
    ax = axes[0]
    ax.hist(boot_ann * 100, bins=40, color=TEAL, alpha=0.7, edgecolor="white")
    ax.axvline(s_orig["ann"] * 100, color=NAVY, lw=2.0, label=f"observed = {s_orig['ann']*100:+.1f}%")
    ax.axvline(np.quantile(boot_ann, 0.025) * 100, color=GOLD, lw=1.2, linestyle="--",
                label=f"95% CI [{np.quantile(boot_ann,0.025)*100:.1f}%, {np.quantile(boot_ann,0.975)*100:.1f}%]")
    ax.axvline(np.quantile(boot_ann, 0.975) * 100, color=GOLD, lw=1.2, linestyle="--")
    ax.axvline(0, color=RED, lw=0.7, alpha=0.5)
    ax.set_xlabel("Annualized return (%)")
    ax.set_ylabel("Frequency")
    ax.set_title("T3: Bootstrap CI on annualized return",
                    fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
    ax.grid(True, axis="y", color=LIGHT, linestyle="--", lw=0.5)

    # Panel 2: cost sensitivity
    ax = axes[1]
    ax.plot(cost_df["cost_bps"], cost_df["ann"] * 100, "o-",
             color=NAVY, lw=2.0, markersize=7)
    ax.axhline(0, color=RED, lw=0.7, alpha=0.5)
    ax.axhline(15, color=GOLD, lw=0.5, linestyle=":", alpha=0.6)
    ax.axhline(20, color=GREEN, lw=0.5, linestyle=":", alpha=0.6)
    for _, r in cost_df.iterrows():
        ax.text(r["cost_bps"], r["ann"] * 100 + 1.5,
                 f"{r['ann']*100:+.1f}%", ha="center", fontsize=8,
                 color=NAVY)
    ax.set_xlabel("Round-trip cost (basis points)")
    ax.set_ylabel("Annualized return (%)")
    ax.set_title("T2: Sensitivity to trading costs",
                    fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax.grid(True, color=LIGHT, linestyle="--", lw=0.5)

    # Panel 3: 2024 adversarial equity curve
    ax = axes[2]
    tr_a, eq_a = simulate_pooled_var(te_spec_adv, "_score",
                                        args.tau, args.k, 0.0001)
    te_broad_adv = df.loc[(df["year"] == "2024") & (df["ret_5"] >= 0.0075)].copy()
    te_broad_adv["_score"] = 0.0
    tr_ba, eq_ba = simulate_pooled_var(te_broad_adv, "_score", -1.0, 2, 0.0001)
    ax.plot(eq_ba.index, eq_ba.values, color=MUTED, lw=1.5,
             label=f"Baseline (X=0.75%, no model)  {(eq_ba.iloc[-1]-1)*100:+.1f}%")
    ax.plot(eq_a.index, eq_a.values, color=NAVY, lw=2.2,
             label=f"Super-ensemble (K=1, τ={args.tau})  {(eq_a.iloc[-1]-1)*100:+.1f}%")
    ax.axhline(1.0, color=MUTED, lw=0.7, linestyle="--", alpha=0.6)
    ax.set_xlabel("Trade timestamp (2024)")
    ax.set_ylabel("Equity")
    ax.set_title("T1: 2024 adversarial hold-out",
                    fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="best", fontsize=9, framealpha=0.95)
    ax.grid(True, color=LIGHT, linestyle="--", lw=0.5)

    fig.suptitle("Stage 5 Robustness Audit — Super-Ensemble Strategy",
                    fontsize=13.5, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "audit_panel.png", dpi=150, bbox_inches="tight",
                 facecolor="white")
    plt.close(fig)

    # Save summary
    audit_summary = {
        "T1_2024_adversarial_ann":       float(s_adv["ann"]),
        "T1_2024_adversarial_compound":  float(s_adv["compound"]),
        "T1_2024_adversarial_n":         int(s_adv["n"]),
        "T1_2024_adversarial_wr":        float(s_adv["wr"]),
        "T1_2024_adversarial_dd":        float(s_adv["max_dd"]),
        "T1_2024_baseline_ann":          float(s_adv_base["ann"]),
        "T2_break_even_cost_bps":        int(break_even) if len(positive) else None,
        "T3_observed_ann":               float(s_orig["ann"]),
        "T3_bootstrap_mean_ann":         float(boot_ann.mean()),
        "T3_bootstrap_std_ann":          float(boot_ann.std()),
        "T3_bootstrap_p05_ann":          float(np.quantile(boot_ann, 0.025)),
        "T3_bootstrap_p95_ann":          float(np.quantile(boot_ann, 0.975)),
        "T3_bootstrap_p_positive":       float((boot_ann > 0).mean()),
        "T3_bootstrap_p_over_20pct":     float((boot_ann > 0.20).mean()),
    }
    import json
    with (out_dir / "audit_summary.json").open("w") as f:
        json.dump(audit_summary, f, indent=2)
    print(f"\n→ outputs in {out_dir}")


if __name__ == "__main__":
    main()

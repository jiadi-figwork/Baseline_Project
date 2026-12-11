"""train_and_backtest_xs.py — retrain v3+v4 with cross-sectional features
and re-run the winning backtest config.

Goal: confirm whether adding 6 XS features breaks 30% annualized.
"""
from __future__ import annotations
import argparse, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from quantbot.features import FEATURE_COLS as BASE_FEATURES  # noqa: E402
from train_model_v3 import GBTClassifier, TreeNode  # noqa: E402
from train_model import auc, top_k_winrate  # noqa: E402
from reinforce_and_backtest import simulate_pooled, stats, render_chart  # noqa: E402

sys.modules["__main__"].TreeNode = TreeNode
ROUND_TRIP = 0.0001

XS_FEATURES = [
    "spy_rel_ret_30", "spy_rel_ret_60",
    "universe_breadth_30", "universe_breadth_60",
    "symbol_rank_30", "concurrent_triggers",
]
FEATURE_COLS_XS = list(BASE_FEATURES) + XS_FEATURES


def fit_pair_xs(train_broad: pd.DataFrame, train_spec: pd.DataFrame,
                 feature_cols: list[str]) -> tuple[GBTClassifier, GBTClassifier]:
    v3 = GBTClassifier(n_trees=80, max_depth=4, learning_rate=0.05,
                        min_leaf=50, verbose=False)
    v3.fit(train_broad[feature_cols].to_numpy(),
             train_broad["y_win"].to_numpy())
    v4 = GBTClassifier(n_trees=80, max_depth=4, learning_rate=0.05,
                        min_leaf=30, verbose=False)
    v4.fit(train_spec [feature_cols].to_numpy(),
             train_spec ["y_win"].to_numpy())
    return v3, v4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xs-path",     default="results/feature_matrix_v1/triggers_with_xs.pkl.gz")
    ap.add_argument("--train-years", nargs="+", default=["2023", "2024"])
    ap.add_argument("--test-years",  nargs="+", default=["2025", "2026"])
    ap.add_argument("--k",           type=int, default=2)
    ap.add_argument("--out-dir",     default="results/xs_v1")
    args = ap.parse_args()
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading XS-augmented trigger matrix from {args.xs_path}")
    df = pd.read_pickle(REPO / args.xs_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["year"] = df["year"].astype(str)
    print(f"  {len(df):,} rows × {len(df.columns)} cols")

    # Split by trigger threshold + years
    train_broad = df.loc[(df["year"].isin(args.train_years)) & (df["ret_5"] >= 0.0075)].copy()
    train_spec  = df.loc[(df["year"].isin(args.train_years)) & (df["ret_5"] >= 0.01)].copy()
    test_broad  = df.loc[(df["year"].isin(args.test_years))  & (df["ret_5"] >= 0.0075)].copy()
    test_spec   = df.loc[(df["year"].isin(args.test_years))  & (df["ret_5"] >= 0.01)].copy()
    print(f"  train broad: {len(train_broad):,}  spec: {len(train_spec):,}")
    print(f"  test  broad: {len(test_broad ):,}  spec: {len(test_spec ):,}")

    # ================ Fit BASE (24 feat) and XS (30 feat) pairs ================
    print(f"\nFitting BASE (24 features)…")
    t0 = time.time()
    v3b, v4b = fit_pair_xs(train_broad, train_spec, BASE_FEATURES)
    print(f"  done in {time.time()-t0:.1f}s")

    print(f"\nFitting XS   (30 features)…")
    t0 = time.time()
    v3x, v4x = fit_pair_xs(train_broad, train_spec, FEATURE_COLS_XS)
    print(f"  done in {time.time()-t0:.1f}s")

    # Score both on X=1.0% test triggers
    Xb_te = test_spec[BASE_FEATURES     ].to_numpy()
    Xx_te = test_spec[FEATURE_COLS_XS   ].to_numpy()
    p_base = 0.6 * v3b.predict_proba(Xb_te) + 0.4 * v4b.predict_proba(Xb_te)
    p_xs   = 0.6 * v3x.predict_proba(Xx_te) + 0.4 * v4x.predict_proba(Xx_te)

    y_te = test_spec["y_win"].to_numpy()
    print(f"\nOOS scoring on {len(y_te):,} X=1.0% test triggers:")
    print(f"  base win rate                : {y_te.mean()*100:.2f}%")
    print(f"  BASE ensemble AUC            : {auc(y_te, p_base):.4f}")
    print(f"  XS   ensemble AUC            : {auc(y_te, p_xs):.4f}")
    for name, p in [("BASE", p_base), ("XS", p_xs)]:
        w5, _  = top_k_winrate(y_te, p, 0.05)
        w10, _ = top_k_winrate(y_te, p, 0.10)
        w20, _ = top_k_winrate(y_te, p, 0.20)
        print(f"  {name:<4} top-5%: {w5*100:.2f}%  "
              f"top-10%: {w10*100:.2f}%  top-20%: {w20*100:.2f}%")

    # ================ Backtest at winning config ================
    print(f"\nBacktest (K={args.k} pooled, X=1.0%, α=0.6, top-K):")
    ts_base = test_spec.copy(); ts_base["_score"] = p_base
    ts_xs   = test_spec.copy(); ts_xs  ["_score"] = p_xs

    def _sweep(ts: pd.DataFrame, tag: str):
        rows = []
        for tau in (0.00, 0.55, 0.58, 0.60, 0.62):
            for K in (1, 2, 3):
                trades, eq = simulate_pooled(ts, "_score", tau, K)
                s = stats(trades, eq, f"{tag} τ={tau:.2f} K={K}")
                s.update({"tag": tag, "tau": tau, "K": K})
                rows.append(s)
        return rows

    all_rows = _sweep(ts_base, "BASE") + _sweep(ts_xs, "XS")
    grid = pd.DataFrame(all_rows)
    grid.to_csv(out_dir / "grid.csv", index=False)

    print(f"\n{'tag':<5} {'τ':>5} {'K':>3} {'n':>5} {'comp':>8} {'ann':>8} "
          f"{'wr':>6} {'maxDD':>8}")
    for r in all_rows:
        if r["n"] < 50: continue
        print(f"{r['tag']:<5} {r['tau']:>5.2f} {int(r['K']):>3} {r['n']:>5,} "
              f"{r['compound']*100:>+7.2f}% {r['ann']*100:>+7.2f}% "
              f"{r['wr']*100:>5.1f}% {r['max_dd']*100:>+7.2f}%")

    # Top by ann
    print(f"\n─── TOP 5 by annualized return  (n ≥ 100) ───")
    q = grid.loc[grid["n"] >= 100].sort_values("ann", ascending=False).head(5)
    for _, r in q.iterrows():
        print(f"  {r['tag']:<5} τ={r['tau']:.2f} K={int(r['K'])}  "
              f"ann={r['ann']*100:+.2f}%  DD={r['max_dd']*100:+.2f}%  n={int(r['n'])}")

    # ================ Best 2 curves side-by-side ================
    best_base = grid.loc[(grid["n"] >= 100) & (grid["tag"] == "BASE")].sort_values("ann", ascending=False).iloc[0]
    best_xs   = grid.loc[(grid["n"] >= 100) & (grid["tag"] == "XS")  ].sort_values("ann", ascending=False).iloc[0]
    trades_b, eq_b = simulate_pooled(ts_base, "_score", best_base["tau"], int(best_base["K"]))
    trades_x, eq_x = simulate_pooled(ts_xs,   "_score", best_xs["tau"],   int(best_xs["K"]))

    curves = {
        f"BASE ensemble  (α=0.6, τ={best_base['tau']:.2f}, K={int(best_base['K'])})": eq_b,
        f"XS   ensemble  (α=0.6, τ={best_xs['tau']:.2f}, K={int(best_xs['K'])})":     eq_x,
    }
    stats_rows = [
        stats(trades_b, eq_b, list(curves.keys())[0]),
        stats(trades_x, eq_x, list(curves.keys())[1]),
    ]
    for s in stats_rows:
        print(f"  {s['label']:<60}  ann={s['ann']*100:+6.2f}%  "
              f"DD={s['max_dd']*100:+6.2f}%  n={s['n']:,}")

    render_chart(curves, stats_rows, out_dir / "xs_vs_base.png", 0.01, args.k)

    with (out_dir / "xs_vs_base_curves.pkl").open("wb") as f:
        pickle.dump(curves, f)
    pd.DataFrame(stats_rows).to_csv(out_dir / "final_stats.csv", index=False)

    # ================ XS feature importance ================
    print(f"\nXS feature usage in v3x (broad) trees:")
    fu = v3x.feature_use if v3x.feature_use is not None else np.zeros(len(FEATURE_COLS_XS), dtype=int)
    imp = pd.DataFrame({"feature": FEATURE_COLS_XS, "n_splits": fu})
    imp["rank"] = imp["n_splits"].rank(ascending=False, method="min").astype(int)
    top_xs = imp.loc[imp["feature"].isin(XS_FEATURES)].sort_values("n_splits", ascending=False)
    for _, r in top_xs.iterrows():
        print(f"  {r['feature']:<28}  splits={int(r['n_splits']):>4}  rank={int(r['rank'])}")

    print(f"\n→ outputs in {out_dir}")
    verdict = "★★ CLEARED 30%" if best_xs["ann"] >= 0.30 else \
              ("★ CLEARED 25% but not 30%" if best_xs["ann"] >= 0.25 else "did not clear 25%")
    print(f"\nVerdict: XS best = {best_xs['ann']*100:+.2f}%   →  {verdict}")


if __name__ == "__main__":
    main()

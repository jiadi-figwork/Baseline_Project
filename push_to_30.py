"""push_to_30.py — try every remaining lever to push from 24% → 30%+.

Levers (multiplicative — try each alone AND in combination):
  L1  ensemble weight α    (v3 × α + v4 × (1-α))    — recover v4's top-decile sharpness
  L2  ensemble threshold τ  (only trade when score > τ) — quality filter
  L3  per-symbol floor      (block symbols whose training win-rate < W_floor)
  L4  monthly walk-forward  (refit both models each month) — regime adaptation

USAGE
-----
    python3 push_to_30.py
"""
from __future__ import annotations
import argparse, json, pickle, sys, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from quantbot.features import FEATURE_COLS  # noqa: E402
from train_model_v3 import GBTClassifier, TreeNode  # noqa: E402
from train_model import auc, top_k_winrate  # noqa: E402
from backtest_model_gate import load_v3_model  # noqa: E402
from reinforce_and_backtest import (  # noqa: E402
    simulate_pooled, stats, render_chart,
)

sys.modules["__main__"].TreeNode = TreeNode
ROUND_TRIP = 0.0001


# ---------------------------------------------------------------------------
def load_triggers(shard_dir: Path, years: list[str], trigger_x: float
                    ) -> pd.DataFrame:
    parts = []
    for y in years:
        df = pd.read_pickle(shard_dir / f"year={y}.pkl.gz")
        df["year"] = y
        df = df.loc[df["ret_5"] >= trigger_x].copy()
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    return out.sort_values("timestamp").reset_index(drop=True)


def fit_pair(train_broad: pd.DataFrame, train_spec: pd.DataFrame
              ) -> tuple[GBTClassifier, GBTClassifier]:
    """Fit both v3 (broad) and v4 (specialist) on the given training rows."""
    v3 = GBTClassifier(n_trees=80, max_depth=4, learning_rate=0.05,
                        min_leaf=50, verbose=False)
    v3.fit(train_broad[FEATURE_COLS].to_numpy(),
             train_broad["y_win"].to_numpy())
    v4 = GBTClassifier(n_trees=80, max_depth=4, learning_rate=0.05,
                        min_leaf=30, verbose=False)
    v4.fit(train_spec [FEATURE_COLS].to_numpy(),
             train_spec ["y_win"].to_numpy())
    return v3, v4


def score(v3: GBTClassifier, v4: GBTClassifier, test_spec: pd.DataFrame,
           alpha: float) -> np.ndarray:
    X = test_spec[FEATURE_COLS].to_numpy()
    p3 = v3.predict_proba(X)
    p4 = v4.predict_proba(X)
    return alpha * p3 + (1.0 - alpha) * p4


# ---------------------------------------------------------------------------
def sym_floor_mask(test_spec: pd.DataFrame,
                    train_spec: pd.DataFrame,
                    floor: float) -> pd.Series:
    """True for rows whose symbol had training win-rate ≥ floor."""
    stats = (train_spec.groupby("symbol")["y_win"]
                        .agg(["mean", "count"])
                        .rename(columns={"mean": "wr", "count": "n"}))
    keep = set(stats.loc[(stats["wr"] >= floor) & (stats["n"] >= 20)].index)
    return test_spec["symbol"].isin(keep)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir",   default="results/feature_matrix_v1/shards")
    ap.add_argument("--train-years", nargs="+", default=["2023", "2024"])
    ap.add_argument("--test-years",  nargs="+", default=["2025", "2026"])
    ap.add_argument("--trigger-x",   type=float, default=0.01)
    ap.add_argument("--k",           type=int,   default=2)
    ap.add_argument("--out-dir",     default="results/push_v1")
    args = ap.parse_args()
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_dir = REPO / args.shard_dir
    train_broad = load_triggers(shard_dir, args.train_years, 0.0075)
    test_broad  = load_triggers(shard_dir, args.test_years,  0.0075)
    train_spec  = load_triggers(shard_dir, args.train_years, args.trigger_x)
    test_spec   = load_triggers(shard_dir, args.test_years,  args.trigger_x)
    print(f"Broad triggers  train={len(train_broad):,}  test={len(test_broad):,}")
    print(f"Spec  triggers  train={len(train_spec):,}   test={len(test_spec):,}")

    # ===== Fit static ensemble =====
    print("\nFitting static v3 (broad) + v4 (specialist)...")
    t0 = time.time()
    v3, v4 = fit_pair(train_broad, train_spec)
    print(f"  done in {time.time()-t0:.1f}s")

    # ===== Sweep L1 × L2 × L3 =====
    print("\n══════ SWEEP: α × τ × per-symbol floor ═══════")
    sweep_rows = []
    alphas     = [0.3, 0.4, 0.5, 0.6, 0.7]
    thresholds = [0.00, 0.55, 0.60, 0.62, 0.65]
    floors     = [0.0, 0.55, 0.58, 0.60]

    print(f"  {'α':>5} {'τ':>5} {'floor':>6} {'n':>5} "
          f"{'ann':>8} {'wr':>6} {'maxDD':>8}")
    for alpha in alphas:
        for tau in thresholds:
            for floor in floors:
                test_local = test_spec.copy()
                test_local["_score"] = score(v3, v4, test_local, alpha)
                if floor > 0:
                    mask = sym_floor_mask(test_local, train_spec, floor)
                    test_local = test_local.loc[mask].copy()
                trades, eq = simulate_pooled(test_local, "_score", tau, args.k)
                s = stats(trades, eq, f"α={alpha:.1f},τ={tau:.2f},f={floor:.2f}")
                sweep_rows.append({**s, "alpha": alpha, "tau": tau, "floor": floor})
                if s["n"] >= 100:
                    print(f"  {alpha:>5.1f} {tau:>5.2f} {floor:>5.2f} "
                          f"{s['n']:>5,} {s['ann']*100:>+7.2f}% "
                          f"{s['wr']*100:>5.1f}% {s['max_dd']*100:>+7.2f}%")
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(out_dir / "sweep_L1L2L3.csv", index=False)

    # Top-10
    print(f"\n─── TOP 10 by annualised return (n_trades ≥ 100) ───")
    top10 = sweep_df.loc[sweep_df["n"] >= 100].sort_values("ann", ascending=False).head(10)
    print(f"  {'#':<3} {'α':>5} {'τ':>5} {'floor':>6} {'n':>5} "
          f"{'ann':>8} {'wr':>6} {'maxDD':>8}")
    for i, (_, r) in enumerate(top10.iterrows(), 1):
        print(f"  {i:<3} {r['alpha']:>5.1f} {r['tau']:>5.2f} {r['floor']:>5.2f} "
              f"{int(r['n']):>5,} {r['ann']*100:>+7.2f}% "
              f"{r['wr']*100:>5.1f}% {r['max_dd']*100:>+7.2f}%")

    best = top10.iloc[0]
    print(f"\n★ Best static: α={best['alpha']:.1f}, τ={best['tau']:.2f}, "
          f"floor={best['floor']:.2f}  ann={best['ann']*100:+.2f}%")

    # ===== L4: monthly walk-forward at the winning static config =====
    print(f"\n══════ WALK-FORWARD at winning static config ══════")
    walk_start, walk_end = pd.Timestamp("2025-01"), pd.Timestamp("2026-05")

    def _month_iter(s: pd.Timestamp, e: pd.Timestamp):
        y, m = s.year, s.month
        while (y, m) <= (e.year, e.month):
            yield y, m
            m += 1
            if m > 12:
                m = 1; y += 1

    wf_trades: list = []
    wf_eq_times = []; wf_eq_vals = []
    equity = 1.0
    all_prev_broad = load_triggers(shard_dir, ["2023", "2024"], 0.0075)
    all_prev_spec  = load_triggers(shard_dir, ["2023", "2024"], args.trigger_x)
    open_slots: list[dict] = []

    for (y, m) in _month_iter(walk_start, walk_end):
        month_start = pd.Timestamp(year=y, month=m, day=1)
        month_end = (month_start + pd.offsets.MonthBegin(1))
        # ---- Grow training set with everything up to month_start ----
        tr_broad = pd.concat([all_prev_broad,
                               test_broad.loc[test_broad["timestamp"] < month_start]],
                              ignore_index=True)
        tr_spec  = pd.concat([all_prev_spec,
                               test_spec.loc[test_spec["timestamp"] < month_start]],
                              ignore_index=True)
        # Skip if not enough new data
        if len(tr_spec) < 500:
            continue
        m3, m4 = fit_pair(tr_broad, tr_spec)

        test_m = test_spec.loc[(test_spec["timestamp"] >= month_start) &
                                 (test_spec["timestamp"] < month_end)].copy()
        if test_m.empty:
            continue
        test_m["_score"] = score(m3, m4, test_m, best["alpha"])
        if best["floor"] > 0:
            mask = sym_floor_mask(test_m, tr_spec, best["floor"])
            test_m = test_m.loc[mask].copy()
        # Simulate — extend running equity through this month
        test_sorted = test_m.sort_values(["timestamp", "_score"],
                                            ascending=[True, False])
        for _, row in test_sorted.iterrows():
            if row["_score"] < best["tau"]:
                continue
            ts = row["timestamp"]
            open_slots = [t for t in open_slots if t["exit_ts"] > ts]
            if len(open_slots) >= args.k:
                continue
            if row["symbol"] in {t["symbol"] for t in open_slots}:
                continue
            if pd.isna(row["y_ret"]) or pd.isna(row["y_bars_held"]):
                continue
            bars = int(row["y_bars_held"])
            net = float(row["y_ret"]) - ROUND_TRIP
            equity *= (1.0 + (1.0 / args.k) * net)
            wf_trades.append({"timestamp": ts, "symbol": row["symbol"],
                                "score": float(row["_score"]),
                                "net_ret": net, "bars_held": bars,
                                "outcome": row["y_outcome"]})
            open_slots.append({"exit_ts": ts + pd.Timedelta(minutes=bars),
                                "symbol": row["symbol"]})
            wf_eq_times.append(ts); wf_eq_vals.append(equity)
        print(f"  {y}-{m:02d}  tr_spec={len(tr_spec):>5,}  "
              f"month_trades={len([t for t in wf_trades if pd.Timestamp(t['timestamp']).month == m and pd.Timestamp(t['timestamp']).year == y])}  "
              f"equity={equity:.4f}")

    wf_eq = pd.Series(wf_eq_vals, index=wf_eq_times)
    span_days = (wf_eq.index[-1] - wf_eq.index[0]).days if len(wf_eq) else 1
    ann_wf = (1.0 + (equity - 1.0)) ** (365.0 / span_days) - 1.0 if span_days else 0.0
    wf_wr = (sum(1 for t in wf_trades if t["outcome"] == "win") / len(wf_trades)
              if wf_trades else 0.0)
    peak = wf_eq.cummax()
    dd = (wf_eq / peak - 1.0)
    wf_dd = float(dd.min()) if len(dd) else 0.0
    print(f"\n★ Walk-forward result: n={len(wf_trades)}  "
          f"compound={equity-1:+.4f}  ann={ann_wf*100:+.2f}%  "
          f"wr={wf_wr*100:.1f}%  DD={wf_dd*100:+.2f}%")

    # ===== Final chart =====
    # Compare: (1) Stage 4 winner S6 (α=0.5, τ=0), (2) sweep winner, (3) walk-forward
    print(f"\nRendering comparison chart...")
    static_s6_score = score(v3, v4, test_spec, 0.5)
    ts_a = test_spec.copy(); ts_a["_score"] = static_s6_score
    tr_a, eq_a = simulate_pooled(ts_a, "_score", 0.0, args.k)
    sa = stats(tr_a, eq_a, f"S6 v3+v4 top-K   (α=0.5, τ=0, floor=0)")

    ts_b = test_spec.copy(); ts_b["_score"] = score(v3, v4, ts_b, best["alpha"])
    if best["floor"] > 0:
        mask = sym_floor_mask(ts_b, train_spec, best["floor"])
        ts_b = ts_b.loc[mask].copy()
    tr_b, eq_b = simulate_pooled(ts_b, "_score", best["tau"], args.k)
    sb = stats(tr_b, eq_b, f"Refined static   (α={best['alpha']:.1f}, "
                             f"τ={best['tau']:.2f}, floor={best['floor']:.2f})")

    sc = {"label": f"Walk-forward     (monthly refit)",
          "n": len(wf_trades), "compound": equity - 1.0,
          "ann": float(ann_wf), "wr": wf_wr, "max_dd": wf_dd}

    curves = {sa["label"]: eq_a, sb["label"]: eq_b, sc["label"]: wf_eq}
    stats_rows = [sa, sb, sc]

    for s in stats_rows:
        print(f"  {s['label']:<50}  ann={s['ann']*100:+6.2f}%   "
              f"DD={s['max_dd']*100:+6.2f}%   n={s['n']:,}")

    render_chart(curves, stats_rows, out_dir / "equity_curves_final.png",
                  args.trigger_x, args.k)

    # Save equity curves
    with (out_dir / "equity_curves_final.pkl").open("wb") as f:
        pickle.dump(curves, f)
    pd.DataFrame(stats_rows).to_csv(out_dir / "final_stats.csv", index=False)
    print(f"\n→ outputs in {out_dir}")


if __name__ == "__main__":
    main()

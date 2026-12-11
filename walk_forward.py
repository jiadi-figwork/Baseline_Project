"""walk_forward.py — Stage 3: monthly walk-forward retraining of v3 GBT.

This is the RL-flavored feedback loop from the design plan: each month,
the model is refit on ALL data up to that month's start; then it predicts
on the month's trigger bars; outcomes are appended to the training pool
for the next refit.

For each month in [WALK_START, ...] we record:
  - n_train, n_test
  - baseline win rate (always-trade on test month)
  - model AUC, Brier
  - top-10% / top-20% / top-30% tradable win rate
  - lift vs baseline

Then we aggregate and compare against the static-2023-24 v3 GBT on the
same OOS slice — the question is: does retraining beat freezing?

USAGE
-----
    python3 walk_forward.py
    python3 walk_forward.py --walk-start 2024-07 --walk-end 2026-06
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
from datetime import date, timedelta
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from quantbot.features import FEATURE_COLS  # noqa: E402
from train_model import auc, brier, top_k_winrate, calibration_table  # noqa: E402
from train_model_v3 import GBTClassifier  # noqa: E402


def _month_iter(start: str, end: str):
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) <= (ey, em):
        yield y, m
        m += 1
        if m > 12:
            m = 1
            y += 1


def _month_start(y: int, m: int) -> pd.Timestamp:
    return pd.Timestamp(year=y, month=m, day=1)


def _next_month_start(y: int, m: int) -> pd.Timestamp:
    if m == 12:
        return pd.Timestamp(year=y + 1, month=1, day=1)
    return pd.Timestamp(year=y, month=m + 1, day=1)


def _load_all(shard_dir: Path, trigger_x: float | None) -> pd.DataFrame:
    parts = []
    for p in sorted(shard_dir.glob("year=*.pkl.gz")):
        df = pd.read_pickle(p)
        if trigger_x is not None:
            df = df.loc[df["ret_5"] >= trigger_x]
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    return out.sort_values("timestamp").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir",   default="results/feature_matrix_v1/shards")
    ap.add_argument("--trigger-x",   type=float, default=0.0075)
    ap.add_argument("--walk-start",  default="2024-07",
                     help="First month to predict (YYYY-MM)")
    ap.add_argument("--walk-end",    default="2026-06",
                     help="Last month to predict (YYYY-MM)")
    ap.add_argument("--min-train-bars", type=int, default=2000,
                     help="Skip months that don't have enough prior training data")
    ap.add_argument("--n-trees",     type=int,   default=80)
    ap.add_argument("--max-depth",   type=int,   default=4)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--min-leaf",    type=int,   default=50)
    ap.add_argument("--output-dir",  default="results/walk_forward_v1")
    args = ap.parse_args()

    out_dir = REPO / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading shards...")
    df = _load_all(REPO / args.shard_dir, args.trigger_x)
    print(f"  {len(df):,} trigger bars loaded "
          f"(span: {df['timestamp'].min()} → {df['timestamp'].max()})")

    # ===== Static-baseline GBT (trained once on 2023-24, predicts on entire OOS) =====
    print(f"\nFitting static-baseline GBT (train: <2025-01-01)...")
    t0 = time.time()
    cutoff = pd.Timestamp("2025-01-01")
    static_train = df.loc[df["timestamp"] < cutoff]
    Xs = static_train[FEATURE_COLS].to_numpy()
    ys = static_train["y_win"].to_numpy()
    static_model = GBTClassifier(n_trees=args.n_trees, max_depth=args.max_depth,
                                    learning_rate=args.learning_rate,
                                    min_leaf=args.min_leaf, verbose=False)
    static_model.fit(Xs, ys)
    print(f"  fit on {len(ys):,} bars in {time.time()-t0:.1f}s")

    # ===== Walk-forward loop =====
    print(f"\nWalk-forward: refit monthly from {args.walk_start} to {args.walk_end}")
    print(f"  cadence: 1 refit per month → ~{args.n_trees} trees × {args.max_depth} deep each")

    months = list(_month_iter(args.walk_start, args.walk_end))
    rows = []
    t_total = time.time()
    for (y, m) in months:
        t_start = _month_start(y, m)
        t_end   = _next_month_start(y, m)
        train_mask = df["timestamp"] < t_start
        test_mask  = (df["timestamp"] >= t_start) & (df["timestamp"] < t_end)
        n_tr, n_te = int(train_mask.sum()), int(test_mask.sum())
        if n_tr < args.min_train_bars or n_te < 50:
            print(f"  {y}-{m:02d}  SKIP (train={n_tr:,}, test={n_te:,})")
            continue
        X_tr = df.loc[train_mask, FEATURE_COLS].to_numpy()
        y_tr = df.loc[train_mask, "y_win"].to_numpy()
        X_te = df.loc[test_mask, FEATURE_COLS].to_numpy()
        y_te = df.loc[test_mask, "y_win"].to_numpy()

        t0 = time.time()
        m_wf = GBTClassifier(n_trees=args.n_trees, max_depth=args.max_depth,
                              learning_rate=args.learning_rate,
                              min_leaf=args.min_leaf, verbose=False)
        m_wf.fit(X_tr, y_tr)
        p_wf = m_wf.predict_proba(X_te)
        p_st = static_model.predict_proba(X_te)
        fit_s = time.time() - t0

        base = float(y_te.mean())
        au_wf, au_st = auc(y_te, p_wf), auc(y_te, p_st)
        br_wf, br_st = brier(y_te, p_wf), brier(y_te, p_st)
        wr10_wf, _ = top_k_winrate(y_te, p_wf, 0.10)
        wr10_st, _ = top_k_winrate(y_te, p_st, 0.10)
        wr20_wf, _ = top_k_winrate(y_te, p_wf, 0.20)
        wr20_st, _ = top_k_winrate(y_te, p_st, 0.20)
        wr30_wf, _ = top_k_winrate(y_te, p_wf, 0.30)
        wr30_st, _ = top_k_winrate(y_te, p_st, 0.30)

        rows.append({
            "month":         f"{y}-{m:02d}",
            "n_train":       n_tr, "n_test": n_te,
            "base":          base,
            "auc_wf":        au_wf, "auc_st": au_st,
            "brier_wf":      br_wf, "brier_st": br_st,
            "top10_wf":      wr10_wf, "top10_st": wr10_st,
            "top20_wf":      wr20_wf, "top20_st": wr20_st,
            "top30_wf":      wr30_wf, "top30_st": wr30_st,
            "fit_seconds":   fit_s,
        })
        print(f"  {y}-{m:02d}  n_tr={n_tr:>7,}  n_te={n_te:>5,}  "
              f"base={base*100:5.1f}%   "
              f"wf: AUC={au_wf:.3f} top10={wr10_wf*100:5.1f}%   "
              f"st: AUC={au_st:.3f} top10={wr10_st*100:5.1f}%   "
              f"fit={fit_s:4.1f}s")

    log = pd.DataFrame(rows)
    log.to_csv(out_dir / "monthly_log.csv", index=False)
    print(f"\nWalk-forward done in {time.time()-t_total:.0f}s over "
          f"{len(log)} months ({log['n_test'].sum():,} OOS bars total).")

    # ===== Aggregate comparison =====
    n_total = int(log["n_test"].sum())
    w = log["n_test"].to_numpy() / n_total  # weight each month by n_test
    def w_mean(col): return float((log[col].to_numpy() * w).sum())
    base_oos      = w_mean("base")
    auc_wf, auc_st = w_mean("auc_wf"), w_mean("auc_st")
    top10_wf, top10_st = w_mean("top10_wf"), w_mean("top10_st")
    top20_wf, top20_st = w_mean("top20_wf"), w_mean("top20_st")
    top30_wf, top30_st = w_mean("top30_wf"), w_mean("top30_st")

    print(f"\n┌─────────────────────────────────────────────────────────────┐")
    print(f"│  Aggregate over {len(log)} months  ({n_total:,} OOS trigger bars)")
    print(f"│  Baseline (always-trade): {base_oos*100:.2f}%")
    print(f"├─────────────────────────────────────────────────────────────┤")
    print(f"│  metric         static (frozen 2023-24)   walk-forward      │")
    print(f"│  AUC             {auc_st:.4f}                   {auc_wf:.4f}            │")
    print(f"│  top-10% win     {top10_st*100:5.2f}%                      {top10_wf*100:5.2f}%        │")
    print(f"│  top-20% win     {top20_st*100:5.2f}%                      {top20_wf*100:5.2f}%        │")
    print(f"│  top-30% win     {top30_st*100:5.2f}%                      {top30_wf*100:5.2f}%        │")
    print(f"├─────────────────────────────────────────────────────────────┤")
    print(f"│  Δ AUC                                       {auc_wf-auc_st:+.4f}            │")
    print(f"│  Δ top-10% win                               {(top10_wf-top10_st)*100:+5.2f}pp        │")
    print(f"│  Δ top-20% win                               {(top20_wf-top20_st)*100:+5.2f}pp        │")
    print(f"│  Δ top-30% win                               {(top30_wf-top30_st)*100:+5.2f}pp        │")
    print(f"└─────────────────────────────────────────────────────────────┘")

    # Per-quarter summary
    log["quarter"] = pd.PeriodIndex(log["month"], freq="Q").astype(str)
    qsum = (log.groupby("quarter")
               .apply(lambda g: pd.Series({
                   "n_test":     g["n_test"].sum(),
                   "base":       (g["base"]      * g["n_test"]).sum() / g["n_test"].sum(),
                   "top10_st":   (g["top10_st"]  * g["n_test"]).sum() / g["n_test"].sum(),
                   "top10_wf":   (g["top10_wf"]  * g["n_test"]).sum() / g["n_test"].sum(),
                   "auc_st":     (g["auc_st"]    * g["n_test"]).sum() / g["n_test"].sum(),
                   "auc_wf":     (g["auc_wf"]    * g["n_test"]).sum() / g["n_test"].sum(),
               }))
               .reset_index())
    qsum["top10_lift_wf"] = (qsum["top10_wf"] - qsum["base"]) * 100
    qsum["top10_lift_st"] = (qsum["top10_st"] - qsum["base"]) * 100

    print(f"\nPer-quarter:")
    print(f"  {'qtr':<7}  {'n':>6}  {'base':>6}  "
          f"{'st AUC':>7}  {'wf AUC':>7}  "
          f"{'st top10':>10}  {'wf top10':>10}  {'st lift':>8}  {'wf lift':>8}")
    for _, r in qsum.iterrows():
        print(f"  {r['quarter']:<7}  {int(r['n_test']):>6,}  "
              f"{r['base']*100:5.2f}% "
              f"  {r['auc_st']:.4f}  {r['auc_wf']:.4f}  "
              f"{r['top10_st']*100:>9.2f}% {r['top10_wf']*100:>9.2f}%  "
              f"{r['top10_lift_st']:+7.2f}pp {r['top10_lift_wf']:+7.2f}pp")
    qsum.to_csv(out_dir / "quarterly_summary.csv", index=False)

    metrics = {
        "n_months": len(log), "n_oos_bars": n_total,
        "base_oos": base_oos,
        "agg_auc_static": auc_st, "agg_auc_walkforward": auc_wf,
        "agg_top10_static": top10_st, "agg_top10_walkforward": top10_wf,
        "agg_top20_static": top20_st, "agg_top20_walkforward": top20_wf,
        "agg_top30_static": top30_st, "agg_top30_walkforward": top30_wf,
        "delta_top10_pp": (top10_wf - top10_st) * 100,
        "delta_top20_pp": (top20_wf - top20_st) * 100,
        "delta_top30_pp": (top30_wf - top30_st) * 100,
    }
    with (out_dir / "metrics_wf_v1.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n→ outputs in {out_dir}")


if __name__ == "__main__":
    main()

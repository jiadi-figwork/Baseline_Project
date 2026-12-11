"""train_model_v2.py — interaction-enriched logistic regression.

Adds 10 hand-picked feature interactions + 3 quadratic terms on top of the
24 base features.  Tests whether v1's calibration gap was caused by genuine
non-linearity that a linear model can't capture.

The interactions are chosen from the v1 top features:
  - minutes_since_open × spy_ret_30      (time × market wind)
  - minutes_since_open × atr_pct_60      (time × vol regime)
  - spy_atr_pct_60 × vol_ratio_20        (market vol × volume burst)
  - range_pos_30 × ret_60                (already-at-top × already-ran)
  - triggers_today_so_far × ret_5        (persistence × momentum)
  - spy_ret_30 × triggers_today_so_far   (market wind × persistence)
  - spy_ret_30 × consec_up_5             (market wind × micro-momentum)
  - atr_pct_60 × range_pos_30            (vol × range location)
  - vol_div_10 × ret_30                  (vol divergence × momentum)
  - hh_count_10_30 × ret_60              (fresh-highs × already-ran)
And 3 quadratics for U-shape capture:
  - minutes_since_open²
  - atr_pct_60²
  - range_pos_30²
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from quantbot.features import FEATURE_COLS  # noqa: E402
from train_model import (  # noqa: E402
    LogisticRegressionNP, auc, brier, calibration_table, top_k_winrate,
    load_matrix,
)


INTERACTIONS = [
    ("minutes_since_open", "spy_ret_30"),
    ("minutes_since_open", "atr_pct_60"),
    ("spy_atr_pct_60",     "vol_ratio_20"),
    ("range_pos_30",       "ret_60"),
    ("triggers_today_so_far", "ret_5"),
    ("spy_ret_30",         "triggers_today_so_far"),
    ("spy_ret_30",         "consec_up_5"),
    ("atr_pct_60",         "range_pos_30"),
    ("vol_div_10",         "ret_30"),
    ("hh_count_10_30",     "ret_60"),
]
QUADRATICS = ["minutes_since_open", "atr_pct_60", "range_pos_30"]


def expand_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Return (X, col_names) with base features + interactions + quadratics."""
    parts = [df[FEATURE_COLS].to_numpy()]
    names = list(FEATURE_COLS)
    # Interactions
    for a, b in INTERACTIONS:
        parts.append((df[a] * df[b]).to_numpy().reshape(-1, 1))
        names.append(f"{a}*{b}")
    # Quadratics
    for c in QUADRATICS:
        parts.append((df[c] ** 2).to_numpy().reshape(-1, 1))
        names.append(f"{c}^2")
    return np.hstack(parts), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir",   default="results/feature_matrix_v1/shards")
    ap.add_argument("--train-years", nargs="+", default=["2023", "2024"])
    ap.add_argument("--test-years",  nargs="+", default=["2025", "2026"])
    ap.add_argument("--trigger-x",   type=float, default=0.0075)
    ap.add_argument("--lr",          type=float, default=0.4)
    ap.add_argument("--n-iter",      type=int,   default=800)
    ap.add_argument("--l2",          type=float, default=0.01)
    ap.add_argument("--output-dir",  default="results/model_v2")
    args = ap.parse_args()

    out_dir = REPO / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = REPO / args.shard_dir
    train = load_matrix(shard_dir, args.trigger_x, args.train_years)
    test  = load_matrix(shard_dir, args.trigger_x, args.test_years)

    X_tr, col_names = expand_features(train); y_tr = train["y_win"].to_numpy()
    X_te, _         = expand_features(test);  y_te = test["y_win"].to_numpy()
    print(f"v2 feature set: {X_tr.shape[1]} cols  "
          f"(24 base + {len(INTERACTIONS)} interactions + {len(QUADRATICS)} squares)")
    print(f"train: {len(y_tr):,} rows  test: {len(y_te):,} rows")

    t0 = time.time()
    model = LogisticRegressionNP(lr=args.lr, n_iter=args.n_iter, l2=args.l2,
                                    verbose=False)
    model.fit(X_tr, y_tr)
    p_tr = model.predict_proba(X_tr); p_te = model.predict_proba(X_te)
    print(f"fit in {time.time()-t0:.1f}s")

    base_test = float(y_te.mean())
    print(f"\nBaseline (always-trade) on test: {base_test*100:.2f}%")
    print(f"AUC    : {auc(y_te, p_te):.4f}")
    print(f"Brier  : {brier(y_te, p_te):.4f}")

    print(f"\nTop-k tradable win rate (test):")
    print(f"  {'frac':>5}  {'n':>6}  {'win_rate':>9}  {'lift':>9}")
    for frac in (0.05, 0.10, 0.20, 0.30, 0.50):
        wr, k = top_k_winrate(y_te, p_te, frac)
        print(f"  {frac*100:>4.0f}% {k:>6,}  {wr*100:>8.2f}%   {(wr-base_test)*100:+7.2f}pp")

    cal = calibration_table(y_te, p_te, n_bins=10)
    print(f"\nCalibration (test, deciles):")
    for _, r in cal.iterrows():
        print(f"  bkt {int(r.bucket)}  n={int(r.n):>4}  "
              f"pred={r.pred*100:5.2f}%  actual={r.actual*100:5.2f}%  "
              f"gap={r.gap*100:+6.2f}pp")

    # Importance — show top 12 by |weight|
    w = model.w[1:]
    imp = pd.DataFrame({
        "feature": col_names, "weight": w, "abs": np.abs(w)
    }).sort_values("abs", ascending=False).head(12)
    print(f"\nTop 12 features by |weight|:")
    for _, r in imp.iterrows():
        arrow = "↑ win" if r.weight > 0 else "↓ win"
        print(f"  {r.feature:<40} {r.weight:+.3f}  {arrow}")

    np.savez(out_dir / "model_v2.npz",
              w=model.w, mu=model.mu, sigma=model.sigma,
              feature_cols=np.array(col_names))
    metrics = {
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "n_features": int(X_tr.shape[1]),
        "auc_test": float(auc(y_te, p_te)),
        "brier_test": float(brier(y_te, p_te)),
        "base_test_winrate": base_test,
        "top5_winrate":  top_k_winrate(y_te, p_te, 0.05)[0],
        "top10_winrate": top_k_winrate(y_te, p_te, 0.10)[0],
        "top20_winrate": top_k_winrate(y_te, p_te, 0.20)[0],
    }
    with (out_dir / "metrics_v2.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    cal.to_csv(out_dir / "calibration_v2.csv", index=False)
    imp.to_csv(out_dir / "feature_importance_v2.csv", index=False)
    print(f"\n→ saved to {out_dir}")


if __name__ == "__main__":
    main()

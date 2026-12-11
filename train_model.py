"""train_model.py — Stage 2: fit a multi-feature probability model and
compare it honestly against the pooled bucket-lookup baseline.

Acceptance test:
    OOS top-decile win rate (model) > pooled win rate (baseline)
    i.e. "when the model is most confident, does it actually win more often?"

Sandbox has no sklearn / xgboost / scipy, so we ship a pure-numpy logistic
regression with L2.  Logistic regression captures the linear contribution
of all features simultaneously — the natural step beyond a 1-D bucket
lookup.  If it can't clear the baseline here, adding fancier models won't
either (price-only features have an information ceiling).

USAGE
-----
    python3 train_model.py
    python3 train_model.py --trigger-x 0.0075 --threshold-pct 0.10
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from quantbot.features import FEATURE_COLS  # noqa: E402


# ---------------------------------------------------------------------------
# Logistic regression — pure numpy
# ---------------------------------------------------------------------------
class LogisticRegressionNP:
    """L2-regularised logistic regression trained by full-batch gradient
    descent.  Standardises features internally (train-set stats only — no
    leakage into test)."""

    def __init__(self, lr: float = 0.4, n_iter: int = 600, l2: float = 0.005,
                  verbose: bool = False):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2
        self.verbose = verbose
        self.mu: np.ndarray | None = None
        self.sigma: np.ndarray | None = None
        self.w: np.ndarray | None = None

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        # numerically stable
        out = np.empty_like(z)
        pos = z >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        out[~pos] = ez / (1.0 + ez)
        return out

    def fit(self, X: np.ndarray, y: np.ndarray,
             sample_weight: np.ndarray | None = None) -> "LogisticRegressionNP":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mu = X.mean(axis=0)
        self.sigma = X.std(axis=0) + 1e-9
        Xn = (X - self.mu) / self.sigma
        # Bias column
        Xb = np.c_[np.ones(len(Xn)), Xn]
        n, d = Xb.shape
        if sample_weight is None:
            sw = np.ones(n) / n
        else:
            sw = np.asarray(sample_weight, dtype=float)
            sw = sw / sw.sum()
        self.w = np.zeros(d)
        for it in range(self.n_iter):
            z = Xb @ self.w
            p = self._sigmoid(z)
            err = (p - y)
            grad = Xb.T @ (err * sw)
            # L2 only on slope weights, not bias
            grad[1:] += self.l2 * self.w[1:]
            self.w -= self.lr * grad
            if self.verbose and (it == 0 or (it + 1) % 100 == 0):
                ll = -float((sw * (y * np.log(p + 1e-12) +
                                    (1 - y) * np.log(1 - p + 1e-12))).sum())
                print(f"    iter {it+1:>3}/{self.n_iter}  loss={ll:.4f}  "
                      f"|grad|={np.linalg.norm(grad):.4f}")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xn = (X - self.mu) / self.sigma
        Xb = np.c_[np.ones(len(Xn)), Xn]
        return self._sigmoid(Xb @ self.w)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """ROC-AUC via the rank-based identity:
        AUC = (R_pos_sum − n_pos*(n_pos+1)/2) / (n_pos * n_neg)
    where R_pos_sum is the sum of ranks of positive samples."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # Handle ties: average rank within tied groups
    s_sorted = y_score[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            avg = ranks[order[i:j+1]].mean()
            ranks[order[i:j+1]] = avg
        i = j + 1
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    pos_rank_sum = float(ranks[y_true == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def brier(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(((y_score - y_true) ** 2).mean())


def calibration_table(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10
                       ) -> pd.DataFrame:
    """Decile-based reliability table."""
    df = pd.DataFrame({"y": y_true, "p": y_score})
    df["bucket"] = pd.qcut(df["p"], n_bins, labels=False, duplicates="drop")
    out = (df.groupby("bucket")
              .agg(n=("y", "size"),
                    pred=("p", "mean"),
                    actual=("y", "mean"))
              .reset_index())
    out["gap"] = out["actual"] - out["pred"]
    return out


def top_k_winrate(y_true: np.ndarray, y_score: np.ndarray, frac: float
                   ) -> tuple[float, int]:
    """Win rate on the top-`frac` slice ranked by predicted probability."""
    n = len(y_score)
    k = max(1, int(n * frac))
    idx = np.argpartition(-y_score, k - 1)[:k]
    return float(y_true[idx].mean()), int(k)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_matrix(shard_dir: Path, trigger_x: float | None,
                 years: list[str]) -> pd.DataFrame:
    parts = []
    for y in years:
        p = shard_dir / f"year={y}.pkl.gz"
        if not p.exists():
            print(f"  ! missing shard for {y}: {p}")
            continue
        df = pd.read_pickle(p)
        if trigger_x is not None:
            df = df.loc[df["ret_5"] >= trigger_x].copy()
        parts.append(df)
    if not parts:
        raise SystemExit("No shards loaded — did Stage 1 run?")
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir",
                     default="results/feature_matrix_v1/shards")
    ap.add_argument("--train-years", nargs="+", default=["2023", "2024"])
    ap.add_argument("--test-years",  nargs="+", default=["2025", "2026"])
    ap.add_argument("--trigger-x", type=float, default=0.0075,
                     help="Only train/eval on trigger bars (default 0.0075). "
                          "Set to None to use all bars (writes much more data).")
    ap.add_argument("--threshold-pct", type=float, default=0.10,
                     help="Top fraction of OOS predictions to call 'tradable'.")
    ap.add_argument("--lr", type=float, default=0.4)
    ap.add_argument("--n-iter", type=int, default=600)
    ap.add_argument("--l2", type=float, default=0.005)
    ap.add_argument("--output-dir", default="results/model_v1")
    args = ap.parse_args()

    shard_dir = REPO / args.shard_dir
    out_dir = REPO / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading shards from {shard_dir}")
    train = load_matrix(shard_dir, args.trigger_x, args.train_years)
    test  = load_matrix(shard_dir, args.trigger_x, args.test_years)
    print(f"  train: {len(train):>7,} rows  "
          f"(years {args.train_years}, win_rate={train['y_win'].mean()*100:.2f}%)")
    print(f"  test : {len(test):>7,} rows  "
          f"(years {args.test_years},  win_rate={test['y_win'].mean()*100:.2f}%)")

    X_tr = train[FEATURE_COLS].to_numpy()
    y_tr = train["y_win"].to_numpy()
    X_te = test[FEATURE_COLS].to_numpy()
    y_te = test["y_win"].to_numpy()

    # ===== Fit =====
    print(f"\nFitting logistic regression "
          f"(lr={args.lr}, n_iter={args.n_iter}, l2={args.l2})")
    t0 = time.time()
    # NOTE: skip inverse-frequency class weights.  The 58/42 split is
    # mild and weights HURT calibration without improving discrimination
    # (verified in /tmp/diag_model.py).  Unweighted is the canonical choice.
    model = LogisticRegressionNP(lr=args.lr, n_iter=args.n_iter, l2=args.l2,
                                    verbose=True)
    model.fit(X_tr, y_tr)
    print(f"  done in {time.time()-t0:.1f}s")

    # ===== Predict =====
    p_tr = model.predict_proba(X_tr)
    p_te = model.predict_proba(X_te)

    # ===== Baselines =====
    base_train = float(y_tr.mean())
    base_test  = float(y_te.mean())
    print(f"\nBaselines (always-trade):")
    print(f"  train: {base_train*100:6.2f}%")
    print(f"  test : {base_test*100:6.2f}%   ← bar to beat")

    # ===== Metrics =====
    print(f"\nModel metrics on test set:")
    auc_te  = auc(y_te, p_te)
    brier_te = brier(y_te, p_te)
    print(f"  AUC                : {auc_te:.4f}    (0.50 = random)")
    print(f"  Brier              : {brier_te:.4f}")

    # Top-k tradable_p at several fractions
    print(f"\nTop-k tradable win rate (test set):")
    print(f"  {'frac':>5}  {'n':>6}  {'win_rate':>9}  {'lift_vs_baseline':>17}")
    for frac in [0.05, 0.10, 0.20, 0.30, 0.50]:
        wr, k = top_k_winrate(y_te, p_te, frac)
        lift = wr - base_test
        print(f"  {frac*100:>4.0f}% {k:>6,}  {wr*100:>8.2f}%   "
              f"{lift*100:+8.2f} pp")

    # Calibration
    cal = calibration_table(y_te, p_te, n_bins=10)
    print(f"\nCalibration (test, deciles of predicted P):")
    print(f"  {'bucket':>6}  {'n':>6}  {'pred':>7}  {'actual':>7}  {'gap':>6}")
    for _, r in cal.iterrows():
        print(f"  {int(r['bucket']):>6}  {int(r['n']):>6,}  "
              f"{r['pred']*100:>6.2f}%  {r['actual']*100:>6.2f}%  "
              f"{r['gap']*100:>+5.2f}pp")

    # Feature importance (|w| on standardised features = standardised effect)
    print(f"\nTop 12 features by |weight| (standardised effect size):")
    w_slope = model.w[1:]  # drop bias
    imp = pd.DataFrame({
        "feature": FEATURE_COLS,
        "weight":  w_slope,
        "abs":     np.abs(w_slope),
    }).sort_values("abs", ascending=False).head(12)
    for _, r in imp.iterrows():
        direction = "↑ win" if r["weight"] > 0 else "↓ win"
        print(f"  {r['feature']:<28} {r['weight']:+.3f}   {direction}")

    # ===== Save artefacts =====
    np.savez(out_dir / "model_v1.npz",
              w=model.w, mu=model.mu, sigma=model.sigma,
              feature_cols=np.array(FEATURE_COLS))
    metrics = {
        "train_years":        args.train_years,
        "test_years":         args.test_years,
        "n_train":            int(len(y_tr)),
        "n_test":             int(len(y_te)),
        "trigger_x":          args.trigger_x,
        "auc_test":           float(auc_te),
        "brier_test":         float(brier_te),
        "base_test_winrate":  base_test,
        "top10pct_winrate":   top_k_winrate(y_te, p_te, 0.10)[0],
        "top10pct_lift_pp":   top_k_winrate(y_te, p_te, 0.10)[0] - base_test,
    }
    with (out_dir / "metrics_v1.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    cal.to_csv(out_dir / "calibration_v1.csv", index=False)
    imp.to_csv(out_dir / "feature_importance_v1.csv", index=False)
    print(f"\n→ saved model + metrics to {out_dir}")


if __name__ == "__main__":
    main()

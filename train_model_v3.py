"""train_model_v3.py — pure-numpy gradient-boosted decision trees.

A handful of shallow CART regression trees fit additively to the negative
gradient of binary log-loss (the residual y - p).  Captures arbitrary
feature interactions automatically — the proper non-linear test against
the v1 linear LR and v2 hand-picked-interactions LR.

Design choices:
  - max_depth=4 trees, n_trees=80, learning_rate=0.05  (standard small-GBT)
  - min_samples_leaf=50 to avoid over-fitting in the long tail
  - Split criterion: weighted sum-of-squared-error reduction on residuals
  - All math vectorised; full fit on 11k×24 trains in <60s

The trick that makes brute-force splits cheap:
  - For each feature, sort once
  - Compute cumulative sums of residuals
  - All thresholds reduce to differences of those cumsums

For 80 trees × 30 nodes × 24 features × 11k rows ≈ 600M ops, well within
numpy's budget.

USAGE
-----
    python3 train_model_v3.py
    python3 train_model_v3.py --n-trees 40 --max-depth 3
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from quantbot.features import FEATURE_COLS  # noqa: E402
from train_model import (  # noqa: E402
    auc, brier, calibration_table, top_k_winrate, load_matrix,
)


# ---------------------------------------------------------------------------
# CART regression tree — vectorised split search
# ---------------------------------------------------------------------------
class TreeNode:
    """Either an internal node (feat, thresh, left, right)
    or a leaf  (value)."""
    __slots__ = ("feat", "thresh", "left", "right", "value")

    def __init__(self, feat=None, thresh=None, left=None, right=None,
                  value=None):
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.value = value


def _best_split(X: np.ndarray, residual: np.ndarray, min_leaf: int
                 ) -> tuple[int, float, float] | None:
    """For all features, find the threshold that maximises
    Σr² reduction (weighted equally).  Returns (feat, thresh, gain) or
    None if no valid split."""
    n, d = X.shape
    if n < 2 * min_leaf:
        return None
    total_sum = residual.sum()
    total_sq = (total_sum ** 2) / n  # parent's SSR contribution

    best = (None, None, 0.0)
    for j in range(d):
        col = X[:, j]
        order = np.argsort(col, kind="mergesort")
        c_sorted = col[order]
        r_sorted = residual[order]
        # Cumulative sums of residuals — left split is first k
        cum_r = np.cumsum(r_sorted)
        # k = number in left after split (1..n-1)
        k_arr = np.arange(1, n)
        left_sum = cum_r[:-1]
        right_sum = total_sum - left_sum
        left_n  = k_arr
        right_n = n - k_arr
        # Gain (weighted): left_sum^2 / left_n + right_sum^2 / right_n - total_sq
        gain = (left_sum ** 2) / left_n + (right_sum ** 2) / right_n - total_sq
        # Enforce min_leaf on both sides
        gain[:min_leaf - 1] = -np.inf
        gain[-(min_leaf - 1):] = -np.inf if min_leaf > 1 else gain[-(min_leaf - 1):]
        # Don't allow split where adjacent values are equal (no real boundary)
        eq_mask = c_sorted[:-1] == c_sorted[1:]
        gain[eq_mask] = -np.inf
        idx = int(np.argmax(gain))
        if gain[idx] > best[2]:
            thresh = 0.5 * (c_sorted[idx] + c_sorted[idx + 1])
            best = (j, float(thresh), float(gain[idx]))
    if best[0] is None:
        return None
    return best


def _build_tree(X: np.ndarray, residual: np.ndarray, depth: int,
                 max_depth: int, min_leaf: int) -> TreeNode:
    if depth >= max_depth or len(X) < 2 * min_leaf:
        return TreeNode(value=float(residual.mean()))
    sp = _best_split(X, residual, min_leaf)
    if sp is None:
        return TreeNode(value=float(residual.mean()))
    j, t, _gain = sp
    mask = X[:, j] <= t
    if mask.sum() == 0 or mask.sum() == len(X):
        return TreeNode(value=float(residual.mean()))
    left = _build_tree(X[mask],  residual[mask],  depth + 1, max_depth, min_leaf)
    right = _build_tree(X[~mask], residual[~mask], depth + 1, max_depth, min_leaf)
    return TreeNode(feat=j, thresh=t, left=left, right=right)


def _predict_tree(node: TreeNode, X: np.ndarray) -> np.ndarray:
    """Vectorised tree prediction by traversing all rows in lockstep."""
    out = np.empty(len(X))
    stack = [(node, np.arange(len(X)))]
    while stack:
        nd, idx = stack.pop()
        if nd.value is not None:
            out[idx] = nd.value
            continue
        col = X[idx, nd.feat]
        m = col <= nd.thresh
        left_idx = idx[m]
        right_idx = idx[~m]
        if len(left_idx):
            stack.append((nd.left, left_idx))
        if len(right_idx):
            stack.append((nd.right, right_idx))
    return out


# ---------------------------------------------------------------------------
# Gradient-boosted classifier
# ---------------------------------------------------------------------------
class GBTClassifier:
    def __init__(self, n_trees: int = 80, max_depth: int = 4,
                  learning_rate: float = 0.05, min_leaf: int = 50,
                  verbose: bool = False):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_leaf = min_leaf
        self.verbose = verbose
        self.init_logit: float = 0.0
        self.trees: list[TreeNode] = []
        self.feature_use: np.ndarray | None = None

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        out = np.empty_like(z)
        pos = z >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        out[~pos] = ez / (1.0 + ez)
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GBTClassifier":
        n, d = X.shape
        p0 = float(y.mean())
        self.init_logit = float(np.log(p0 / (1 - p0)))
        F = np.full(n, self.init_logit)
        self.feature_use = np.zeros(d, dtype=int)
        for m in range(self.n_trees):
            p = self._sigmoid(F)
            residual = y - p  # negative gradient of log-loss
            tree = _build_tree(X, residual, depth=0,
                                 max_depth=self.max_depth,
                                 min_leaf=self.min_leaf)
            self.trees.append(tree)
            self._record_features(tree)
            F = F + self.learning_rate * _predict_tree(tree, X)
            if self.verbose and (m == 0 or (m + 1) % 10 == 0):
                ll = float(-(y * np.log(p + 1e-12) +
                               (1 - y) * np.log(1 - p + 1e-12)).mean())
                print(f"    tree {m+1:>3}/{self.n_trees}  loss={ll:.4f}")
        return self

    def _record_features(self, node: TreeNode):
        if node.value is not None:
            return
        self.feature_use[node.feat] += 1
        self._record_features(node.left)
        self._record_features(node.right)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        F = np.full(len(X), self.init_logit)
        for tr in self.trees:
            F = F + self.learning_rate * _predict_tree(tr, X)
        return self._sigmoid(F)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir",   default="results/feature_matrix_v1/shards")
    ap.add_argument("--train-years", nargs="+", default=["2023", "2024"])
    ap.add_argument("--test-years",  nargs="+", default=["2025", "2026"])
    ap.add_argument("--trigger-x",   type=float, default=0.0075)
    ap.add_argument("--n-trees",     type=int,   default=80)
    ap.add_argument("--max-depth",   type=int,   default=4)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--min-leaf",    type=int,   default=50)
    ap.add_argument("--output-dir",  default="results/model_v3")
    args = ap.parse_args()

    out_dir = REPO / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = REPO / args.shard_dir
    train = load_matrix(shard_dir, args.trigger_x, args.train_years)
    test  = load_matrix(shard_dir, args.trigger_x, args.test_years)

    X_tr = train[FEATURE_COLS].to_numpy(); y_tr = train["y_win"].to_numpy()
    X_te = test[FEATURE_COLS].to_numpy();  y_te = test["y_win"].to_numpy()
    print(f"GBT fit:  n_trees={args.n_trees}  depth={args.max_depth}  "
          f"lr={args.learning_rate}  min_leaf={args.min_leaf}")
    print(f"train: {len(y_tr):,}  test: {len(y_te):,}")

    t0 = time.time()
    model = GBTClassifier(n_trees=args.n_trees, max_depth=args.max_depth,
                            learning_rate=args.learning_rate,
                            min_leaf=args.min_leaf, verbose=True)
    model.fit(X_tr, y_tr)
    p_te = model.predict_proba(X_te)
    fit_s = time.time() - t0
    print(f"fit in {fit_s:.1f}s")

    base_test = float(y_te.mean())
    auc_te  = auc(y_te, p_te)
    brier_te = brier(y_te, p_te)
    print(f"\nBaseline (always-trade): {base_test*100:.2f}%")
    print(f"AUC    : {auc_te:.4f}")
    print(f"Brier  : {brier_te:.4f}")

    print(f"\nTop-k tradable win rate (test):")
    print(f"  {'frac':>5}  {'n':>6}  {'win_rate':>9}  {'lift':>9}")
    for frac in (0.05, 0.10, 0.20, 0.30, 0.50):
        wr, k = top_k_winrate(y_te, p_te, frac)
        print(f"  {frac*100:>4.0f}% {k:>6,}  {wr*100:>8.2f}%   "
              f"{(wr-base_test)*100:+7.2f}pp")

    cal = calibration_table(y_te, p_te, n_bins=10)
    print(f"\nCalibration (test, deciles):")
    for _, r in cal.iterrows():
        print(f"  bkt {int(r.bucket)}  n={int(r.n):>4}  "
              f"pred={r.pred*100:5.2f}%  actual={r.actual*100:5.2f}%  "
              f"gap={r.gap*100:+6.2f}pp")

    # Feature use across trees (proxy for importance)
    fu = pd.DataFrame({
        "feature": FEATURE_COLS,
        "n_splits": model.feature_use,
    }).sort_values("n_splits", ascending=False).head(12)
    print(f"\nTop 12 features by n_splits in trees:")
    for _, r in fu.iterrows():
        print(f"  {r.feature:<28} {int(r.n_splits):>4} splits")

    metrics = {
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "n_trees": args.n_trees, "max_depth": args.max_depth,
        "learning_rate": args.learning_rate, "min_leaf": args.min_leaf,
        "fit_seconds": fit_s,
        "auc_test": float(auc_te),
        "brier_test": float(brier_te),
        "base_test_winrate": base_test,
        "top5_winrate":  top_k_winrate(y_te, p_te, 0.05)[0],
        "top10_winrate": top_k_winrate(y_te, p_te, 0.10)[0],
        "top20_winrate": top_k_winrate(y_te, p_te, 0.20)[0],
    }
    with (out_dir / "metrics_v3.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    cal.to_csv(out_dir / "calibration_v3.csv", index=False)
    fu.to_csv(out_dir / "feature_importance_v3.csv", index=False)

    # Pickle the fitted model so backtests can reload it without refitting.
    import pickle
    with (out_dir / "model_v3.pkl").open("wb") as f:
        pickle.dump({
            "init_logit":     model.init_logit,
            "learning_rate":  model.learning_rate,
            "trees":          model.trees,
            "feature_cols":   list(FEATURE_COLS),
            "train_years":    args.train_years,
            "trigger_x":      args.trigger_x,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\n→ saved model + metrics to {out_dir}")


if __name__ == "__main__":
    main()

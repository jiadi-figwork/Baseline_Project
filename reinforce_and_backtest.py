"""reinforce_and_backtest.py — reinforced models + final equity curves.

Builds three new models on top of the Stage 1 feature matrix:

  v4  X=1.00%-specialised classifier
      Same GBT architecture as v3, but train ONLY on triggers where ret_5
      was already ≥ 1.00 %.  The training set drops from 11k → ~4.7k rows
      but each row is in the regime that actually drives 2025 P&L.

  v5  Expected-return regressor on y_ret
      Same GBT trees, but predict the realised net return (continuous)
      rather than P(win).  This is the canonical 'expected value' model.

  v3+v4 ensemble
      Mean of normalised scores from the broad (v3) and specialist (v4)
      classifiers.  Captures both general signal and X=1.0% specialisation.

Then runs the Stage-4 winning config — pooled capital, K=2, top-by-pred
selection, X=1.00% trigger, M=60 Y=+0.5% Z=-1.0% labels — for each model.
Saves equity curves and renders a single comparison PNG.
"""
from __future__ import annotations
import argparse, pickle, sys, time
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from quantbot.features import FEATURE_COLS  # noqa: E402
from train_model_v3 import GBTClassifier, TreeNode, _build_tree, _predict_tree  # noqa: E402
from train_model import auc, top_k_winrate  # noqa: E402
from backtest_model_gate import load_v3_model  # noqa: E402

sys.modules["__main__"].TreeNode = TreeNode

ROUND_TRIP = 0.0001  # 1bp round-trip commission


# ---------------------------------------------------------------------------
# Expected-return GBT regressor (same tree code, no sigmoid)
# ---------------------------------------------------------------------------
class GBTRegressor:
    def __init__(self, n_trees: int = 80, max_depth: int = 4,
                  learning_rate: float = 0.05, min_leaf: int = 50,
                  verbose: bool = False):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_leaf = min_leaf
        self.verbose = verbose
        self.init_value: float = 0.0
        self.trees: list[TreeNode] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GBTRegressor":
        n, d = X.shape
        self.init_value = float(y.mean())
        F = np.full(n, self.init_value)
        for m in range(self.n_trees):
            residual = y - F
            tree = _build_tree(X, residual, depth=0,
                                 max_depth=self.max_depth,
                                 min_leaf=self.min_leaf)
            self.trees.append(tree)
            F = F + self.learning_rate * _predict_tree(tree, X)
            if self.verbose and (m == 0 or (m + 1) % 20 == 0):
                rmse = float(np.sqrt(((y - F) ** 2).mean()))
                print(f"    tree {m+1:>3}/{self.n_trees}  rmse={rmse:.5f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        F = np.full(len(X), self.init_value)
        for tr in self.trees:
            F = F + self.learning_rate * _predict_tree(tr, X)
        return F


# ---------------------------------------------------------------------------
# Pooled-capital simulator
# ---------------------------------------------------------------------------
@dataclass
class Trade:
    timestamp: pd.Timestamp
    symbol: str
    score: float
    net_ret: float
    bars_held: int
    outcome: str


def simulate_pooled(triggers: pd.DataFrame, score_col: str,
                     threshold: float, k_max: int) -> tuple[list[Trade], pd.Series]:
    """Pooled-capital simulation, ranking concurrent candidates by score.
    Returns (trades, equity_curve_series)."""
    df = triggers.loc[triggers[score_col] >= threshold].copy()
    df = df.sort_values(["timestamp", score_col],
                         ascending=[True, False]).reset_index(drop=True)
    open_trades: list[dict] = []
    trades: list[Trade] = []
    equity = 1.0
    eq_times = [df["timestamp"].iloc[0] if len(df) else pd.Timestamp("2025-01-01")]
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
        exit_ts = ts + pd.Timedelta(minutes=bars)
        net = float(row["y_ret"]) - ROUND_TRIP
        # Pooled: this trade uses 1/k_max of current equity
        equity *= (1.0 + (1.0 / k_max) * net)
        trades.append(Trade(timestamp=ts, symbol=row["symbol"],
                              score=float(row[score_col]),
                              net_ret=net, bars_held=bars,
                              outcome=str(row["y_outcome"])))
        open_trades.append({"exit_ts": exit_ts, "symbol": row["symbol"]})
        eq_times.append(ts)
        eq_vals.append(equity)
    return trades, pd.Series(eq_vals, index=eq_times)


def stats(trades: list[Trade], eq: pd.Series, label: str) -> dict:
    if not trades or eq.empty:
        return {"label": label, "n": 0, "compound": 0.0,
                "ann": 0.0, "wr": 0.0, "max_dd": 0.0}
    span_days = (eq.index[-1] - eq.index[0]).days or 1
    compound = float(eq.iloc[-1] - 1.0)
    ann = (1.0 + compound) ** (365.0 / span_days) - 1.0
    wr = sum(1 for t in trades if t.outcome == "win") / len(trades)
    peak = eq.cummax()
    dd = (eq / peak - 1.0)
    return {"label": label, "n": len(trades),
            "compound": compound, "ann": float(ann),
            "wr": wr, "max_dd": float(dd.min())}


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir",   default="results/feature_matrix_v1/shards")
    ap.add_argument("--v3-path",     default="results/model_v3/model_v3.pkl")
    ap.add_argument("--train-years", nargs="+", default=["2023", "2024"])
    ap.add_argument("--test-years",  nargs="+", default=["2025", "2026"])
    ap.add_argument("--trigger-x",   type=float, default=0.01,
                     help="Specialise trigger threshold (X=1.0% from Stage 4 winner)")
    ap.add_argument("--k-max",       type=int, default=2)
    ap.add_argument("--tau",         type=float, default=0.55,
                     help="Model threshold for classifier-based gating")
    ap.add_argument("--tau-ret",     type=float, default=0.0001,
                     help="Min predicted return for regressor-based gating "
                          "(default 1bp = commission)")
    ap.add_argument("--out-dir",     default="results/reinforce_v1")
    args = ap.parse_args()
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # ===== Load shards (filter to triggers BEFORE concat to avoid OOM) =====
    print("Loading shards (filtering to trigger rows on the fly)…")
    broad_parts = []
    spec_parts  = []
    for y in (args.train_years + args.test_years):
        df = pd.read_pickle(REPO / args.shard_dir / f"year={y}.pkl.gz")
        df["year"] = y
        broad_parts.append(df.loc[df["ret_5"] >= 0.0075].copy())
        spec_parts.append(df.loc[df["ret_5"] >= args.trigger_x].copy())
        del df
    triggers_broad = pd.concat(broad_parts, ignore_index=True)
    triggers_spec  = pd.concat(spec_parts,  ignore_index=True)
    del broad_parts, spec_parts
    triggers_broad["timestamp"] = pd.to_datetime(triggers_broad["timestamp"])
    triggers_spec ["timestamp"] = pd.to_datetime(triggers_spec ["timestamp"])
    triggers_broad = triggers_broad.sort_values("timestamp").reset_index(drop=True)
    triggers_spec  = triggers_spec .sort_values("timestamp").reset_index(drop=True)
    print(f"  triggers (X≥0.75%): {len(triggers_broad):,}  "
          f"({(triggers_broad['year'].isin(args.test_years)).sum():,} OOS)")
    print(f"  triggers (X≥{args.trigger_x*100:.2f}%): {len(triggers_spec):,}  "
          f"({(triggers_spec['year'].isin(args.test_years)).sum():,} OOS)")

    # ===== v3 reload =====
    v3 = load_v3_model(REPO / args.v3_path)

    # ===== v4 build — specialist classifier =====
    print(f"\n[v4] Fitting specialist GBT on X≥{args.trigger_x*100:.2f}% triggers "
          f"({args.train_years})")
    tr_spec = triggers_spec.loc[triggers_spec["year"].isin(args.train_years)]
    Xv4_tr = tr_spec[FEATURE_COLS].to_numpy()
    yv4_tr = tr_spec["y_win"].to_numpy()
    t0 = time.time()
    v4 = GBTClassifier(n_trees=80, max_depth=4, learning_rate=0.05,
                         min_leaf=30, verbose=False)
    v4.fit(Xv4_tr, yv4_tr)
    print(f"  trained on {len(yv4_tr):,} rows in {time.time()-t0:.1f}s")
    with (out_dir / "model_v4.pkl").open("wb") as f:
        pickle.dump({"init_logit": v4.init_logit,
                       "learning_rate": v4.learning_rate,
                       "trees": v4.trees,
                       "feature_cols": list(FEATURE_COLS)}, f)

    # ===== v5 build — expected-return regressor =====
    print(f"\n[v5] Fitting expected-return regressor on X≥{args.trigger_x*100:.2f}% "
          f"({args.train_years})")
    yv5_tr = tr_spec["y_ret"].to_numpy()
    t0 = time.time()
    v5 = GBTRegressor(n_trees=80, max_depth=4, learning_rate=0.05,
                        min_leaf=30, verbose=True)
    v5.fit(Xv4_tr, yv5_tr)
    print(f"  trained on {len(yv5_tr):,} rows in {time.time()-t0:.1f}s")
    with (out_dir / "model_v5.pkl").open("wb") as f:
        pickle.dump({"init_value": v5.init_value,
                       "learning_rate": v5.learning_rate,
                       "trees": v5.trees,
                       "feature_cols": list(FEATURE_COLS)}, f)

    # ===== Score the OOS test set with all models =====
    test_spec = triggers_spec.loc[triggers_spec["year"].isin(args.test_years)].copy()
    Xte = test_spec[FEATURE_COLS].to_numpy()
    p3 = v3.predict_proba(Xte)
    p4 = v4.predict_proba(Xte)
    pred_ret = v5.predict(Xte)
    p_ens = 0.5 * (p3 + p4)
    test_spec["p_v3"] = p3
    test_spec["p_v4"] = p4
    test_spec["p_ens"] = p_ens
    test_spec["pred_ret"] = pred_ret
    test_spec["p_v3_or_zero"] = p3   # alias used by baseline (τ=0)

    # ===== Diagnostic metrics =====
    y_te = test_spec["y_win"].to_numpy()
    ret_te = test_spec["y_ret"].to_numpy()
    print(f"\nOOS scoring on {len(y_te):,} X≥{args.trigger_x*100:.2f}% test triggers:")
    print(f"  base win rate     : {y_te.mean()*100:5.2f}%")
    print(f"  v3 AUC            : {auc(y_te, p3):.4f}")
    print(f"  v4 AUC            : {auc(y_te, p4):.4f}")
    print(f"  ens AUC           : {auc(y_te, p_ens):.4f}")
    sp = np.corrcoef(pred_ret, ret_te)[0, 1]
    print(f"  v5 pred↔real corr : {sp:.4f}  (Pearson on y_ret)")
    # Top-10% win rate for each ranking
    print(f"  top-10% win rate:")
    for name, score in [("v3", p3), ("v4", p4), ("ens", p_ens), ("v5(rank)", pred_ret)]:
        wr, _ = top_k_winrate(y_te, score, 0.10)
        print(f"      {name:<10}  {wr*100:5.2f}%")

    # ===== Backtest five strategies =====
    print(f"\nBacktesting (K={args.k_max} pooled, X={args.trigger_x*100:.2f}%):")
    print(f"  {'#':<3} {'strategy':<24} {'n':>5} {'comp':>8} {'ann':>8} "
          f"{'wr':>6} {'maxDD':>8}")

    strategies = [
        # (label, triggers_df, score_col, threshold)
        ("S1  baseline (X=0.75%)",   triggers_broad.loc[triggers_broad["year"].isin(args.test_years)],
            None, None),
        ("S2  Stage4 winner (v3)",   test_spec, "p_v3",     args.tau),
        ("S3  v4 specialist",        test_spec, "p_v4",     args.tau),
        ("S4  v3+v4 ensemble",       test_spec, "p_ens",    args.tau),
        ("S5  v5 expected-return",   test_spec, "pred_ret", args.tau_ret),
        ("S6  v3+v4, top-K only",    test_spec, "p_ens",    0.0),    # no threshold — pure ranking
    ]

    eq_curves: dict[str, pd.Series] = {}
    stats_rows = []
    for label, df, col, thr in strategies:
        df_use = df
        if col is None:
            # baseline: trade every X=0.75% trigger time-ordered, no scoring
            df_use = df.copy()
            df_use["_score"] = 0.0
            col = "_score"; thr = -1.0
        trades, eq = simulate_pooled(df_use, col,
                                        thr if thr is not None else 0.0,
                                        args.k_max)
        s = stats(trades, eq, label)
        stats_rows.append(s)
        eq_curves[label] = eq
        print(f"  {label[:3].strip():<3} {label[3:]:<24} {s['n']:>5,} "
              f"{s['compound']*100:>+7.2f}% {s['ann']*100:>+7.2f}% "
              f"{s['wr']*100:>5.1f}% {s['max_dd']*100:>+7.2f}%")

    # Per-year breakdown
    print(f"\nPer-year compound (best 4 strategies):")
    for s in stats_rows[1:5]:  # skip baseline label
        label = s["label"]
        eq = eq_curves[label]
        if eq.empty:
            continue
        # find first/last value in each year
        by_year = eq.groupby(eq.index.year).agg(["first", "last"])
        cells = []
        for y in args.test_years:
            yint = int(y)
            if yint in by_year.index:
                r = by_year.loc[yint, "last"] / by_year.loc[yint, "first"] - 1
                cells.append(f"{y}: {r*100:+6.2f}%")
            else:
                cells.append(f"{y}:  n/a")
        print(f"  {label[:35]:<35} {'   '.join(cells)}")

    # ===== Save equity curves and chart =====
    with (out_dir / "equity_curves.pkl").open("wb") as f:
        pickle.dump(eq_curves, f)
    pd.DataFrame(stats_rows).to_csv(out_dir / "stats.csv", index=False)

    render_chart(eq_curves, stats_rows, out_dir / "equity_curves.png",
                  args.trigger_x, args.k_max)
    print(f"\n→ outputs in {out_dir}")


# ---------------------------------------------------------------------------
def render_chart(eq_curves: dict[str, pd.Series],
                  stats_rows: list[dict],
                  out_path: Path,
                  trigger_x: float, k_max: int):
    NAVY  = "#1E2761"; TEAL  = "#1C7293"; GOLD = "#F5B700"
    GREEN = "#10B981"; RED   = "#EF4444"; PURPLE = "#7C3AED"
    GREY  = "#94A3B8"; MUTED = "#64748B"; LIGHT = "#E2E8F0"
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#475569",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
    })
    colors = [GREY, NAVY, TEAL, GREEN, GOLD, PURPLE]
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    stats_by_label = {s["label"]: s for s in stats_rows}
    for i, (label, eq) in enumerate(eq_curves.items()):
        if eq.empty:
            continue
        s = stats_by_label[label]
        lw = 2.6 if "v3+v4" in label or "expected" in label else 1.7
        ax.plot(eq.index, eq.values, color=colors[i % len(colors)],
                 lw=lw, alpha=0.9,
                 label=f"{label[:24]:<24}  ann={s['ann']*100:+5.1f}%  "
                       f"DD={s['max_dd']*100:+5.1f}%  n={s['n']:,}")
    ax.axhline(1.0, color=GREY, lw=0.7, linestyle="--", alpha=0.6)
    ax.set_xlabel("Trade timestamp", color=MUTED, fontsize=10)
    ax.set_ylabel("Equity ($1 → $X)", color=MUTED, fontsize=10)
    ax.set_title(
        f"Reinforced models — pooled-capital backtest "
        f"(X={trigger_x*100:.2f}%, K={k_max})",
        fontsize=14, fontweight="bold", color=NAVY, pad=12)
    ax.grid(True, color=LIGHT, linestyle="--", lw=0.5, axis="y")
    leg = ax.legend(loc="upper left", framealpha=0.95, fontsize=9,
                     title="Strategy (annualized, max DD, n trades)")
    plt.setp(leg.get_title(), fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

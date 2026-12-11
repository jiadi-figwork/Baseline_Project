"""stage4_experiments.py — push toward 20% annualized.

Lever board (multiplicative):
  L1  pooled-capital simulation       (replaces independent slots)
  L2  top-K-by-P selection             (rank concurrent candidates by predicted P)
  L3  higher trigger threshold X       (fewer / better candidates)
  L4  tighter stop (Z=0.5%)            (different label policy)
  L5  refit model on the new labels    (so the model predicts the new label)

We try the lever combinations on the v3 GBT and report compound + Sharpe
per-year for the best ones.

USAGE
-----
    python3 stage4_experiments.py
    python3 stage4_experiments.py --triggers-x 0.0075 0.01 0.0125
"""
from __future__ import annotations
import argparse, json, pickle, sys, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from quantbot.features import FEATURE_COLS  # noqa: E402
from train_model_v3 import GBTClassifier, TreeNode  # noqa: E402
from backtest_model_gate import load_v3_model, score_triggers  # noqa: E402

sys.modules["__main__"].TreeNode = TreeNode

COMMISSION_PER_SIDE = 0.00005
ROUND_TRIP = 2 * COMMISSION_PER_SIDE


# ---------------------------------------------------------------------------
# Simulation engines
# ---------------------------------------------------------------------------
@dataclass
class Trade:
    timestamp: pd.Timestamp
    symbol: str
    pred_p: float
    net_ret: float
    bars_held: int
    outcome: str


def simulate_pooled(triggers: pd.DataFrame, threshold: float, k_max: int,
                     rank_by_p: bool = True) -> list[Trade]:
    """Pooled-capital simulation.

    - Single equity pool, compounded across all trades.
    - Each trade uses 1/k_max of CURRENT equity (so winners feed the next).
    - rank_by_p=True: when multiple eligible signals fire in a 1-minute bar,
      take them in order of predicted P descending (best first).
    """
    df = triggers.loc[triggers["pred_p"] >= threshold].copy()
    if rank_by_p:
        # Sort within each bar by descending pred_p; across bars by time
        df = df.sort_values(["timestamp", "pred_p"],
                              ascending=[True, False]).reset_index(drop=True)
    else:
        df = df.sort_values("timestamp").reset_index(drop=True)

    open_trades: list[dict] = []
    trades: list[Trade] = []
    equity = 1.0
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
        # Pooled-capital: this trade uses 1/k_max of current equity
        frac = 1.0 / k_max
        equity *= (1.0 + frac * net)
        trades.append(Trade(timestamp=ts, symbol=row["symbol"],
                              pred_p=float(row["pred_p"]),
                              net_ret=net, bars_held=bars,
                              outcome=str(row["y_outcome"])))
        open_trades.append({"exit_ts": exit_ts, "symbol": row["symbol"]})
    return trades, equity


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------
def per_year_compound(trades: list[Trade], k_max: int) -> dict[str, float]:
    """Approximate per-year compound by replaying pooled-capital growth
    within each calendar year, then chaining."""
    if not trades:
        return {}
    by_year: dict[str, list[Trade]] = {}
    for t in trades:
        y = str(t.timestamp.year)
        by_year.setdefault(y, []).append(t)
    out = {}
    for y, ts in by_year.items():
        eq = 1.0
        for t in ts:
            eq *= (1.0 + (1.0 / k_max) * t.net_ret)
        out[y] = eq - 1.0
    return out


def annualize(total_compound: float, n_days: float) -> float:
    """Annualize a total return assuming N calendar days of operation."""
    if n_days <= 0:
        return 0.0
    return (1.0 + total_compound) ** (365.0 / n_days) - 1.0


def summary(trades: list[Trade], final_eq: float, k_max: int,
              ann_days: float) -> dict:
    if not trades:
        return {"n_trades": 0, "compound": 0.0, "annualized": 0.0,
                "win_rate": 0.0, "max_dd": 0.0,
                "n_2025": 0, "n_2026": 0,
                "compound_2025": 0.0, "compound_2026": 0.0}
    n = len(trades)
    wins = sum(1 for t in trades if t.outcome == "win")
    py = per_year_compound(trades, k_max)
    # Max DD on running equity
    eq = 1.0
    eqs = []
    peak = 1.0
    max_dd = 0.0
    for t in trades:
        eq *= (1.0 + (1.0 / k_max) * t.net_ret)
        peak = max(peak, eq)
        dd = eq / peak - 1.0
        max_dd = min(max_dd, dd)
        eqs.append(eq)
    return {"n_trades": n, "compound": final_eq - 1.0,
            "annualized": annualize(final_eq - 1.0, ann_days),
            "win_rate": wins / n, "max_dd": max_dd,
            "n_2025": sum(1 for t in trades if t.timestamp.year == 2025),
            "n_2026": sum(1 for t in trades if t.timestamp.year == 2026),
            "compound_2025": py.get("2025", 0.0),
            "compound_2026": py.get("2026", 0.0)}


# ---------------------------------------------------------------------------
# Model refit on tight-stop labels
# ---------------------------------------------------------------------------
def fit_tight_model(triggers_tight: pd.DataFrame, train_years: list[str]
                     ) -> GBTClassifier:
    tr = triggers_tight.loc[triggers_tight["year"].isin(train_years)]
    X = tr[FEATURE_COLS].to_numpy()
    y = tr["y_win"].to_numpy()
    m = GBTClassifier(n_trees=80, max_depth=4, learning_rate=0.05,
                        min_leaf=50, verbose=False)
    m.fit(X, y)
    return m


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir",   default="results/feature_matrix_v1/shards")
    ap.add_argument("--tight-path",  default="results/feature_matrix_v1/triggers_tight_z05.pkl.gz")
    ap.add_argument("--model-path",  default="results/model_v3/model_v3.pkl")
    ap.add_argument("--years",       nargs="+", default=["2025", "2026"])
    ap.add_argument("--triggers-x",  nargs="+", type=float,
                     default=[0.0075, 0.01, 0.0125])
    ap.add_argument("--ks",          nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--thresholds",  nargs="+", type=float,
                     default=[0.0, 0.55, 0.60, 0.65, 0.70])
    ap.add_argument("--out",         default="results/stage4_results.csv")
    args = ap.parse_args()

    # ===== Load original triggers + model =====
    print("Loading data and v3 GBT…")
    shard_dir = REPO / args.shard_dir
    parts_o = []
    for y in args.years:
        df = pd.read_pickle(shard_dir / f"year={y}.pkl.gz")
        df = df.loc[df["ret_5"] >= 0.0075].copy()
        parts_o.append(df)
    triggers_orig = pd.concat(parts_o, ignore_index=True)
    triggers_orig["timestamp"] = pd.to_datetime(triggers_orig["timestamp"])
    triggers_orig["year"] = triggers_orig["timestamp"].dt.year.astype(str)
    static_model = load_v3_model(REPO / args.model_path)
    triggers_orig["pred_p"] = score_triggers(static_model, triggers_orig)
    print(f"  original (Y=0.5%, Z=1.0%): {len(triggers_orig):,} trigger bars")

    # Tight-stop triggers — same feature rows, different labels
    triggers_tight_all = pd.read_pickle(REPO / args.tight_path)
    triggers_tight_all["timestamp"] = pd.to_datetime(triggers_tight_all["timestamp"])
    triggers_tight_all["year"] = triggers_tight_all["timestamp"].dt.year.astype(str)

    # Train tight-stop model on 2023-24 tight labels
    print("\nFitting tight-stop GBT on 2023-24 tight labels...")
    t0 = time.time()
    tight_model = fit_tight_model(triggers_tight_all, ["2023", "2024"])
    print(f"  fit in {time.time()-t0:.1f}s")

    # Score tight-stop test rows
    triggers_tight = triggers_tight_all.loc[
        triggers_tight_all["year"].isin(args.years)].copy()
    triggers_tight["pred_p"] = tight_model.predict_proba(
        triggers_tight[FEATURE_COLS].to_numpy())
    print(f"  tight (Y=0.5%, Z=0.5%):    {len(triggers_tight):,} test triggers")

    # ===== Annualization window =====
    span_start = triggers_orig["timestamp"].min()
    span_end   = triggers_orig["timestamp"].max()
    ann_days   = (span_end - span_start).days
    print(f"\nAnnualization span: {span_start.date()} → {span_end.date()}"
          f"  ({ann_days} days)")

    # ===== Run the sweep =====
    rows = []
    print(f"\nSweep: trigger_x × τ × K × labels × selection rule")
    print(f"  ({len(args.triggers_x)} × {len(args.thresholds)} × {len(args.ks)} "
          f"× 2 × 2 = {len(args.triggers_x)*len(args.thresholds)*len(args.ks)*2*2} combos)")
    print()
    print(f"  {'lbl':<5} {'sel':<4} {'X':>6} {'τ':>5} {'K':>3} "
          f"{'n':>5} {'comp':>8} {'ann':>8} {'2025':>8} {'2026':>8} "
          f"{'wr':>6} {'maxDD':>8}")

    for trig_x in args.triggers_x:
        # Filter original triggers
        orig_x = triggers_orig.loc[triggers_orig["ret_5"] >= trig_x].copy()
        tight_x = triggers_tight.loc[triggers_tight["ret_5"] >= trig_x].copy()
        for tau in args.thresholds:
            for K in args.ks:
                for rank_by_p in (True, False):
                    for label, df in (("orig", orig_x), ("tight", tight_x)):
                        trades, eq = simulate_pooled(df, tau, K, rank_by_p=rank_by_p)
                        s = summary(trades, eq, K, ann_days)
                        rows.append({"label": label, "rank_p": rank_by_p,
                                       "trigger_x": trig_x, "tau": tau, "K": K,
                                       **s})
                        if s["n_trades"] >= 20:  # avoid printing noise
                            print(f"  {label:<5} {'P' if rank_by_p else 'T':<4} "
                                  f"{trig_x*100:>5.2f}% {tau:>5.2f} {K:>3} "
                                  f"{s['n_trades']:>5,} "
                                  f"{s['compound']*100:>+7.2f}% "
                                  f"{s['annualized']*100:>+7.2f}% "
                                  f"{s['compound_2025']*100:>+7.2f}% "
                                  f"{s['compound_2026']*100:>+7.2f}% "
                                  f"{s['win_rate']*100:>5.1f}% "
                                  f"{s['max_dd']*100:>+7.2f}%")

    res = pd.DataFrame(rows)
    res.to_csv(REPO / args.out, index=False)

    # ===== Top combos =====
    print(f"\n{'═'*120}")
    print("TOP 10 by annualized return  (n_trades ≥ 50):")
    print(f"{'═'*120}")
    qual = res.loc[res["n_trades"] >= 50].sort_values("annualized", ascending=False).head(10)
    print(f"  {'#':<3} {'lbl':<5} {'sel':<4} {'X':>6} {'τ':>5} {'K':>3} "
          f"{'n':>5} {'comp':>8} {'ann':>8} {'2025':>8} {'2026':>8} "
          f"{'wr':>6} {'maxDD':>8}")
    for i, (_, r) in enumerate(qual.iterrows(), 1):
        print(f"  {i:<3} {r['label']:<5} {'P' if r['rank_p'] else 'T':<4} "
              f"{r['trigger_x']*100:>5.2f}% {r['tau']:>5.2f} {int(r['K']):>3} "
              f"{int(r['n_trades']):>5,} "
              f"{r['compound']*100:>+7.2f}% "
              f"{r['annualized']*100:>+7.2f}% "
              f"{r['compound_2025']*100:>+7.2f}% "
              f"{r['compound_2026']*100:>+7.2f}% "
              f"{r['win_rate']*100:>5.1f}% "
              f"{r['max_dd']*100:>+7.2f}%")

    print(f"\nTop 5 by Sharpe-proxy (annualized return / max_dd magnitude):")
    qual = res.loc[(res["n_trades"] >= 50) & (res["max_dd"] < -0.005)].copy()
    qual["risk_adj"] = qual["annualized"] / (-qual["max_dd"])
    qual = qual.sort_values("risk_adj", ascending=False).head(5)
    for i, (_, r) in enumerate(qual.iterrows(), 1):
        print(f"  {i}  {r['label']:<5} τ={r['tau']:.2f} K={int(r['K'])} "
              f"X={r['trigger_x']*100:.2f}%  "
              f"ann={r['annualized']*100:+.2f}%  "
              f"DD={r['max_dd']*100:+.2f}%  "
              f"ratio={r['risk_adj']:.2f}")

    # Verdict
    print(f"\n{'═'*120}")
    over_20 = res.loc[(res["n_trades"] >= 50) & (res["annualized"] >= 0.20)]
    if len(over_20):
        print(f"✓ {len(over_20)} configurations exceed 20% annualized.")
    else:
        best = res.loc[res["n_trades"] >= 50, "annualized"].max()
        print(f"✗ No configuration reaches 20% annualized. "
              f"Best: {best*100:+.2f}% (over {ann_days/365:.1f} years).")
    print(f"\n→ wrote {REPO / args.out}  ({len(res)} rows)")


if __name__ == "__main__":
    main()

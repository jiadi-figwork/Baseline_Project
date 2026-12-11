"""backtest_model_gate.py — Stage 4 end-to-end backtest.

Compare two strategies on 2025-2026 OOS data, with identical exit rules
(target +0.5%, stop -1.0%, max-hold 60 min, 0.005% commission per side):

  Strategy A  — bucket-lookup baseline       (trade EVERY trigger)
  Strategy B  — model-gated (v3 GBT)         (trade only triggers where P > τ)

For each strategy + τ + K (max concurrent positions), we replay the
chronological stream of triggers and simulate K-queue position management:
  - skip a trigger if K positions already open or same symbol still held
  - otherwise enter, hold for the realized y_bars_held, book y_ret − commission

The feature matrix already carries the realized (y_ret, y_bars_held)
columns, so this is a deterministic replay — no forward-bar lookups needed.

Outputs:
  - equity curve per strategy/threshold/K
  - per-year compound, sharpe, max DD, n_trades
  - threshold sweep summary

USAGE
-----
    python3 backtest_model_gate.py
    python3 backtest_model_gate.py --years 2025 2026 --k-max 1 4
"""
from __future__ import annotations
import argparse, json, pickle, sys, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from quantbot.features import FEATURE_COLS  # noqa: E402
from train_model_v3 import GBTClassifier, TreeNode, _predict_tree  # noqa: E402

# Expose TreeNode in __main__ namespace so pickled trees (saved when
# train_model_v3 ran as __main__) can unpickle here.
sys.modules["__main__"].TreeNode = TreeNode


COMMISSION_PCT_PER_SIDE = 0.00005   # matches DEFAULT_COMMISSION_PCT in run_dynamic_intraday
ROUND_TRIP_COST = 2 * COMMISSION_PCT_PER_SIDE


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_v3_model(pickle_path: Path) -> GBTClassifier:
    with pickle_path.open("rb") as f:
        d = pickle.load(f)
    m = GBTClassifier(n_trees=len(d["trees"]),
                       learning_rate=d["learning_rate"])
    m.init_logit = d["init_logit"]
    m.trees = d["trees"]
    return m


def score_triggers(model: GBTClassifier, triggers: pd.DataFrame) -> np.ndarray:
    X = triggers[FEATURE_COLS].to_numpy()
    return model.predict_proba(X)


# ---------------------------------------------------------------------------
# Backtest engine
# ---------------------------------------------------------------------------
@dataclass
class TradeRow:
    timestamp: pd.Timestamp
    symbol: str
    pred_p: float
    realized_ret: float
    net_ret: float
    bars_held: int
    outcome: str


def simulate(triggers: pd.DataFrame,
              threshold: float,
              k_max: int) -> tuple[list[TradeRow], pd.Series]:
    """Walk through (already-filtered, time-sorted) triggers and simulate
    a K-position queue.  Returns (trades, equity_curve).
    Equity curve compounds 1 + net_return per trade (geometric)."""
    selected = triggers.loc[triggers["pred_p"] >= threshold].copy()
    selected = selected.sort_values("timestamp").reset_index(drop=True)
    open_trades: list[dict] = []
    trades: list[TradeRow] = []

    for _, row in selected.iterrows():
        ts = row["timestamp"]
        # Expire completed open trades
        open_trades = [t for t in open_trades if t["exit_ts"] > ts]
        # Capacity
        if len(open_trades) >= k_max:
            continue
        # One position per symbol at a time
        if row["symbol"] in {t["symbol"] for t in open_trades}:
            continue
        # Skip rows with NaN realised exit (shouldn't happen for non-EOD bars)
        if pd.isna(row.get("y_ret")) or pd.isna(row.get("y_bars_held")):
            continue
        bars = int(row["y_bars_held"])
        exit_ts = ts + pd.Timedelta(minutes=bars)
        gross = float(row["y_ret"])
        net = gross - ROUND_TRIP_COST
        trades.append(TradeRow(
            timestamp=ts, symbol=row["symbol"], pred_p=float(row["pred_p"]),
            realized_ret=gross, net_ret=net, bars_held=bars,
            outcome=str(row["y_outcome"]),
        ))
        open_trades.append({"exit_ts": exit_ts, "symbol": row["symbol"]})

    # Equity curve — geometric compound, ASSUMING capital is uniformly
    # split across K slots (each slot fully reused after exit).  With
    # K=1 this is straightforward 1+r compounding.  With K>1 we treat
    # each trade as 1/K of capital (per-slot compound), then average
    # slot equity at end.
    if not trades:
        return [], pd.Series(dtype=float)
    if k_max == 1:
        eq = pd.Series([1.0] + [1.0 + t.net_ret for t in trades]).cumprod()
        eq.index = [trades[0].timestamp] + [t.timestamp for t in trades]
    else:
        # Time-ordered round-robin: assign trades to slots by earliest free
        # slot, compound each slot independently, equity = mean of slots
        slot_eq = [1.0] * k_max
        slot_free_at = [pd.Timestamp.min] * k_max
        eq_points: list[tuple[pd.Timestamp, float]] = []
        for t in trades:
            # Find first free slot at t.timestamp
            free_slots = [i for i in range(k_max) if slot_free_at[i] <= t.timestamp]
            if not free_slots:
                continue  # should not happen because we capped above
            i = free_slots[0]
            slot_eq[i] *= (1.0 + t.net_ret)
            slot_free_at[i] = t.timestamp + pd.Timedelta(minutes=t.bars_held)
            eq_points.append((t.timestamp, float(np.mean(slot_eq))))
        if not eq_points:
            return trades, pd.Series(dtype=float)
        idx, vals = zip(*eq_points)
        eq = pd.Series(vals, index=list(idx))
    return trades, eq


def summarize(trades: list[TradeRow], eq: pd.Series, label: str) -> dict:
    if not trades:
        return {"label": label, "n_trades": 0, "compound": 0.0,
                "avg_bps": 0.0, "win_rate": 0.0,
                "sharpe": 0.0, "max_dd": 0.0}
    nets = np.array([t.net_ret for t in trades])
    wins = sum(1 for t in trades if t.outcome == "win")
    compound = float(eq.iloc[-1] - 1.0) if len(eq) else 0.0
    avg_bps = float(nets.mean() * 1e4)
    win_rate = wins / len(trades)
    # Sharpe: per-trade ret std → annualised assuming ~6 trades/day, 252 days = 1512/yr
    daily_eq = eq.groupby(eq.index.date).last() if len(eq) else pd.Series([1.0])
    daily_ret = daily_eq.pct_change().dropna()
    sharpe = float((daily_ret.mean() / daily_ret.std() * np.sqrt(252))
                    if daily_ret.std() > 0 else 0.0)
    # Max DD on equity curve
    if len(eq):
        peak = eq.cummax()
        dd = (eq / peak - 1.0)
        max_dd = float(dd.min())
    else:
        max_dd = 0.0
    return {"label": label, "n_trades": len(trades),
            "compound": compound, "avg_bps": avg_bps,
            "win_rate": win_rate, "sharpe": sharpe,
            "max_dd": max_dd}


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir",   default="results/feature_matrix_v1/shards")
    ap.add_argument("--model-path",  default="results/model_v3/model_v3.pkl")
    ap.add_argument("--years",       nargs="+", default=["2025", "2026"])
    ap.add_argument("--k-max",       nargs="+", type=int, default=[1, 4])
    ap.add_argument("--trigger-x",   type=float, default=0.0075)
    ap.add_argument("--thresholds",  nargs="+", type=float,
                     default=[0.0, 0.55, 0.60, 0.65, 0.70])
    ap.add_argument("--output-dir",  default="results/backtest_v1")
    args = ap.parse_args()

    out_dir = REPO / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.model_path}")
    model = load_v3_model(REPO / args.model_path)

    print(f"Loading triggers from {args.shard_dir} for years {args.years}")
    parts = []
    for y in args.years:
        p = REPO / args.shard_dir / f"year={y}.pkl.gz"
        df = pd.read_pickle(p)
        df = df.loc[df["ret_5"] >= args.trigger_x].copy()
        parts.append(df)
    triggers = pd.concat(parts, ignore_index=True)
    triggers["timestamp"] = pd.to_datetime(triggers["timestamp"])
    triggers = triggers.sort_values("timestamp").reset_index(drop=True)
    print(f"  {len(triggers):,} trigger bars")

    print("Scoring triggers with v3 GBT...")
    triggers["pred_p"] = score_triggers(model, triggers)

    # ===== Backtest sweep =====
    rows = []
    eq_curves: dict[tuple, pd.Series] = {}
    print(f"\nThreshold × K sweep:")
    print(f"  {'τ':>6}  {'K':>3}  {'n_trades':>9}  "
          f"{'compound':>9}  {'avg_bps':>8}  {'win_rate':>9}  "
          f"{'sharpe':>7}  {'max_dd':>8}")
    for tau in args.thresholds:
        for K in args.k_max:
            trades, eq = simulate(triggers, tau, K)
            s = summarize(trades, eq, f"tau={tau:.2f},K={K}")
            rows.append({**s, "tau": tau, "K": K})
            eq_curves[(tau, K)] = eq
            print(f"  {tau:>5.2f}  {K:>3}  {s['n_trades']:>9,}  "
                  f"{s['compound']*100:>+8.2f}%  {s['avg_bps']:>+7.1f}  "
                  f"{s['win_rate']*100:>7.2f}%  {s['sharpe']:>7.2f}  "
                  f"{s['max_dd']*100:>+7.2f}%")
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "sweep_summary.csv", index=False)

    # ===== Per-year breakdown for the K=1 sweep =====
    print(f"\nPer-year compound (K=1):")
    print(f"  {'τ':>6}  " + "  ".join(f"{y:>11}" for y in args.years)
          + f"   {'total':>11}")
    for tau in args.thresholds:
        trades, _ = simulate(triggers, tau, 1)
        if not trades:
            print(f"  {tau:>5.2f}  " + "  ".join("   no trades" for _ in args.years))
            continue
        tdf = pd.DataFrame([t.__dict__ for t in trades])
        tdf["year"] = tdf["timestamp"].dt.year.astype(str)
        cells = []
        running = 1.0
        for y in args.years:
            yt = tdf.loc[tdf["year"] == y]
            comp = (1.0 + yt["net_ret"]).prod() - 1.0 if len(yt) else 0.0
            cells.append(f"{comp*100:>+9.2f}% ({len(yt):>3,})")
            running *= (1.0 + comp)
        cells.append(f"{(running-1.0)*100:>+9.2f}%")
        print(f"  {tau:>5.2f}  " + "  ".join(cells))

    # ===== Save best equity curve =====
    best = summary.loc[summary["compound"].idxmax()]
    print(f"\nBest combo: τ={best['tau']:.2f}, K={best['K']}, "
          f"compound={best['compound']*100:+.2f}%, sharpe={best['sharpe']:.2f}")
    best_eq = eq_curves[(best["tau"], best["K"])]
    best_eq.to_csv(out_dir / "best_equity.csv", header=["equity"])

    # Strategy A (baseline) equity for visual comparison
    baseline_eq = eq_curves[(0.0, int(best["K"]))]
    baseline_eq.to_csv(out_dir / "baseline_equity.csv", header=["equity"])

    # Pickle equity curves for plotting
    with (out_dir / "equity_curves.pkl").open("wb") as f:
        pickle.dump({k: v for k, v in eq_curves.items()}, f)

    print(f"\n→ outputs in {out_dir}")


if __name__ == "__main__":
    main()

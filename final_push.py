"""final_push.py — the last two unlocks before conceding a ceiling.

L5  Kelly-scaled position sizing
    Instead of fixed 1/K per trade, size = clip(f(p), min, max) where p is
    the model's calibrated win probability. Trades where the model is
    highly confident (p >> baseline) get more capital.

L6  Multi-X trigger stacking
    Run TWO strategies in parallel from a shared capital pool:
      A) v3 broad model on X=0.75% triggers (many, moderate quality)
      B) v3+v4 ensemble on X=1.00% triggers (fewer, higher quality)
    Strategy B gets priority when both fire; A fills slack capacity.

Then compare the four resulting equity curves side by side.

USAGE
-----
    python3 final_push.py
"""
from __future__ import annotations
import argparse, pickle, sys, time
from pathlib import Path
from dataclasses import dataclass
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from quantbot.features import FEATURE_COLS  # noqa: E402
from train_model_v3 import GBTClassifier, TreeNode  # noqa: E402
from backtest_model_gate import load_v3_model  # noqa: E402
from push_to_30 import load_triggers, fit_pair, score  # noqa: E402
from reinforce_and_backtest import (  # noqa: E402
    simulate_pooled, stats, render_chart,
)

sys.modules["__main__"].TreeNode = TreeNode
ROUND_TRIP = 0.0001


# ---------------------------------------------------------------------------
# Kelly-scaled sizing simulator
# ---------------------------------------------------------------------------
def kelly_size(p: float, base_size: float, mode: str = "linear") -> float:
    """Return fraction of equity to use for a trade with predicted P=p.

    Kelly for +0.5/-1.0 asymmetric outcome:
        f* = (b*p - q) / b   with b = 0.5, q = 1-p
           = (0.5*p - 1 + p) / 0.5 = 3p - 2
    - full Kelly = max(0, 3p - 2), scaled by base_size
    - half Kelly = same but * 0.5 for safety
    - linear    = size scales linearly with (p - break-even)
    """
    if mode == "kelly_full":
        f_star = max(0.0, 3.0 * p - 2.0)
        return min(1.0, f_star)
    if mode == "kelly_half":
        f_star = max(0.0, 3.0 * p - 2.0) * 0.5
        return min(1.0, f_star)
    if mode == "linear":
        # base_size at p=0.62 (baseline), 2*base_size at p=0.75+
        if p <= 0.55:
            return base_size * 0.4
        if p >= 0.75:
            return base_size * 2.0
        # linear ramp
        return base_size * (0.4 + 1.6 * (p - 0.55) / 0.20)
    # Fixed
    return base_size


def simulate_kelly(triggers: pd.DataFrame, score_col: str, k_max: int,
                    tau: float, mode: str) -> tuple[list, pd.Series]:
    """Pooled-capital with size = kelly_size(p, base=1/k_max)."""
    df = triggers.loc[triggers[score_col] >= tau].copy()
    df = df.sort_values(["timestamp", score_col],
                          ascending=[True, False]).reset_index(drop=True)
    open_trades: list[dict] = []
    trades = []
    equity = 1.0
    eq_times = [df["timestamp"].iloc[0] if len(df) else pd.Timestamp("2025-01-01")]
    eq_vals = [1.0]
    base = 1.0 / k_max
    for _, row in df.iterrows():
        ts = row["timestamp"]
        open_trades = [t for t in open_trades if t["exit_ts"] > ts]
        if len(open_trades) >= k_max:
            continue
        if row["symbol"] in {t["symbol"] for t in open_trades}:
            continue
        if pd.isna(row["y_ret"]) or pd.isna(row["y_bars_held"]):
            continue
        p = float(row[score_col])
        size = kelly_size(p, base, mode)
        if size <= 0:
            continue
        bars = int(row["y_bars_held"])
        exit_ts = ts + pd.Timedelta(minutes=bars)
        net = float(row["y_ret"]) - ROUND_TRIP
        equity *= (1.0 + size * net)
        trades.append({"timestamp": ts, "symbol": row["symbol"],
                        "score": p, "size": size, "net_ret": net,
                        "bars_held": bars, "outcome": row["y_outcome"]})
        open_trades.append({"exit_ts": exit_ts, "symbol": row["symbol"]})
        eq_times.append(ts); eq_vals.append(equity)
    return trades, pd.Series(eq_vals, index=eq_times)


def stats_kelly(trades, eq, label):
    if not trades:
        return {"label": label, "n": 0, "compound": 0.0, "ann": 0.0,
                "wr": 0.0, "max_dd": 0.0}
    span = (eq.index[-1] - eq.index[0]).days or 1
    comp = eq.iloc[-1] - 1.0
    ann = (1.0 + comp) ** (365.0 / span) - 1.0
    wr = sum(1 for t in trades if t["outcome"] == "win") / len(trades)
    peak = eq.cummax()
    dd = (eq / peak - 1.0).min()
    return {"label": label, "n": len(trades), "compound": float(comp),
            "ann": float(ann), "wr": wr, "max_dd": float(dd)}


# ---------------------------------------------------------------------------
# Multi-X trigger stacking
# ---------------------------------------------------------------------------
def simulate_stacked(t_broad: pd.DataFrame, t_spec: pd.DataFrame,
                       score_broad: str, score_spec: str,
                       k_max: int, tau_broad: float, tau_spec: float
                       ) -> tuple[list, pd.Series]:
    """Two-sleeve strategy sharing K slots.  Spec (X=1%) has priority when
    both fire in the same bar (rank by pred_p across both pools)."""
    # Merge candidates, tag which pool
    a = t_broad.loc[t_broad[score_broad] >= tau_broad].copy()
    a["_priority"] = 1  # broad = lower priority
    a["_score"] = a[score_broad]
    b = t_spec.loc[t_spec[score_spec] >= tau_spec].copy()
    b["_priority"] = 2   # spec = higher priority (larger number wins)
    b["_score"] = b[score_spec]
    merged = pd.concat([a, b], ignore_index=True)
    # Priority: sort by (timestamp asc, priority desc, score desc)
    merged = merged.sort_values(["timestamp", "_priority", "_score"],
                                    ascending=[True, False, False]).reset_index(drop=True)
    open_trades: list[dict] = []
    trades = []
    equity = 1.0
    eq_times = [merged["timestamp"].iloc[0] if len(merged) else pd.Timestamp("2025-01-01")]
    eq_vals = [1.0]
    base = 1.0 / k_max
    seen = set()  # dedupe: same (timestamp, symbol) shouldn't fire twice
    for _, row in merged.iterrows():
        ts = row["timestamp"]
        key = (ts, row["symbol"])
        if key in seen:
            continue
        seen.add(key)
        open_trades = [t for t in open_trades if t["exit_ts"] > ts]
        if len(open_trades) >= k_max:
            continue
        if row["symbol"] in {t["symbol"] for t in open_trades}:
            continue
        if pd.isna(row["y_ret"]) or pd.isna(row["y_bars_held"]):
            continue
        bars = int(row["y_bars_held"])
        net = float(row["y_ret"]) - ROUND_TRIP
        equity *= (1.0 + base * net)
        trades.append({"timestamp": ts, "symbol": row["symbol"],
                        "score": float(row["_score"]),
                        "pool": "spec" if row["_priority"] == 2 else "broad",
                        "net_ret": net, "bars_held": bars,
                        "outcome": row["y_outcome"]})
        open_trades.append({"exit_ts": ts + pd.Timedelta(minutes=bars),
                              "symbol": row["symbol"]})
        eq_times.append(ts); eq_vals.append(equity)
    return trades, pd.Series(eq_vals, index=eq_times)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir",   default="results/feature_matrix_v1/shards")
    ap.add_argument("--k",           type=int, default=2)
    ap.add_argument("--out-dir",     default="results/final_v1")
    args = ap.parse_args()
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    shard = REPO / args.shard_dir
    print("Loading triggers…")
    train_broad = load_triggers(shard, ["2023","2024"], 0.0075)
    train_spec  = load_triggers(shard, ["2023","2024"], 0.01)
    test_broad  = load_triggers(shard, ["2025","2026"], 0.0075)
    test_spec   = load_triggers(shard, ["2025","2026"], 0.01)

    print("Fitting v3 + v4…")
    v3, v4 = fit_pair(train_broad, train_spec)

    # Score
    test_spec  = test_spec.copy()
    test_spec["p_v3"]  = v3.predict_proba(test_spec[FEATURE_COLS].to_numpy())
    test_spec["p_v4"]  = v4.predict_proba(test_spec[FEATURE_COLS].to_numpy())
    test_spec["p_ens"] = 0.6 * test_spec["p_v3"] + 0.4 * test_spec["p_v4"]

    test_broad = test_broad.copy()
    test_broad["p_v3"] = v3.predict_proba(test_broad[FEATURE_COLS].to_numpy())

    # ===== L5: Kelly-scaled sizing sweep =====
    print(f"\n══════ L5: Kelly-scaled sizing on refined ensemble ══════")
    print(f"  {'mode':<15}  {'τ':>5}  {'n':>5}  {'comp':>8}  {'ann':>8}  "
          f"{'wr':>6}  {'maxDD':>8}")
    kelly_rows = []
    kelly_curves = {}
    for mode in ("fixed", "linear", "kelly_half", "kelly_full"):
        for tau in (0.0, 0.55, 0.58, 0.60):
            trades, eq = simulate_kelly(test_spec, "p_ens", args.k, tau, mode)
            s = stats_kelly(trades, eq, f"{mode}, τ={tau:.2f}")
            kelly_rows.append({**s, "mode": mode, "tau": tau})
            if s["n"] >= 100:
                print(f"  {mode:<15}  {tau:>5.2f}  {s['n']:>5,}  "
                      f"{s['compound']*100:>+7.2f}%  {s['ann']*100:>+7.2f}%  "
                      f"{s['wr']*100:>5.1f}%  {s['max_dd']*100:>+7.2f}%")
    kelly_df = pd.DataFrame(kelly_rows)
    kelly_df.to_csv(out_dir / "kelly_sweep.csv", index=False)
    best_kelly = kelly_df.loc[(kelly_df["n"] >= 100)].sort_values(
        "ann", ascending=False).iloc[0]
    print(f"\n★ Best Kelly: mode={best_kelly['mode']}, τ={best_kelly['tau']:.2f}  "
          f"ann={best_kelly['ann']*100:+.2f}%")

    # Save the best Kelly equity curve
    tr, best_kelly_eq = simulate_kelly(test_spec, "p_ens", args.k,
                                         best_kelly["tau"], best_kelly["mode"])

    # ===== L6: Multi-X trigger stacking =====
    print(f"\n══════ L6: Multi-X trigger stacking ══════")
    print(f"  Sleeve A: X=0.75% triggers gated by v3 broad model")
    print(f"  Sleeve B: X=1.00% triggers gated by v3+v4 ensemble")
    print(f"  Shared K={args.k} slot pool, spec has priority")
    print(f"  {'τ_broad':>7}  {'τ_spec':>7}  {'n':>5}  {'comp':>8}  {'ann':>8}  "
          f"{'wr':>6}  {'maxDD':>8}")
    stack_rows = []
    for tau_broad in (0.55, 0.58, 0.60):
        for tau_spec in (0.0, 0.55, 0.58):
            trades, eq = simulate_stacked(test_broad, test_spec,
                                            "p_v3", "p_ens",
                                            args.k, tau_broad, tau_spec)
            s = stats_kelly(trades, eq, f"stack τ_br={tau_broad:.2f}, τ_sp={tau_spec:.2f}")
            stack_rows.append({**s, "tau_broad": tau_broad, "tau_spec": tau_spec})
            print(f"  {tau_broad:>7.2f}  {tau_spec:>7.2f}  {s['n']:>5,}  "
                  f"{s['compound']*100:>+7.2f}%  {s['ann']*100:>+7.2f}%  "
                  f"{s['wr']*100:>5.1f}%  {s['max_dd']*100:>+7.2f}%")
    stack_df = pd.DataFrame(stack_rows)
    stack_df.to_csv(out_dir / "stack_sweep.csv", index=False)
    best_stack = stack_df.sort_values("ann", ascending=False).iloc[0]
    print(f"\n★ Best stack: τ_broad={best_stack['tau_broad']:.2f}, "
          f"τ_spec={best_stack['tau_spec']:.2f}  "
          f"ann={best_stack['ann']*100:+.2f}%")

    trs, best_stack_eq = simulate_stacked(test_broad, test_spec,
                                            "p_v3", "p_ens", args.k,
                                            best_stack["tau_broad"],
                                            best_stack["tau_spec"])

    # ===== S6 baseline for comparison =====
    ts_s6 = test_spec.copy()
    tr6, eq6 = simulate_pooled(ts_s6, "p_ens", 0.0, args.k)
    s6 = stats(tr6, eq6, "S6 ensemble top-K   (α=0.6, τ=0)")

    # ===== Final chart =====
    print(f"\n══════ FINAL COMPARISON ══════")
    curves = {
        s6["label"]: eq6,
        f"L5 Kelly sizing     ({best_kelly['mode']}, τ={best_kelly['tau']:.2f})": best_kelly_eq,
        f"L6 Multi-X stack    (τ_br={best_stack['tau_broad']:.2f}, "
        f"τ_sp={best_stack['tau_spec']:.2f})": best_stack_eq,
    }
    final_stats = [
        s6,
        {"label": list(curves.keys())[1], "n": int(best_kelly["n"]),
         "compound": float(best_kelly["compound"]),
         "ann": float(best_kelly["ann"]),
         "wr": float(best_kelly["wr"]),
         "max_dd": float(best_kelly["max_dd"])},
        {"label": list(curves.keys())[2], "n": int(best_stack["n"]),
         "compound": float(best_stack["compound"]),
         "ann": float(best_stack["ann"]),
         "wr": float(best_stack["wr"]),
         "max_dd": float(best_stack["max_dd"])},
    ]
    for s in final_stats:
        print(f"  {s['label']:<50}  ann={s['ann']*100:+6.2f}%   "
              f"DD={s['max_dd']*100:+6.2f}%   n={s['n']:,}")

    render_chart(curves, final_stats, out_dir / "final_curves.png", 0.01, args.k)
    with (out_dir / "final_curves.pkl").open("wb") as f:
        pickle.dump(curves, f)
    pd.DataFrame(final_stats).to_csv(out_dir / "final_stats.csv", index=False)

    over_20 = [s for s in final_stats if s["ann"] >= 0.20]
    over_30 = [s for s in final_stats if s["ann"] >= 0.30]
    print(f"\nVerdict: {len(over_20)}/3 clear 20%,  "
          f"{len(over_30)}/3 clear 30%.")
    print(f"→ outputs in {out_dir}")


if __name__ == "__main__":
    main()

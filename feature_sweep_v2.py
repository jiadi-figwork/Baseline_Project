"""feature_sweep_v2.py — stop-aware conditional probability sweep.

For every (N, X, M, Y, Z) combination, measure across the universe:

    P( target Y hit within next M bars  BEFORE  stop -Z hit |
       close[t] / close[t-N] - 1 >= X )

The denominator is "triggered bars" (lookback ≥ X).  The numerator is
"trades that would have closed at +Y before being stopped at -Z."  Unlike
the original feature_sweep, this metric is *directly tradable* — it
accounts for the stop-loss interaction with the target.

Sweep parameters (defaults):
  N = [5, 10, 15, 30]              lookback bars
  X = [0.003, 0.005, 0.0075, 0.01] lookback move threshold
  M = [30, 60, 120]                forward window (bars)
  Y = [0.005, 0.0075, 0.01]        forward target (fraction)
  Z = [0.003, 0.005, 0.0075, 0.01] stop-loss (fraction)

That's 4 × 4 × 3 × 3 × 4 = 576 combinations.

Train: 2023-2024; Test (out-of-sample): 2025-2026.

Output (under --out-dir):
  sweep_v2_table.csv   per-combo counts + tradable_p + expectancy, train+test
  top_test.csv         best combos ranked by test tradable_p
  top_expectancy.csv   best by test expectancy (= win × Y − loss × Z)

Run:
  python3 feature_sweep_v2.py --all-stocks
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from run_dynamic_intraday import (  # noqa: E402
    DATA_DIRS, _load_universe, _slice_rth, STOCKS_50_BY_ADV,
)

DEFAULT_N = [5, 10, 15, 30]
DEFAULT_X = [0.003, 0.005, 0.0075, 0.01]
DEFAULT_M = [30, 60, 120]
DEFAULT_Y = [0.005, 0.0075, 0.01]
DEFAULT_Z = [0.003, 0.005, 0.0075, 0.01]
TRAIN_YEARS = ["2023", "2024"]
TEST_YEARS = ["2025", "2026"]


def _evaluate_one_day(close: np.ndarray, ns, xs, ms, ys, zs,
                       counters: dict) -> None:
    """For one day's close array, update counters[(N,X,M,Y,Z)] = [wins, losses, timeouts]."""
    n = len(close)
    M_max = max(ms)
    N_max = max(ns)
    if n < N_max + M_max + 2:
        return

    # Lookback returns per N
    lookback = {}
    for N in ns:
        shifted = np.concatenate([np.full(N, np.nan), close[:-N]])
        lookback[N] = close / shifted - 1.0

    # Forward returns matrix: fwd[t, k] = close[t+k] / close[t] - 1 for k=1..M_max
    fwd = np.full((n, M_max + 1), np.nan, dtype=np.float32)
    for k in range(1, M_max + 1):
        fwd[: n - k, k] = (close[k:] / close[: n - k] - 1.0).astype(np.float32)

    # For each forward window M, find first target / stop hit per bar
    for M in ms:
        # Only look within window 1..M
        window = fwd[:, 1: M + 1]                    # shape (n, M)
        valid_for_window = np.arange(n) + M < n        # has full forward window
        for Y in ys:
            target_hit = window >= Y
            has_target = target_hit.any(axis=1)
            # argmax returns 0 if all False — guard with has_target
            first_target = np.where(has_target,
                                      target_hit.argmax(axis=1),
                                      M + 999).astype(np.int32)
            for Z in zs:
                stop_hit = window <= -Z
                has_stop = stop_hit.any(axis=1)
                first_stop = np.where(has_stop,
                                        stop_hit.argmax(axis=1),
                                        M + 999).astype(np.int32)
                win_mask = first_target < first_stop
                loss_mask = first_stop < first_target
                timeout_mask = (~has_target) & (~has_stop)
                # Per (N, X) trigger
                for N in ns:
                    lb = lookback[N]
                    for X in xs:
                        trig = (lb >= X) & valid_for_window & ~np.isnan(lb)
                        w = int((trig & win_mask).sum())
                        l = int((trig & loss_mask).sum())
                        to = int((trig & timeout_mask).sum())
                        if w == 0 and l == 0 and to == 0:
                            continue
                        key = (N, X, M, Y, Z)
                        c = counters.get(key)
                        if c is None:
                            counters[key] = [w, l, to]
                        else:
                            c[0] += w
                            c[1] += l
                            c[2] += to


def _walk_universe(years: list[str], symbols: list[str],
                    ns, xs, ms, ys, zs) -> dict:
    counters: dict = {}
    for y_ in years:
        ddir = REPO / DATA_DIRS[y_]
        if not ddir.exists():
            continue
        uni = _load_universe(ddir, symbols)
        if not uni:
            continue
        days = sorted({d.normalize() for df in uni.values()
                       for d in df.index.normalize().unique()})
        print(f"  [{y_}] {len(uni)} symbols × {len(days)} days")
        for sym, bars in uni.items():
            for day in days:
                rth = _slice_rth(bars, day)
                if rth.empty or len(rth) < 60:
                    continue
                close = rth["Close"].astype(float).values
                _evaluate_one_day(close, ns, xs, ms, ys, zs, counters)
        del uni
    return counters


def _build_table(c_train: dict, c_test: dict) -> pd.DataFrame:
    rows = []
    keys = set(c_train) | set(c_test)
    for (N, X, M, Y, Z) in sorted(keys):
        wt, lt, ot = c_train.get((N, X, M, Y, Z), [0, 0, 0])
        wv, lv, ov = c_test.get((N, X, M, Y, Z), [0, 0, 0])
        nt = wt + lt + ot
        nv = wv + lv + ov
        tp_train = wt / nt if nt > 0 else float("nan")
        tp_test  = wv / nv if nv > 0 else float("nan")
        # Expectancy = P(win)*Y - P(loss)*Z (assume timeouts ~zero)
        # Real avg_loss is ~−1.14×Z, avg_win is ~+1.05×Y due to bar granularity;
        # approximate with the trigger thresholds for the sweep.
        exp_train = (wt * Y - lt * Z) / nt if nt > 0 else float("nan")
        exp_test  = (wv * Y - lv * Z) / nv if nv > 0 else float("nan")
        drift = (abs(tp_test - tp_train) / tp_train
                 if pd.notna(tp_train) and tp_train > 0 else float("nan"))
        rows.append({
            "N": N, "X": X, "M": M, "Y": Y, "Z": Z,
            "n_trig_train": nt,
            "wins_train": wt, "losses_train": lt, "timeouts_train": ot,
            "tradable_p_train": tp_train,
            "expectancy_train": exp_train,
            "n_trig_test": nv,
            "wins_test": wv, "losses_test": lv, "timeouts_test": ov,
            "tradable_p_test": tp_test,
            "expectancy_test": exp_test,
            "drift_pct": drift,
        })
    return pd.DataFrame(rows)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=None)
    p.add_argument("--all-stocks", action="store_true")
    p.add_argument("--train-years", nargs="+", default=TRAIN_YEARS)
    p.add_argument("--test-years",  nargs="+", default=TEST_YEARS)
    p.add_argument("--n-values", nargs="+", type=int, default=DEFAULT_N)
    p.add_argument("--x-values", nargs="+", type=float, default=DEFAULT_X)
    p.add_argument("--m-values", nargs="+", type=int, default=DEFAULT_M)
    p.add_argument("--y-values", nargs="+", type=float, default=DEFAULT_Y)
    p.add_argument("--z-values", nargs="+", type=float, default=DEFAULT_Z)
    p.add_argument("--min-sample", type=int, default=2000)
    p.add_argument("--out-dir", default="results/feature_sweep_v2")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.all_stocks:
        symbols = list(STOCKS_50_BY_ADV)
    else:
        symbols = args.symbols or list(STOCKS_50_BY_ADV)

    print("=" * 86)
    print(f" feature_sweep_v2  symbols={len(symbols)}  train={args.train_years}  test={args.test_years}")
    print(f"  N = {args.n_values}")
    print(f"  X = {args.x_values}")
    print(f"  M = {args.m_values}")
    print(f"  Y = {args.y_values}")
    print(f"  Z = {args.z_values}")
    n_combos = (len(args.n_values) * len(args.x_values) *
                len(args.m_values) * len(args.y_values) * len(args.z_values))
    print(f"  combinations: {n_combos}")
    print("=" * 86)

    print("\n[1/3] Training period...")
    c_train = _walk_universe(args.train_years, symbols,
                              args.n_values, args.x_values, args.m_values,
                              args.y_values, args.z_values)
    print(f"  combinations populated: {len(c_train)}")

    print("\n[2/3] Test period...")
    c_test = _walk_universe(args.test_years, symbols,
                             args.n_values, args.x_values, args.m_values,
                             args.y_values, args.z_values)
    print(f"  combinations populated: {len(c_test)}")

    print("\n[3/3] Building sweep table...")
    df = _build_table(c_train, c_test)
    df.to_csv(out_dir / "sweep_v2_table.csv", index=False, float_format="%.5f")

    actionable = df[(df.n_trig_train >= args.min_sample) &
                     (df.tradable_p_train >= 0.5)]
    top_test = (actionable
                .sort_values("tradable_p_test", ascending=False)
                .head(30))
    top_exp = (actionable
               .sort_values("expectancy_test", ascending=False)
               .head(30))
    top_test.to_csv(out_dir / "top_test.csv", index=False, float_format="%.5f")
    top_exp.to_csv(out_dir / "top_expectancy.csv", index=False, float_format="%.5f")

    print("\n" + "=" * 110)
    print(f" Top-15 by TEST tradable_p (min n_trig_train = {args.min_sample}, tradable_p_train ≥ 0.50)")
    print("=" * 110)
    cols = ["N","X","M","Y","Z","n_trig_train","tradable_p_train","expectancy_train",
            "n_trig_test","tradable_p_test","expectancy_test","drift_pct"]
    if top_test.empty:
        print("  (none — try lower --min-sample or wider thresholds)")
    else:
        print(top_test[cols].head(15).to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n" + "=" * 110)
    print(f" Top-15 by TEST EXPECTANCY = win_rate*Y − loss_rate*Z (per-trade gross)")
    print("=" * 110)
    if top_exp.empty:
        print("  (none)")
    else:
        print(top_exp[cols].head(15).to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))

    print(f"\n  Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

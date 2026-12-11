"""feature_sweep_v3.py — ATR-adaptive momentum-continuation sweep.

Same conditional probability as v2, but with thresholds expressed as
multiples of the symbol's *current* 1-bar ATR_pct (= ATR_30 / close).
This normalizes the trigger and the exit levels across symbols and
across vol regimes — a 0.75% pop on a calm stock and a 0.75% pop on
TSLA are very different events in σ units.

For every (N, mX, M, mY, mZ) combination, measure:

    P( target Y_t hit within next M bars BEFORE stop Z_t |
       close[t]/close[t-N] - 1  >=  X_t )
    where X_t = mX · atr_pct[t]  (lookback move scaled to current vol)
          Y_t = mY · atr_pct[t]  (target scaled)
          Z_t = mZ · atr_pct[t]  (stop scaled)
    locked at entry bar — the thresholds don't drift during the trade.

Sweep parameters (defaults, calibrated to universe median ATR ≈ 0.06%):
  N  = [5, 10, 15]
  mX = [8, 12, 16, 20]   → X ≈ 0.48–1.2%  at median ATR
  M  = [30, 60, 120]
  mY = [6, 8, 10]        → Y ≈ 0.36–0.6%
  mZ = [12, 16, 20]      → Z ≈ 0.72–1.2%

That's 3 × 4 × 3 × 3 × 3 = 324 combinations.

Output (under --out-dir):
  sweep_v3_table.csv   per-combo counts + tradable_p, train+test
  top_test.csv         best combos by test tradable_p
  top_expectancy.csv   best by test expectancy = win_rate*mY - loss_rate*mZ
                        (in ATR-unit terms; multiply by realized ATR
                        in trading to get dollar return)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from run_dynamic_intraday import (  # noqa: E402
    DATA_DIRS, _load_universe, _slice_rth, STOCKS_50_BY_ADV,
)


DEFAULT_N   = [5, 10, 15]
DEFAULT_MX  = [8, 12, 16, 20]
DEFAULT_M   = [30, 60, 120]
DEFAULT_MY  = [6, 8, 10]
DEFAULT_MZ  = [12, 16, 20]
ATR_WINDOW  = 30
TRAIN_YEARS = ["2023", "2024"]
TEST_YEARS  = ["2025", "2026"]


def _compute_atr_pct(close: np.ndarray, high: np.ndarray, low: np.ndarray,
                       window: int) -> np.ndarray:
    """Return rolling-mean true range as a fraction of close."""
    n = len(close)
    prev_close = np.concatenate([[np.nan], close[:-1]])
    tr = np.maximum.reduce([
        high - low,
        np.abs(high - prev_close),
        np.abs(low - prev_close),
    ])
    # Rolling mean — naive but n is small (~390 bars/day).
    atr = pd.Series(tr).rolling(window, min_periods=window).mean().values
    return atr / close


def _evaluate_one_day(close: np.ndarray, atr_pct: np.ndarray,
                       ns, mxs, ms, mys, mzs, counters: dict) -> None:
    n = len(close)
    M_max = max(ms)
    N_max = max(ns)
    if n < N_max + M_max + ATR_WINDOW + 2:
        return

    # Lookback returns per N
    lookback = {}
    for N in ns:
        shifted = np.concatenate([np.full(N, np.nan), close[:-N]])
        lookback[N] = close / shifted - 1.0

    # Forward returns matrix
    fwd = np.full((n, M_max + 1), np.nan, dtype=np.float32)
    for k in range(1, M_max + 1):
        fwd[: n - k, k] = (close[k:] / close[: n - k] - 1.0).astype(np.float32)

    valid_atr = ~np.isnan(atr_pct)

    for M in ms:
        window = fwd[:, 1: M + 1]
        valid_window = np.arange(n) + M < n
        for mY in mys:
            target_thresh = (mY * atr_pct)[:, None]    # shape (n, 1) broadcast
            target_hit = window >= target_thresh
            has_target = target_hit.any(axis=1)
            first_target = np.where(has_target,
                                      target_hit.argmax(axis=1),
                                      M + 999).astype(np.int32)
            for mZ in mzs:
                stop_thresh = -(mZ * atr_pct)[:, None]
                stop_hit = window <= stop_thresh
                has_stop = stop_hit.any(axis=1)
                first_stop = np.where(has_stop,
                                        stop_hit.argmax(axis=1),
                                        M + 999).astype(np.int32)
                win_mask = first_target < first_stop
                loss_mask = first_stop < first_target
                timeout_mask = (~has_target) & (~has_stop) & valid_window
                for N in ns:
                    lb = lookback[N]
                    for mX in mxs:
                        trig = ((lb >= mX * atr_pct) &
                                 valid_window & valid_atr &
                                 ~np.isnan(lb))
                        w = int((trig & win_mask).sum())
                        l = int((trig & loss_mask).sum())
                        to = int((trig & timeout_mask).sum())
                        if w == 0 and l == 0 and to == 0:
                            continue
                        key = (N, mX, M, mY, mZ)
                        c = counters.get(key)
                        if c is None:
                            counters[key] = [w, l, to]
                        else:
                            c[0] += w; c[1] += l; c[2] += to


def _walk_universe(years, symbols, ns, mxs, ms, mys, mzs):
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
                if rth.empty or len(rth) < ATR_WINDOW + 60:
                    continue
                close = rth["Close"].astype(float).values
                high  = rth["High"].astype(float).values
                low   = rth["Low"].astype(float).values
                atr_pct = _compute_atr_pct(close, high, low, ATR_WINDOW)
                _evaluate_one_day(close, atr_pct, ns, mxs, ms, mys, mzs, counters)
        del uni
    return counters


def _build_table(c_train: dict, c_test: dict) -> pd.DataFrame:
    rows = []
    keys = set(c_train) | set(c_test)
    for (N, mX, M, mY, mZ) in sorted(keys):
        wt, lt, ot = c_train.get((N, mX, M, mY, mZ), [0, 0, 0])
        wv, lv, ov = c_test.get((N, mX, M, mY, mZ), [0, 0, 0])
        nt = wt + lt + ot
        nv = wv + lv + ov
        tp_tr = wt / nt if nt > 0 else float("nan")
        tp_te = wv / nv if nv > 0 else float("nan")
        # Expectancy in ATR-units (multiply by realized ATR_pct to get $ return)
        exp_tr = (wt * mY - lt * mZ) / nt if nt > 0 else float("nan")
        exp_te = (wv * mY - lv * mZ) / nv if nv > 0 else float("nan")
        drift = (abs(tp_te - tp_tr) / tp_tr
                 if pd.notna(tp_tr) and tp_tr > 0 else float("nan"))
        rows.append({
            "N": N, "mX": mX, "M": M, "mY": mY, "mZ": mZ,
            "n_trig_train": nt, "wins_train": wt, "losses_train": lt,
            "tradable_p_train": tp_tr, "exp_atr_train": exp_tr,
            "n_trig_test": nv, "wins_test": wv, "losses_test": lv,
            "tradable_p_test": tp_te, "exp_atr_test": exp_te,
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
    p.add_argument("--n-values",  nargs="+", type=int,  default=DEFAULT_N)
    p.add_argument("--mx-values", nargs="+", type=float, default=DEFAULT_MX)
    p.add_argument("--m-values",  nargs="+", type=int,  default=DEFAULT_M)
    p.add_argument("--my-values", nargs="+", type=float, default=DEFAULT_MY)
    p.add_argument("--mz-values", nargs="+", type=float, default=DEFAULT_MZ)
    p.add_argument("--min-sample", type=int, default=2000)
    p.add_argument("--out-dir", default="results/feature_sweep_v3")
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
    print(f" feature_sweep_v3 (ATR-adaptive)  symbols={len(symbols)}")
    print(f"   N  = {args.n_values}")
    print(f"   mX = {args.mx_values}  (trigger as ATR multiples)")
    print(f"   M  = {args.m_values}")
    print(f"   mY = {args.my_values}  (target as ATR multiples)")
    print(f"   mZ = {args.mz_values}  (stop as ATR multiples)")
    combos = (len(args.n_values)*len(args.mx_values)*len(args.m_values)
              *len(args.my_values)*len(args.mz_values))
    print(f"   combinations: {combos}")
    print(f"   train={args.train_years}  test={args.test_years}")
    print("=" * 86)

    print("\n[1/3] Training period...")
    c_train = _walk_universe(args.train_years, symbols,
                              args.n_values, args.mx_values, args.m_values,
                              args.my_values, args.mz_values)
    print(f"  combos: {len(c_train)}")

    print("\n[2/3] Test period...")
    c_test = _walk_universe(args.test_years, symbols,
                             args.n_values, args.mx_values, args.m_values,
                             args.my_values, args.mz_values)
    print(f"  combos: {len(c_test)}")

    print("\n[3/3] Building table...")
    df = _build_table(c_train, c_test)
    df.to_csv(out_dir / "sweep_v3_table.csv", index=False, float_format="%.5f")

    actionable = df[(df.n_trig_train >= args.min_sample) &
                     (df.tradable_p_train >= 0.50)]
    top_test = actionable.sort_values("tradable_p_test", ascending=False).head(30)
    top_exp  = actionable.sort_values("exp_atr_test", ascending=False).head(30)
    top_test.to_csv(out_dir / "top_test.csv", index=False, float_format="%.5f")
    top_exp.to_csv(out_dir / "top_expectancy.csv", index=False, float_format="%.5f")

    cols = ["N","mX","M","mY","mZ","n_trig_train","tradable_p_train",
            "exp_atr_train","n_trig_test","tradable_p_test","exp_atr_test",
            "drift_pct"]
    print("\n" + "=" * 110)
    print(f" Top-15 by TEST tradable_p")
    print("=" * 110)
    if top_test.empty:
        print("  (none)")
    else:
        print(top_test[cols].head(15).to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n" + "=" * 110)
    print(f" Top-15 by TEST expectancy (ATR-units; multiply by ~0.06% for $-return estimate)")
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

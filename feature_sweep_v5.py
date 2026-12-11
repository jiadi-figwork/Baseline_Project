"""feature_sweep_v5.py — Y/Z payoff sweep with context filters fixed.

Now that the v4 filters (volume × SPY × breadth) lift tradable_p from 64%
to ~66%, the 1:2 (Y=0.5%, Z=1.0%) payoff structure may no longer be the
optimum.  This sweep holds the base pattern + filters fixed and varies the
target/stop pair to find the best-expectancy (Y, Z) combination.

Filters fixed at the v4 winner:
  volume_min_ratio = 1.5
  spy_lookback_min = 0.001  (SPY also up at least 0.1%)
  breadth_min      = 0.6    (≥60% of universe with positive N-bar lookback)

Base pattern fixed:  N=5, X=0.0075, M=120

Sweep dimensions:
  Y ∈ [0.004, 0.005, 0.006, 0.0075, 0.01]   (target threshold, fraction)
  Z ∈ [0.0075, 0.01, 0.0125, 0.015]           (stop threshold, fraction)

That's 5 × 4 = 20 combinations.

For each (Y, Z) we report (train + test):
  n_trig, tradable_p, expectancy = (wins × Y − losses × Z) / n
  breakeven_p = Z / (Y + Z)            (win rate needed to break even gross)
  net_per_trade (assumes 5bp round-trip commission)

Run:
  python3 feature_sweep_v5.py --all-stocks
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
from run_ytd_universe_scanner import _find_csv, _load_symbol_data  # noqa: E402


# Fixed at v4 winner
BASE_N = 5
BASE_X = 0.0075
BASE_M = 120
VOL_RATIO = 1.5
SPY_MIN   = 0.001
BREADTH_MIN = 0.60

# Sweep dimensions
DEFAULT_Y = [0.004, 0.005, 0.006, 0.0075, 0.01]
DEFAULT_Z = [0.0075, 0.01, 0.0125, 0.015]

# Commission per side (fraction)
COMMISSION = 0.00005

TRAIN_YEARS = ["2023", "2024"]
TEST_YEARS  = ["2025", "2026"]
RTH_BARS_PER_DAY = 390


def _load_spy(year: str) -> pd.DataFrame | None:
    ddir = REPO / DATA_DIRS[year]
    if not ddir.exists():
        return None
    try:
        path = _find_csv(ddir, "SPY")
        return _load_symbol_data(path)
    except Exception:
        return None


def _evaluate_one_day(close: np.ndarray, volume: np.ndarray,
                       ts_index: pd.DatetimeIndex,
                       spy_lb: np.ndarray, breadth: np.ndarray,
                       daily_avg_n_vol: float,
                       ys: list[float], zs: list[float],
                       counters: dict) -> None:
    n = len(close)
    M = BASE_M
    if n < BASE_N + M + 2:
        return
    # Lookback ret
    shifted = np.concatenate([np.full(BASE_N, np.nan), close[:-BASE_N]])
    lookback = close / shifted - 1.0
    # Volume rolling sum
    roll_vol = pd.Series(volume).rolling(BASE_N, min_periods=BASE_N).sum().values
    vol_ratio = roll_vol / max(daily_avg_n_vol, 1e-9)

    # Forward returns
    fwd = np.full((n, M + 1), np.nan, dtype=np.float32)
    for k in range(1, M + 1):
        fwd[: n - k, k] = (close[k:] / close[: n - k] - 1.0).astype(np.float32)

    # Filter pass per bar (computed once)
    base_trig = (lookback >= BASE_X) & ~np.isnan(lookback)
    base_trig &= (vol_ratio >= VOL_RATIO)
    base_trig &= (spy_lb >= SPY_MIN)
    base_trig &= (breadth >= BREADTH_MIN)
    valid_window = np.arange(n) + M < n
    base_trig &= valid_window

    win = fwd[:, 1:M+1]
    for Y in ys:
        target_hit = win >= Y
        has_target = target_hit.any(axis=1)
        first_target = np.where(has_target, target_hit.argmax(axis=1),
                                  M + 999).astype(np.int32)
        for Z in zs:
            stop_hit = win <= -Z
            has_stop = stop_hit.any(axis=1)
            first_stop = np.where(has_stop, stop_hit.argmax(axis=1),
                                    M + 999).astype(np.int32)
            win_mask = (first_target < first_stop) & base_trig
            loss_mask = (first_stop < first_target) & base_trig
            timeout_mask = base_trig & ~has_target & ~has_stop
            w = int(win_mask.sum())
            l = int(loss_mask.sum())
            to = int(timeout_mask.sum())
            if w + l + to == 0:
                continue
            key = (Y, Z)
            c = counters.get(key)
            if c is None:
                counters[key] = [w, l, to]
            else:
                c[0] += w; c[1] += l; c[2] += to


def _walk_universe(years, symbols, ys, zs):
    counters: dict = {}
    for y_ in years:
        ddir = REPO / DATA_DIRS[y_]
        if not ddir.exists():
            continue
        uni = _load_universe(ddir, symbols)
        if not uni:
            continue
        spy_bars = _load_spy(y_)
        days = sorted({d.normalize() for df in uni.values()
                       for d in df.index.normalize().unique()})
        print(f"  [{y_}] {len(uni)} symbols × {len(days)} days")
        for day in days:
            # Compute breadth & spy lookbacks for this day
            day_uni = {}
            for sym, bars in uni.items():
                rth = _slice_rth(bars, day)
                if rth.empty or len(rth) < BASE_N + BASE_M + 5:
                    continue
                day_uni[sym] = rth
            if not day_uni:
                continue
            # Breadth per timestamp
            pos_count: dict = {}
            tot_count: dict = {}
            for sym, rth in day_uni.items():
                close = rth["Close"].astype(float)
                shifted = close.shift(BASE_N)
                lr = close / shifted - 1.0
                for ts, val in zip(rth.index, lr.values):
                    if pd.isna(val):
                        continue
                    tot_count[ts] = tot_count.get(ts, 0) + 1
                    if val >= 0:
                        pos_count[ts] = pos_count.get(ts, 0) + 1
            breadth_lookup = {ts: pos_count.get(ts, 0) / tot_count[ts]
                              for ts in tot_count}
            # SPY lookback per ts
            spy_lb_lookup: dict = {}
            if spy_bars is not None:
                spy_day = _slice_rth(spy_bars, day)
                if not spy_day.empty:
                    spy_close = spy_day["Close"].astype(float)
                    spy_shift = spy_close.shift(BASE_N)
                    spy_lb = spy_close / spy_shift - 1.0
                    for ts, val in zip(spy_day.index, spy_lb.values):
                        if pd.notna(val):
                            spy_lb_lookup[ts] = float(val)
            # Per symbol
            for sym, rth in day_uni.items():
                close = rth["Close"].astype(float).values
                volume = rth["Volume"].astype(float).values
                ts_idx = rth.index
                total_vol = volume.sum()
                daily_avg_n = total_vol * (BASE_N / RTH_BARS_PER_DAY) if total_vol > 0 else 1.0
                spy_arr = np.array([spy_lb_lookup.get(ts, 0.0) for ts in ts_idx],
                                     dtype=float)
                br_arr = np.array([breadth_lookup.get(ts, 0.0) for ts in ts_idx],
                                    dtype=float)
                _evaluate_one_day(close, volume, ts_idx, spy_arr, br_arr,
                                    daily_avg_n, ys, zs, counters)
        del uni, spy_bars
    return counters


def _build_table(c_train: dict, c_test: dict) -> pd.DataFrame:
    rows = []
    keys = set(c_train) | set(c_test)
    for (Y, Z) in sorted(keys):
        wt, lt, ot = c_train.get((Y, Z), [0, 0, 0])
        wv, lv, ov = c_test.get((Y, Z), [0, 0, 0])
        nt = wt + lt + ot
        nv = wv + lv + ov
        tp_tr = wt / nt if nt > 0 else float("nan")
        tp_te = wv / nv if nv > 0 else float("nan")
        # Gross expectancy = win × Y − loss × Z + timeout × 0 (approximate)
        exp_tr = (wt * Y - lt * Z) / nt if nt > 0 else float("nan")
        exp_te = (wv * Y - lv * Z) / nv if nv > 0 else float("nan")
        # Net of 2× commission per round-trip
        commission_rt = 2.0 * COMMISSION
        net_tr = exp_tr - commission_rt if pd.notna(exp_tr) else float("nan")
        net_te = exp_te - commission_rt if pd.notna(exp_te) else float("nan")
        breakeven_p = Z / (Y + Z)
        rows.append({
            "Y": Y, "Z": Z, "ratio_YZ": Y / Z,
            "breakeven_p": breakeven_p,
            "n_trig_train": nt, "tradable_p_train": tp_tr,
            "exp_gross_train": exp_tr, "exp_net_train": net_tr,
            "n_trig_test": nv, "tradable_p_test": tp_te,
            "exp_gross_test": exp_te, "exp_net_test": net_te,
        })
    return pd.DataFrame(rows)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=None)
    p.add_argument("--all-stocks", action="store_true")
    p.add_argument("--train-years", nargs="+", default=TRAIN_YEARS)
    p.add_argument("--test-years",  nargs="+", default=TEST_YEARS)
    p.add_argument("--y-values", nargs="+", type=float, default=DEFAULT_Y)
    p.add_argument("--z-values", nargs="+", type=float, default=DEFAULT_Z)
    p.add_argument("--out-dir", default="results/feature_sweep_v5")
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
    print(f" feature_sweep_v5 — (Y, Z) sweep with filters fixed")
    print(f"   symbols={len(symbols)}  train={args.train_years}  test={args.test_years}")
    print(f"   BASE: N={BASE_N}, X={BASE_X}, M={BASE_M}")
    print(f"   FILTERS: vol≥{VOL_RATIO}, spy_lookback≥{SPY_MIN}, breadth≥{BREADTH_MIN}")
    print(f"   Y = {args.y_values}")
    print(f"   Z = {args.z_values}")
    print("=" * 86)

    print("\n[1/2] Training period...")
    c_train = _walk_universe(args.train_years, symbols, args.y_values, args.z_values)
    print(f"  combos: {len(c_train)}")

    print("\n[2/2] Test period...")
    c_test = _walk_universe(args.test_years, symbols, args.y_values, args.z_values)
    print(f"  combos: {len(c_test)}")

    df = _build_table(c_train, c_test)
    df.to_csv(out_dir / "yz_sweep.csv", index=False, float_format="%.5f")

    print("\n" + "=" * 110)
    print(" (Y, Z) sweep — sorted by TEST gross expectancy")
    print(" ratio_YZ = Y/Z  (higher = friendlier payoff)")
    print(" breakeven_p = win rate needed to be gross-positive = Z/(Y+Z)")
    print("=" * 110)
    cols = ["Y","Z","ratio_YZ","breakeven_p","n_trig_train",
            "tradable_p_train","exp_gross_train","n_trig_test",
            "tradable_p_test","exp_gross_test","exp_net_test"]
    by_exp = df.sort_values("exp_gross_test", ascending=False)
    print(by_exp[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print(f"\n  Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

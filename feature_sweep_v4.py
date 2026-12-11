"""feature_sweep_v4.py — extended sweep adding three context filters on top
of the momentum-continuation trigger.

For each base pattern (N, X, M, Y, Z), evaluate it both WITHOUT and WITH
the following filters, alone and combined, so we can measure marginal lift:

  A. volume_min_ratio:
       sum(volume[t-N..t]) / mean(daily_sum_volume[*]) * (N/RTH_bars) >= ratio
     i.e. the lookback window's volume is at least `ratio`× the symbol's
     daily-average over a similar window.  ratio in {1.5, 2.0, 3.0}.

  B. spy_lookback_min:
       SPY's same-N-bar lookback return >= spy_thresh
     SPY moving up at the same time the symbol is popping = market-wide
     bid, momentum more likely to continue.  spy_thresh in
     {-1.0 (off), 0.0 (SPY flat-or-up), +0.001 (SPY also up >0.1%)}.

  C. breadth_min:
       fraction of stocks50 with lookback_ret_N >= 0 at bar t >= breadth_pct
     If only one name is popping while everyone else is flat/down, the
     pop is likely news-driven and reverts.  Broad-based pops are more
     reliable.  breadth_pct in {0.0 (off), 0.40, 0.60}.

Sweep is more constrained than v2 because the filter cross-product is
already large.  We fix the base pattern at the v2 winner:
  N=5, X=0.0075, M=120, Y=0.005, Z=0.01 (~64% baseline tradable_p)

and sweep the filters around it.  3 × 3 × 3 = 27 filter combinations
(including the "all-off" baseline) — directly comparable.

Output (under --out-dir):
  filter_sweep.csv   one row per filter combo with tradable_p, expectancy,
                     n_triggers, and the marginal lift over the all-off
                     baseline.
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
from run_ytd_universe_scanner import _find_csv, _load_symbol_data  # noqa: E402


# Base pattern (the v2 winner) — fixed across this sweep
BASE_N = 5
BASE_X = 0.0075
BASE_M = 120
BASE_Y = 0.005
BASE_Z = 0.01

# Filter sweep values
DEFAULT_VOL_RATIOS  = [1.0, 1.5, 2.0, 3.0]      # 1.0 = filter off
DEFAULT_SPY_MINS    = [-1.0, 0.0, 0.001]        # -1.0 = filter off
DEFAULT_BREADTH_MINS = [0.0, 0.4, 0.6]           # 0.0 = filter off

TRAIN_YEARS = ["2023", "2024"]
TEST_YEARS  = ["2025", "2026"]
RTH_BARS_PER_DAY = 390


def _load_spy_for_year(year: str) -> pd.DataFrame:
    """Load SPY 1-min bars for one year, indexed by timestamp."""
    ddir = REPO / DATA_DIRS[year]
    if not ddir.exists():
        return pd.DataFrame()
    try:
        path = _find_csv(ddir, "SPY")
    except FileNotFoundError:
        return pd.DataFrame()
    df = _load_symbol_data(path)
    if df is None or df.empty:
        return pd.DataFrame()
    return df


def _build_breadth_index(uni: dict[str, pd.DataFrame], N: int
                           ) -> dict[pd.Timestamp, float]:
    """For each bar timestamp present across the universe, compute the
    fraction of symbols whose N-bar lookback return is >= 0.

    Memory note: stores per-timestamp counts (small dict).
    """
    pos_count: dict[pd.Timestamp, int] = {}
    tot_count: dict[pd.Timestamp, int] = {}
    for sym, bars in uni.items():
        close = bars["Close"].astype(float)
        shifted = close.shift(N)
        lookback = close / shifted - 1.0
        valid = lookback.notna()
        for ts, lr, v in zip(bars.index, lookback.values, valid.values):
            if not v:
                continue
            tot_count[ts] = tot_count.get(ts, 0) + 1
            if lr >= 0:
                pos_count[ts] = pos_count.get(ts, 0) + 1
    breadth = {ts: pos_count.get(ts, 0) / tot_count[ts]
               for ts in tot_count if tot_count[ts] > 0}
    return breadth


def _evaluate_one_day_filtered(close: np.ndarray, volume: np.ndarray,
                                 ts_index: pd.DatetimeIndex,
                                 spy_lookback_for_day: np.ndarray,
                                 breadth_for_day: np.ndarray,
                                 daily_avg_vol_window: float,
                                 N: int, X: float, M: int, Y: float, Z: float,
                                 vol_ratios: list[float],
                                 spy_mins: list[float],
                                 breadth_mins: list[float],
                                 counters: dict) -> None:
    """Per-day outcome accumulator, evaluating all filter combos."""
    n = len(close)
    if n < N + M + 2:
        return
    # Lookback returns and rolling volume
    shifted = np.concatenate([np.full(N, np.nan), close[:-N]])
    lookback = close / shifted - 1.0
    rolling_vol = pd.Series(volume).rolling(N, min_periods=N).sum().values
    vol_ratio = rolling_vol / daily_avg_vol_window  # vol[bar] / typical N-bar vol

    # Forward returns matrix (n, M+1)
    fwd = np.full((n, M + 1), np.nan, dtype=np.float32)
    for k in range(1, M + 1):
        fwd[: n - k, k] = (close[k:] / close[: n - k] - 1.0).astype(np.float32)

    # Per-bar first hit times for target / stop
    win = fwd[:, 1:M+1]
    target_hit = win >= Y
    has_target = target_hit.any(axis=1)
    first_target = np.where(has_target, target_hit.argmax(axis=1),
                              M + 999).astype(np.int32)
    stop_hit = win <= -Z
    has_stop = stop_hit.any(axis=1)
    first_stop = np.where(has_stop, stop_hit.argmax(axis=1),
                            M + 999).astype(np.int32)
    win_mask = first_target < first_stop
    loss_mask = first_stop < first_target
    timeout_mask = (~has_target) & (~has_stop)
    valid_window = np.arange(n) + M < n
    base_trigger = (lookback >= X) & valid_window & ~np.isnan(lookback)

    # Filter combo evaluation
    for vol_ratio_min in vol_ratios:
        vol_pass = (vol_ratio >= vol_ratio_min) | np.isnan(vol_ratio)
        # NaN means filter off (avg_vol unavailable) — treat as pass when ratio=1.0
        if vol_ratio_min <= 1.0:
            vol_pass = np.ones(n, dtype=bool)
        for spy_min in spy_mins:
            if spy_min <= -0.5:
                spy_pass = np.ones(n, dtype=bool)
            else:
                spy_pass = spy_lookback_for_day >= spy_min
            for breadth_min in breadth_mins:
                if breadth_min <= 0.0:
                    breadth_pass = np.ones(n, dtype=bool)
                else:
                    breadth_pass = breadth_for_day >= breadth_min
                trig = base_trigger & vol_pass & spy_pass & breadth_pass
                if not trig.any():
                    continue
                w = int((trig & win_mask).sum())
                l = int((trig & loss_mask).sum())
                to = int((trig & timeout_mask).sum())
                if w + l + to == 0:
                    continue
                key = (vol_ratio_min, spy_min, breadth_min)
                c = counters.get(key)
                if c is None:
                    counters[key] = [w, l, to]
                else:
                    c[0] += w; c[1] += l; c[2] += to


def _walk_universe(years: list[str], symbols: list[str],
                    N: int, X: float, M: int, Y: float, Z: float,
                    vol_ratios, spy_mins, breadth_mins) -> dict:
    counters: dict = {}
    for y_ in years:
        ddir = REPO / DATA_DIRS[y_]
        if not ddir.exists():
            continue
        uni = _load_universe(ddir, symbols)
        if not uni:
            continue
        # SPY for this year
        spy = _load_spy_for_year(y_)
        if spy.empty:
            print(f"  [{y_}] WARN: SPY not loaded; SPY filter will be disabled")
            spy = None
        days = sorted({d.normalize() for df in uni.values()
                       for d in df.index.normalize().unique()})
        print(f"  [{y_}] {len(uni)} symbols × {len(days)} days")

        # Per-day breadth index — much cheaper than per-symbol storage
        for day in days:
            # Slice each symbol to today
            day_uni = {}
            for sym, bars in uni.items():
                rth = _slice_rth(bars, day)
                if rth.empty or len(rth) < N + M + 5:
                    continue
                day_uni[sym] = rth
            if not day_uni:
                continue

            # Breadth index: per-bar fraction of universe with N-bar lookback >= 0
            breadth_by_ts = _build_breadth_index(day_uni, N)

            # SPY lookback per-ts for the day
            spy_lookback_lookup: dict[pd.Timestamp, float] = {}
            if spy is not None:
                spy_day = _slice_rth(spy, day)
                if not spy_day.empty:
                    spy_close = spy_day["Close"].astype(float)
                    spy_shift = spy_close.shift(N)
                    spy_lb = spy_close / spy_shift - 1.0
                    for ts, lr in zip(spy_day.index, spy_lb.values):
                        if pd.notna(lr):
                            spy_lookback_lookup[ts] = float(lr)

            for sym, rth in day_uni.items():
                close = rth["Close"].astype(float).values
                volume = rth["Volume"].astype(float).values
                ts_idx = rth.index
                # Daily avg N-bar volume = total_day_volume * (N / RTH_BARS)
                total_vol = volume.sum()
                daily_avg_N_vol = total_vol * (N / RTH_BARS_PER_DAY)
                if daily_avg_N_vol <= 0:
                    daily_avg_N_vol = 1.0
                spy_lb_arr = np.array([spy_lookback_lookup.get(ts, np.nan)
                                         for ts in ts_idx], dtype=float)
                # If SPY not available, treat as 0 (passes spy_min=0 filter)
                spy_lb_arr = np.where(np.isnan(spy_lb_arr), 0.0, spy_lb_arr)
                breadth_arr = np.array([breadth_by_ts.get(ts, 0.0)
                                          for ts in ts_idx], dtype=float)
                _evaluate_one_day_filtered(
                    close, volume, ts_idx, spy_lb_arr, breadth_arr,
                    daily_avg_N_vol, N, X, M, Y, Z,
                    vol_ratios, spy_mins, breadth_mins, counters)
        del uni, spy
    return counters


def _build_table(c_train: dict, c_test: dict) -> pd.DataFrame:
    rows = []
    keys = set(c_train) | set(c_test)
    for (vr, sm, bm) in sorted(keys):
        wt, lt, ot = c_train.get((vr, sm, bm), [0, 0, 0])
        wv, lv, ov = c_test.get((vr, sm, bm), [0, 0, 0])
        nt = wt + lt + ot
        nv = wv + lv + ov
        tp_tr = wt / nt if nt > 0 else float("nan")
        tp_te = wv / nv if nv > 0 else float("nan")
        # Expectancy = win × Y - loss × Z (in trigger-fraction terms)
        exp_te = (wv * BASE_Y - lv * BASE_Z) / nv if nv > 0 else float("nan")
        rows.append({
            "vol_ratio_min": vr, "spy_lookback_min": sm, "breadth_min": bm,
            "n_trig_train": nt, "tradable_p_train": tp_tr,
            "n_trig_test": nv, "tradable_p_test": tp_te,
            "expectancy_test": exp_te,
        })
    return pd.DataFrame(rows)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=None)
    p.add_argument("--all-stocks", action="store_true")
    p.add_argument("--train-years", nargs="+", default=TRAIN_YEARS)
    p.add_argument("--test-years",  nargs="+", default=TEST_YEARS)
    p.add_argument("--N", type=int,   default=BASE_N)
    p.add_argument("--X", type=float, default=BASE_X)
    p.add_argument("--M", type=int,   default=BASE_M)
    p.add_argument("--Y", type=float, default=BASE_Y)
    p.add_argument("--Z", type=float, default=BASE_Z)
    p.add_argument("--vol-ratios",   nargs="+", type=float,
                   default=DEFAULT_VOL_RATIOS)
    p.add_argument("--spy-mins",     nargs="+", type=float,
                   default=DEFAULT_SPY_MINS)
    p.add_argument("--breadth-mins", nargs="+", type=float,
                   default=DEFAULT_BREADTH_MINS)
    p.add_argument("--out-dir", default="results/feature_sweep_v4")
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
    print(f" feature_sweep_v4  symbols={len(symbols)}")
    print(f"   BASE pattern: N={args.N}, X={args.X*100:.3f}%, M={args.M}, "
          f"Y={args.Y*100:.3f}%, Z={args.Z*100:.3f}%")
    print(f"   vol_ratios:    {args.vol_ratios}  (1.0 = filter off)")
    print(f"   spy_mins:      {args.spy_mins}    (-1.0 = filter off)")
    print(f"   breadth_mins:  {args.breadth_mins}  (0.0 = filter off)")
    n_combos = (len(args.vol_ratios) * len(args.spy_mins)
                * len(args.breadth_mins))
    print(f"   combinations: {n_combos}")
    print("=" * 86)

    print("\n[1/3] Training years...")
    c_train = _walk_universe(args.train_years, symbols,
                              args.N, args.X, args.M, args.Y, args.Z,
                              args.vol_ratios, args.spy_mins,
                              args.breadth_mins)
    print(f"  combos populated: {len(c_train)}")

    print("\n[2/3] Test years...")
    c_test = _walk_universe(args.test_years, symbols,
                             args.N, args.X, args.M, args.Y, args.Z,
                             args.vol_ratios, args.spy_mins,
                             args.breadth_mins)
    print(f"  combos populated: {len(c_test)}")

    print("\n[3/3] Building filter table...")
    df = _build_table(c_train, c_test)
    df["base_pattern"] = (
        f"N={args.N},X={args.X},M={args.M},Y={args.Y},Z={args.Z}")
    df.to_csv(out_dir / "filter_sweep.csv", index=False, float_format="%.5f")

    # Marginal lift vs the all-off baseline
    all_off = df[(df.vol_ratio_min <= 1.0) &
                  (df.spy_lookback_min <= -0.5) &
                  (df.breadth_min <= 0.0)]
    if not all_off.empty:
        base_n_test = float(all_off.iloc[0]["n_trig_test"])
        base_tp_test = float(all_off.iloc[0]["tradable_p_test"])
        base_exp_test = float(all_off.iloc[0]["expectancy_test"])
        df["test_retention"] = df["n_trig_test"] / base_n_test
        df["test_lift_tp"] = df["tradable_p_test"] - base_tp_test
        df["test_lift_exp"] = df["expectancy_test"] - base_exp_test
        df.to_csv(out_dir / "filter_sweep.csv", index=False,
                   float_format="%.5f")

    # Print sorted by test tradable_p
    cols = ["vol_ratio_min","spy_lookback_min","breadth_min",
            "n_trig_train","tradable_p_train",
            "n_trig_test","tradable_p_test","expectancy_test",
            "test_retention","test_lift_tp"]
    print("\n" + "=" * 110)
    print(f" Filter sweep — sorted by TEST tradable_p (higher is better)")
    print("=" * 110)
    print(df[cols].sort_values("tradable_p_test", ascending=False)
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n  Output: " + str(out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

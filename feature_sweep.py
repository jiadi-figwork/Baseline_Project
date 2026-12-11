"""feature_sweep.py — momentum-continuation conditional probability sweep.

For every combination of (N, X, M, Y), measure across the universe:

    P( max(close[t+1 : t+1+M]) / close[t] - 1 >= Y     |
       close[t] / close[t-N] - 1 >= X )

In English: "given the symbol moved up X% over the last N minutes, what's
the probability it'll print at least Y% upside in the next M minutes?"

This directly aligns with the trading mechanics — both the entry trigger
and the forward target are simple price-move events that can be checked at
runtime without any indicator state.

Sweep parameters (defaults):
  N = [5, 10, 15, 30, 60]      lookback window (minutes)
  X = [0.002, 0.003, 0.005, 0.0075, 0.01]    lookback move threshold (0.2-1%)
  M = [15, 30, 60, 120]        forward window (minutes)
  Y = [0.005, 0.01, 0.015]     forward move target (0.5-1.5%)

That's 5 × 5 × 4 × 3 = 300 combinations.

Train/test split (default): 2023-2024 train, 2025-2026 test.

Output (under --out-dir):
  sweep_table.csv  one row per (N, X, M, Y) with:
                    n_back_{train,test}, cond_p_{train,test},
                    uncond_p_{train,test}, lift_{train,test}, stability
  top_train.csv    top patterns by training cond_p (filtered by min sample)
  top_test.csv     same but ranked by held-out test cond_p

Run:
  python3 feature_sweep.py --config config_xs_ma_area_v2.yaml
  python3 feature_sweep.py --all-stocks
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:
    yaml = None

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from run_dynamic_intraday import (  # noqa: E402
    DATA_DIRS, _load_universe, _slice_rth, STOCKS_50_BY_ADV,
)


# ---------------------------------------------------------------------------
# Sweep config (defaults; overridable via CLI)
# ---------------------------------------------------------------------------
DEFAULT_N_VALUES = [5, 10, 15, 30, 60]
DEFAULT_X_VALUES = [0.002, 0.003, 0.005, 0.0075, 0.01]
DEFAULT_M_VALUES = [15, 30, 60, 120]
DEFAULT_Y_VALUES = [0.005, 0.01, 0.015]
TRAIN_YEARS = ["2023", "2024"]
TEST_YEARS  = ["2025", "2026"]


# ---------------------------------------------------------------------------
# Per-day computation
# ---------------------------------------------------------------------------
def _forward_max(close: np.ndarray, m: int) -> np.ndarray:
    """For each i, return max(close[i+1 : i+1+m]); NaN where the window
    extends past the array end."""
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n < 2 or m < 1:
        return out
    # sliding_window_view requires window <= array length, so pad.
    from numpy.lib.stride_tricks import sliding_window_view
    padded = np.concatenate([close[1:], np.full(m, np.nan)])
    windows = sliding_window_view(padded, m)
    # windows[i] = padded[i:i+m] = close[i+1:i+1+m]
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning,
                                  message="All-NaN slice encountered")
        out[:n] = np.nanmax(windows[:n], axis=1)
    return out


def _accumulate_one_day(close: np.ndarray, ns: list[int], xs: list[float],
                          ms: list[int], ys: list[float],
                          counters: dict) -> None:
    """For one day's close array, update counters[(n,x,m,y)] += (back, both, total).

    counters value: (n_back, n_both, n_total_valid).
    n_total_valid is the count of bars where BOTH back and fwd are computable.
    """
    nbars = len(close)
    if nbars < max(ns) + max(ms) + 2:
        return  # too short to compute any window cleanly

    # Backward returns: ret_n[i] = close[i] / close[i-n] - 1  for i >= n
    backward_hits: dict[tuple[int, float], np.ndarray] = {}
    for n in ns:
        if n >= nbars:
            continue
        shifted = np.concatenate([np.full(n, np.nan), close[:-n]])
        ret = close / shifted - 1.0
        for x in xs:
            backward_hits[(n, x)] = ret >= x

    # Forward max over next m bars: fwd_m[i] = max(close[i+1:i+1+m]) / close[i] - 1
    forward_hits: dict[tuple[int, float], np.ndarray] = {}
    for m in ms:
        fwd_max = _forward_max(close, m)
        ret = fwd_max / close - 1.0
        for y in ys:
            forward_hits[(m, y)] = ret >= y

    # Validity mask: both back and fwd must be defined for the bar to count.
    for (n, x), back in backward_hits.items():
        valid_back = ~np.isnan(close)
        valid_back[:n] = False  # backward window not yet defined
        for (m, y), fwd in forward_hits.items():
            valid_fwd = np.zeros(nbars, dtype=bool)
            valid_fwd[: max(0, nbars - m)] = True  # forward window must exist
            valid = valid_back & valid_fwd
            n_total = int(valid.sum())
            n_back = int((back & valid).sum())
            n_both = int((back & fwd & valid).sum())
            n_fwd_uncond = int((fwd & valid).sum())
            key = (n, x, m, y)
            cur = counters.get(key, (0, 0, 0, 0))
            counters[key] = (cur[0] + n_back, cur[1] + n_both,
                              cur[2] + n_total, cur[3] + n_fwd_uncond)


def _walk_universe(years: list[str], symbols: list[str], ns, xs, ms, ys
                    ) -> dict:
    counters: dict = {}
    for y_ in years:
        ddir = REPO / DATA_DIRS[y_]
        if not ddir.exists():
            print(f"  [{y_}] missing data dir; skipping")
            continue
        uni = _load_universe(ddir, symbols)
        if not uni:
            continue
        days = sorted({d.normalize() for df in uni.values()
                       for d in df.index.normalize().unique()})
        print(f"  [{y_}] {len(uni)} symbols × {len(days)} days = "
              f"{len(uni)*len(days):,} sym-days")
        for sym, bars in uni.items():
            for day in days:
                rth = _slice_rth(bars, day)
                if rth.empty or len(rth) < 60:
                    continue
                close = rth["Close"].astype(float).values
                _accumulate_one_day(close, ns, xs, ms, ys, counters)
        del uni
    return counters


# ---------------------------------------------------------------------------
# Build sweep table
# ---------------------------------------------------------------------------
def _to_dataframe(counters_train: dict, counters_test: dict) -> pd.DataFrame:
    rows = []
    keys = set(counters_train) | set(counters_test)
    for (n, x, m, y) in sorted(keys):
        bt, bot, tt, fwt = counters_train.get((n, x, m, y), (0, 0, 0, 0))
        bv, bov, tv, fwv = counters_test.get((n, x, m, y), (0, 0, 0, 0))
        cond_p_train = bot / bt if bt > 0 else float("nan")
        cond_p_test  = bov / bv if bv > 0 else float("nan")
        uncond_train = fwt / tt if tt > 0 else float("nan")
        uncond_test  = fwv / tv if tv > 0 else float("nan")
        lift_train = cond_p_train / uncond_train if uncond_train > 0 else float("nan")
        lift_test  = cond_p_test  / uncond_test  if uncond_test  > 0 else float("nan")
        # Stability: how much does cond_p drift train -> test?
        if pd.notna(cond_p_train) and pd.notna(cond_p_test) and cond_p_train > 0:
            drift = abs(cond_p_test - cond_p_train) / cond_p_train
        else:
            drift = float("nan")
        rows.append({
            "N": n, "X": x, "M": m, "Y": y,
            "n_back_train": bt, "n_both_train": bot,
            "cond_p_train": cond_p_train, "uncond_p_train": uncond_train,
            "lift_train": lift_train,
            "n_back_test": bv, "n_both_test": bov,
            "cond_p_test": cond_p_test, "uncond_p_test": uncond_test,
            "lift_test": lift_test,
            "drift_pct": drift,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _load_yaml(path: str | None) -> dict:
    if not path or yaml is None:
        return {}
    return yaml.safe_load(Path(path).read_text()) or {}


def _parse_floats(s: str) -> list[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _parse_ints(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    pre_args, _ = pre.parse_known_args()
    raw_cfg = _load_yaml(pre_args.config)
    data_cfg = (raw_cfg.get("data") or {})
    def_symbols = data_cfg.get("symbols", None)

    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=pre_args.config)
    p.add_argument("--symbols", nargs="+", default=def_symbols)
    p.add_argument("--all-stocks", action="store_true")
    p.add_argument("--train-years", nargs="+", default=TRAIN_YEARS)
    p.add_argument("--test-years",  nargs="+", default=TEST_YEARS)
    p.add_argument("--n-values", type=_parse_ints,
                   default=DEFAULT_N_VALUES,
                   help='Comma-separated lookback windows (minutes).  '
                         'Example: "5,10,15,30,60"')
    p.add_argument("--x-values", type=_parse_floats,
                   default=DEFAULT_X_VALUES,
                   help='Comma-separated lookback thresholds (fraction).  '
                         'Example: "0.002,0.005,0.01"')
    p.add_argument("--m-values", type=_parse_ints,
                   default=DEFAULT_M_VALUES,
                   help='Comma-separated forward windows (minutes).')
    p.add_argument("--y-values", type=_parse_floats,
                   default=DEFAULT_Y_VALUES,
                   help='Comma-separated forward target thresholds.')
    p.add_argument("--min-sample", type=int, default=2000,
                   help="Minimum n_back_train for a row to count as actionable.")
    p.add_argument("--cond-p-threshold", type=float, default=0.50,
                   help="Filter top-table to patterns with cond_p >= this.")
    p.add_argument("--out-dir", default="results/feature_sweep")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.all_stocks:
        symbols = list(STOCKS_50_BY_ADV)
    else:
        symbols = args.symbols or list(STOCKS_50_BY_ADV)

    ns = sorted(set(args.n_values))
    xs = sorted(set(args.x_values))
    ms = sorted(set(args.m_values))
    ys = sorted(set(args.y_values))
    print("=" * 86)
    print(f" feature_sweep  symbols={len(symbols)}")
    print(f"  N (lookback min):   {ns}")
    print(f"  X (lookback move):  {xs}")
    print(f"  M (forward min):    {ms}")
    print(f"  Y (forward target): {ys}")
    print(f"  combinations: {len(ns)*len(xs)*len(ms)*len(ys)}")
    print(f"  train years: {args.train_years}   test years: {args.test_years}")
    print("=" * 86)

    print("\n[1/3] Counting training-period hits...")
    train_counts = _walk_universe(args.train_years, symbols, ns, xs, ms, ys)
    print(f"  combinations populated: {len(train_counts):,}")

    print("\n[2/3] Counting test-period hits...")
    test_counts = _walk_universe(args.test_years, symbols, ns, xs, ms, ys)
    print(f"  combinations populated: {len(test_counts):,}")

    print("\n[3/3] Building sweep table...")
    df = _to_dataframe(train_counts, test_counts)
    df.to_csv(out_dir / "sweep_table.csv", index=False, float_format="%.5f")

    # Filter + sort views.
    actionable = df[(df.n_back_train >= args.min_sample) &
                     (df.cond_p_train >= args.cond_p_threshold)]
    top_train = actionable.sort_values("cond_p_train", ascending=False)
    top_test = (df[(df.n_back_test >= args.min_sample / 2) &
                    (df.cond_p_test >= args.cond_p_threshold)]
                .sort_values("cond_p_test", ascending=False))

    top_train.to_csv(out_dir / "top_train.csv", index=False, float_format="%.5f")
    top_test.to_csv(out_dir / "top_test.csv", index=False, float_format="%.5f")

    print("\n" + "=" * 110)
    print(f" Top-20 patterns by TRAINING cond_p  (filter: n_back_train >= "
          f"{args.min_sample}, cond_p_train >= {args.cond_p_threshold})")
    print("=" * 110)
    if top_train.empty:
        print("  (no patterns met the filter; lower --cond-p-threshold or --min-sample)")
    else:
        cols = ["N","X","M","Y","n_back_train","cond_p_train","uncond_p_train",
                "lift_train","n_back_test","cond_p_test","lift_test","drift_pct"]
        print(top_train[cols].head(20).to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n" + "=" * 110)
    print(f" Top-20 patterns by TEST cond_p (held-out 2025-2026)")
    print("=" * 110)
    if top_test.empty:
        print("  (none)")
    else:
        print(top_test[cols].head(20).to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))

    print(f"\n  Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

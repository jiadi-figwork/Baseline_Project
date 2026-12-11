"""pattern_validate.py — stop-loss survival + per-symbol stability for the
top patterns surfaced by feature_sweep.py.

For each pattern (N, X, M, Y) and each stop level Z, walk every triggered
bar forward bar-by-bar to find the FIRST event:
  - target hit (first bar where close >= entry × (1+Y))  → win, +Y%
  - stop hit  (first bar where close <= entry × (1-Z))   → loss, -Z%
  - neither in M bars                                     → timeout, mark-to-close
"tradable_p" = wins / (wins + losses + timeouts) — the realistic hit rate
once you account for stops being triggered first.

Also aggregates per-symbol so we can see which names drive the edge and
which dilute it.

Run:
  python3 pattern_validate.py --all-stocks --train-years 2023 2024 --test-years 2025 2026
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from run_dynamic_intraday import (  # noqa: E402
    DATA_DIRS, _load_universe, _slice_rth, STOCKS_50_BY_ADV,
)


# Top 5 patterns from the 50-stock × 4-year feature sweep (test cond_p ≥ 0.68).
DEFAULT_PATTERNS = [
    (5,  0.0100, 120, 0.005),
    (5,  0.0075, 120, 0.005),
    (10, 0.0100, 120, 0.005),
    (5,  0.0100,  60, 0.005),
    (15, 0.0100, 120, 0.005),
    (10, 0.0075, 120, 0.005),
    (5,  0.0050, 120, 0.005),
    (5,  0.0075,  60, 0.005),
]
DEFAULT_STOP_LEVELS = [0.003, 0.005, 0.0075, 0.01]


@dataclass
class TradeOutcome:
    win: int = 0
    loss: int = 0
    timeout: int = 0
    sum_ret_win: float = 0.0
    sum_ret_loss: float = 0.0
    sum_ret_timeout: float = 0.0


def _evaluate_one(close: np.ndarray, t: int, M: int, Y: float, Z: float
                   ) -> tuple[str, float]:
    """Walk forward bar-by-bar from t+1 to t+M looking for first target/stop.

    Returns (outcome, return_pct).  Outcomes: 'win', 'loss', 'timeout'.
    """
    entry = close[t]
    target_px = entry * (1.0 + Y)
    stop_px   = entry * (1.0 - Z)
    end = min(len(close), t + M + 1)
    for k in range(t + 1, end):
        c = close[k]
        if c >= target_px:
            return "win", (c - entry) / entry
        if c <= stop_px:
            return "loss", (c - entry) / entry
    # Timeout — mark-to-close at end of window
    if end - 1 > t:
        last = close[end - 1]
        return "timeout", (last - entry) / entry
    return "timeout", 0.0


def _process_symbol_year(close_arr_per_day: list[np.ndarray],
                          patterns: list[tuple[int, float, int, float]],
                          stop_levels: list[float],
                          counters: dict) -> None:
    """For each pattern × stop level, walk forward through triggered bars
    and update outcome counters.  counters[(pattern, Z, sym)] = TradeOutcome.
    """
    for close in close_arr_per_day:
        for (N, X, M, Y) in patterns:
            if len(close) < N + M + 2:
                continue
            # Compute lookback returns: close[t]/close[t-N] - 1
            shifted = np.concatenate([np.full(N, np.nan), close[:-N]])
            lookback = close / shifted - 1.0
            triggers = np.where(lookback >= X)[0]
            for t in triggers:
                if t + M >= len(close):
                    continue
                for Z in stop_levels:
                    outcome, ret = _evaluate_one(close, t, M, Y, Z)
                    key = (N, X, M, Y, Z)
                    o = counters.get(key)
                    if o is None:
                        o = TradeOutcome()
                        counters[key] = o
                    if outcome == "win":
                        o.win += 1
                        o.sum_ret_win += ret
                    elif outcome == "loss":
                        o.loss += 1
                        o.sum_ret_loss += ret
                    else:
                        o.timeout += 1
                        o.sum_ret_timeout += ret


def _walk_universe(years: list[str], symbols: list[str],
                    patterns: list, stop_levels: list, per_symbol: bool
                    ) -> tuple[dict, dict]:
    """Returns (pooled_counters, per_symbol_counters)."""
    pooled: dict = {}
    per_sym: dict = {}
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
            close_arrs = []
            for day in days:
                rth = _slice_rth(bars, day)
                if rth.empty or len(rth) < 60:
                    continue
                close_arrs.append(rth["Close"].astype(float).values)
            if not close_arrs:
                continue
            # Pooled
            _process_symbol_year(close_arrs, patterns, stop_levels, pooled)
            # Per-symbol
            if per_symbol:
                sym_ctrs: dict = {}
                _process_symbol_year(close_arrs, patterns, stop_levels, sym_ctrs)
                for k, v in sym_ctrs.items():
                    per_sym[(sym, *k)] = v
        del uni
    return pooled, per_sym


def _stats_row(o: TradeOutcome) -> dict:
    n = o.win + o.loss + o.timeout
    if n == 0:
        return {}
    avg_win = o.sum_ret_win / o.win if o.win else 0.0
    avg_loss = o.sum_ret_loss / o.loss if o.loss else 0.0
    avg_timeout = o.sum_ret_timeout / o.timeout if o.timeout else 0.0
    avg_overall = (o.sum_ret_win + o.sum_ret_loss + o.sum_ret_timeout) / n
    return {
        "n": n, "win": o.win, "loss": o.loss, "timeout": o.timeout,
        "tradable_p": o.win / n,
        "avg_win_ret": avg_win,
        "avg_loss_ret": avg_loss,
        "avg_timeout_ret": avg_timeout,
        "expectancy": avg_overall,
    }


def _build_pooled_table(pooled: dict, label: str) -> pd.DataFrame:
    rows = []
    for key, o in pooled.items():
        N, X, M, Y, Z = key
        s = _stats_row(o)
        if not s:
            continue
        s.update({"period": label, "N": N, "X": X, "M": M, "Y": Y, "Z": Z})
        rows.append(s)
    return pd.DataFrame(rows)


def _build_persym_table(per_sym: dict, label: str) -> pd.DataFrame:
    rows = []
    for key, o in per_sym.items():
        sym, N, X, M, Y, Z = key
        s = _stats_row(o)
        if not s:
            continue
        s.update({"period": label, "symbol": sym,
                   "N": N, "X": X, "M": M, "Y": Y, "Z": Z})
        rows.append(s)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_pattern(s: str) -> tuple[int, float, int, float]:
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            f"--patterns entry must be 'N,X,M,Y'; got {s!r}")
    return (int(parts[0]), float(parts[1]), int(parts[2]), float(parts[3]))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=None)
    p.add_argument("--all-stocks", action="store_true")
    p.add_argument("--train-years", nargs="+", default=["2023", "2024"])
    p.add_argument("--test-years",  nargs="+", default=["2025", "2026"])
    p.add_argument("--patterns", nargs="+", type=_parse_pattern,
                   default=DEFAULT_PATTERNS,
                   help='List of "N,X,M,Y" tuples to evaluate.')
    p.add_argument("--stop-levels", nargs="+", type=float,
                   default=DEFAULT_STOP_LEVELS)
    p.add_argument("--out-dir", default="results/pattern_validate")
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
    print(f" pattern_validate  symbols={len(symbols)}")
    print(f" patterns: {len(args.patterns)}")
    for pat in args.patterns:
        print(f"   N={pat[0]}, X={pat[1]:.4f}, M={pat[2]}, Y={pat[3]:.4f}")
    print(f" stop_levels: {args.stop_levels}")
    print("=" * 86)

    print("\n[1/2] Walking training years...")
    pooled_train, per_sym_train = _walk_universe(
        args.train_years, symbols, args.patterns, args.stop_levels,
        per_symbol=True)
    print("\n[2/2] Walking test years...")
    pooled_test, per_sym_test = _walk_universe(
        args.test_years, symbols, args.patterns, args.stop_levels,
        per_symbol=True)

    train_df = _build_pooled_table(pooled_train, "train")
    test_df  = _build_pooled_table(pooled_test, "test")
    pooled_combined = pd.concat([train_df, test_df], ignore_index=True)
    pooled_combined.to_csv(out_dir / "stop_survival.csv",
                            index=False, float_format="%.5f")

    persym_train = _build_persym_table(per_sym_train, "train")
    persym_test  = _build_persym_table(per_sym_test,  "test")
    persym_combined = pd.concat([persym_train, persym_test], ignore_index=True)
    persym_combined.to_csv(out_dir / "per_symbol_validate.csv",
                            index=False, float_format="%.5f")

    # ---- Console summary ----
    print("\n" + "=" * 110)
    print(" Stop-loss survival — pooled across the universe")
    print(" (tradable_p is target_hits / all_outcomes; expectancy is mean per-trade return)")
    print("=" * 110)
    print(f"{'period':<6}{'N':>3}{'X':>8}{'M':>4}{'Y':>8}{'Z':>8}"
          f"{'n':>8}{'tradable_p':>12}{'avg_win':>10}{'avg_loss':>10}"
          f"{'expectancy':>12}")
    sort_keys = ["N","X","M","Y","Z","period"]
    for _, r in pooled_combined.sort_values(sort_keys).iterrows():
        print(f"{r['period']:<6}{int(r['N']):>3}{r['X']:>8.4f}"
              f"{int(r['M']):>4}{r['Y']:>8.4f}{r['Z']:>8.4f}"
              f"{int(r['n']):>8}{r['tradable_p']:>11.4f}"
              f"{r['avg_win_ret']:>+10.4f}{r['avg_loss_ret']:>+10.4f}"
              f"{r['expectancy']:>+12.5f}")

    # ---- Best (Y, Z) combos by test expectancy ----
    print("\n" + "=" * 110)
    print(" Top 10 (pattern, Z) combos by TEST expectancy")
    print("=" * 110)
    test_only = pooled_combined[pooled_combined.period == "test"].copy()
    if not test_only.empty:
        top = test_only.sort_values("expectancy", ascending=False).head(10)
        print(top[["N","X","M","Y","Z","n","tradable_p","avg_win_ret",
                    "avg_loss_ret","expectancy"]]
              .to_string(index=False, float_format=lambda v: f"{v:+.5f}"))

    # ---- Per-symbol stability: variance of cond_p across symbols ----
    print("\n" + "=" * 110)
    print(" Per-symbol tradable_p (test) — top patterns at Z = 0.005 (matches Y)")
    print(" Each row shows the best pattern for that symbol")
    print("=" * 110)
    z_target = 0.005
    pat_target = (5, 0.0075, 120, 0.005)  # the second-best pooled pattern
    sub = persym_combined[
        (persym_combined.period == "test") &
        (persym_combined.Z == z_target) &
        (persym_combined.N == pat_target[0]) &
        (persym_combined.X == pat_target[1]) &
        (persym_combined.M == pat_target[2]) &
        (persym_combined.Y == pat_target[3])
    ].sort_values("tradable_p", ascending=False)
    if sub.empty:
        print("  (no rows)")
    else:
        print(f"  Pattern: N={pat_target[0]}, X={pat_target[1]}, "
              f"M={pat_target[2]}, Y={pat_target[3]}, Z={z_target}")
        print(sub[["symbol","n","tradable_p","avg_win_ret","avg_loss_ret",
                    "expectancy"]].head(20)
              .to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
        print()
        print(f"  Universe spread: tradable_p min={sub.tradable_p.min():.3f}  "
              f"median={sub.tradable_p.median():.3f}  max={sub.tradable_p.max():.3f}")
        print(f"  Symbols with positive expectancy: "
              f"{(sub.expectancy > 0).sum()}/{len(sub)}")

    print(f"\n  Outputs in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

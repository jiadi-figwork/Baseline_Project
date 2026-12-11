"""relabel_tight_stop.py — regenerate labels at a tighter stop policy.

Default exit policy in feature_matrix_v1: M=60, Y=+0.5%, Z=-1.0% (asymmetric).
This script reproduces y_win / y_outcome / y_ret / y_bars_held under
M=60, Y=+0.5%, Z=-0.5% (symmetric) by walking the raw minute bars forward
from each TRIGGER bar (ret_5 ≥ 0.0075).  Other bars are skipped — backtest
never enters on them so labels are irrelevant.

We need the raw bars because the feature matrix dropped Close values.

OUTPUT
------
results/feature_matrix_v1/triggers_tight_z05.pkl.gz
    Same schema as a shard but only the trigger bars, with y_* columns
    replaced by the Z=0.5% labels.
"""
from __future__ import annotations
import sys, time, argparse
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from run_dynamic_intraday import DATA_DIRS, STOCKS_50_BY_ADV  # noqa: E402
from run_ytd_universe_scanner import _find_csv, _load_symbol_data  # noqa: E402


def _walk_one(close: np.ndarray, t: int, M: int, Y: float, Z: float
              ) -> tuple[str, float, int]:
    entry = close[t]
    target_px = entry * (1.0 + Y)
    stop_px = entry * (1.0 - Z)
    end = min(len(close), t + M + 1)
    for k in range(t + 1, end):
        c = close[k]
        if c >= target_px:
            return "win", (c - entry) / entry, k - t
        if c <= stop_px:
            return "loss", (c - entry) / entry, k - t
    if end - 1 > t:
        last = close[end - 1]
        return "timeout", (last - entry) / entry, end - 1 - t
    return "timeout", 0.0, 0


def _relabel_one_symbol_year(symbol: str, year: str,
                                triggers_df: pd.DataFrame,
                                M: int, Y: float, Z: float) -> pd.DataFrame:
    """For all triggers in (symbol, year), replace y_* columns using the
    tighter (M, Y, Z) policy."""
    ddir = REPO / DATA_DIRS[year]
    try:
        bars = _load_symbol_data(_find_csv(ddir, symbol))
    except FileNotFoundError:
        return pd.DataFrame()
    if bars.empty:
        return pd.DataFrame()

    # Group triggers by trading day so we walk only within RTH of each day
    out_rows = []
    for day, day_triggers in triggers_df.groupby(triggers_df["timestamp"].dt.normalize()):
        day_bars = bars.loc[bars.index.normalize() == day]
        # Restrict to RTH (9:30 - 16:00 NY)
        m = day_bars.index.hour * 60 + day_bars.index.minute
        day_bars = day_bars.loc[(m >= 570) & (m <= 960)]
        if day_bars.empty:
            continue
        ts_to_idx = {ts: i for i, ts in enumerate(day_bars.index)}
        close = day_bars["Close"].astype(float).values
        for _, row in day_triggers.iterrows():
            i = ts_to_idx.get(row["timestamp"])
            if i is None:
                continue
            outcome, ret, bars_held = _walk_one(close, i, M, Y, Z)
            new = row.to_dict()
            new["y_outcome"]   = outcome
            new["y_ret"]       = ret
            new["y_bars_held"] = bars_held
            new["y_win"]       = int(outcome == "win")
            out_rows.append(new)
    if not out_rows:
        return pd.DataFrame()
    return pd.DataFrame(out_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir",   default="results/feature_matrix_v1/shards")
    ap.add_argument("--out",         default="results/feature_matrix_v1/triggers_tight_z05.pkl.gz")
    ap.add_argument("--years",       nargs="+",
                     default=["2023", "2024", "2025", "2026"])
    ap.add_argument("--symbols",     nargs="+", default=STOCKS_50_BY_ADV)
    ap.add_argument("--trigger-x",   type=float, default=0.0075)
    ap.add_argument("--M",           type=int,   default=60)
    ap.add_argument("--Y",           type=float, default=0.005)
    ap.add_argument("--Z",           type=float, default=0.005)
    args = ap.parse_args()

    out_path = REPO / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Regenerating labels at  M={args.M},  Y=+{args.Y*100:.2f}%,  "
          f"Z=-{args.Z*100:.2f}%")
    print(f"  trigger filter: ret_5 ≥ {args.trigger_x*100:.2f}%")
    out_parts = []
    t0 = time.time()
    for y in args.years:
        shard = REPO / args.shard_dir / f"year={y}.pkl.gz"
        if not shard.exists():
            print(f"  ! missing {shard}")
            continue
        df = pd.read_pickle(shard)
        df = df.loc[df["ret_5"] >= args.trigger_x].copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        print(f"\n[{y}] {len(df):,} trigger bars to relabel")
        year_parts = []
        for i, sym in enumerate(args.symbols, 1):
            sub = df.loc[df["symbol"] == sym]
            if sub.empty:
                continue
            r = _relabel_one_symbol_year(sym, y, sub, args.M, args.Y, args.Z)
            if r.empty:
                continue
            year_parts.append(r)
            wr = r["y_win"].mean() * 100
            print(f"  ({i}/{len(args.symbols)}) {sym:<6} "
                  f"{len(r):>5,} triggers  win={wr:5.1f}%")
        if year_parts:
            out_parts.append(pd.concat(year_parts, ignore_index=True))

    out = pd.concat(out_parts, ignore_index=True)
    out.to_pickle(out_path, compression="gzip")

    print(f"\n→ wrote {out_path}  ({out_path.stat().st_size/1e6:.1f} MB)")
    print(f"\nSummary across all years:")
    print(f"  n_triggers : {len(out):,}")
    print(f"  win_rate   : {out['y_win'].mean()*100:.2f}%")
    print(f"  loss_rate  : {(out['y_outcome']=='loss').mean()*100:.2f}%")
    print(f"  to_rate    : {(out['y_outcome']=='timeout').mean()*100:.2f}%")
    print(f"  mean y_ret : {out['y_ret'].mean()*100:+.3f}%")
    print(f"  expectancy : {out['y_ret'].mean()*100:+.3f}% per trade (gross)")
    print(f"  done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

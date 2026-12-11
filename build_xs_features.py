"""build_xs_features.py — attach cross-sectional features to trigger bars.

Adds 6 new features that the current 24-column feature set cannot see:

  spy_rel_ret_30       — symbol_ret_30 − spy_ret_30
                          (idiosyncratic momentum, controls for market beta)
  spy_rel_ret_60       — same at 60 min
  universe_breadth_30  — fraction of stocks50 with positive 30-min return
  universe_breadth_60  — same at 60 min
  symbol_rank_30       — percentile of symbol's 30-min return in universe
  concurrent_triggers  — count of OTHER symbols firing ret_5 ≥ 0.75% at same bar

These are cheap: precompute per-timestamp aggregates once from a
pivoted (timestamp × symbol) return matrix, then join back onto trigger bars.

USAGE
-----
    python3 build_xs_features.py
    python3 build_xs_features.py --years 2025 2026 --output results/xs_2526.pkl.gz
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from run_dynamic_intraday import DATA_DIRS, STOCKS_50_BY_ADV  # noqa: E402
from run_ytd_universe_scanner import _find_csv, _load_symbol_data  # noqa: E402


def _load_bars(data_dir: Path, symbol: str) -> pd.DataFrame | None:
    try:
        path = _find_csv(data_dir, symbol)
    except FileNotFoundError:
        return None
    return _load_symbol_data(path)


def _rth_mask(idx) -> np.ndarray:
    m = idx.hour * 60 + idx.minute
    return (m >= 570) & (m <= 960)


def _returns_at_horizons(close: pd.Series,
                          horizons: tuple[int, ...] = (5, 30, 60)) -> pd.DataFrame:
    """Compute per-bar returns at multiple horizons, per-day (avoid overnight)."""
    parts = []
    for _day, day_close in close.groupby(close.index.normalize(), sort=True):
        out = pd.DataFrame(index=day_close.index)
        for h in horizons:
            out[f"ret_{h}"] = day_close.pct_change(h)
        parts.append(out)
    return pd.concat(parts).sort_index()


# ---------------------------------------------------------------------------
def build_xs_for_year(data_dir: Path, symbols: list[str]) -> pd.DataFrame:
    """Returns a long DataFrame with columns:
       [timestamp, symbol, spy_rel_ret_30, spy_rel_ret_60,
        universe_breadth_30, universe_breadth_60, symbol_rank_30,
        concurrent_triggers]
    """
    print(f"  loading bars for {len(symbols)} symbols + SPY...")
    spy = _load_bars(data_dir, "SPY")
    if spy is None or spy.empty:
        raise SystemExit(f"SPY missing in {data_dir}")
    spy = spy.loc[_rth_mask(spy.index)]
    spy_rets = _returns_at_horizons(spy["Close"].astype(float), (5, 30, 60))

    # Load all symbols' return series
    sym_rets: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        bars = _load_bars(data_dir, sym)
        if bars is None or bars.empty:
            continue
        bars = bars.loc[_rth_mask(bars.index)]
        if bars.empty:
            continue
        sym_rets[sym] = _returns_at_horizons(bars["Close"].astype(float),
                                                (5, 30, 60))
    if not sym_rets:
        return pd.DataFrame()

    # Pivot to wide (timestamp × symbol) return matrices for ret_30 and ret_60
    def pivot_wide(col: str) -> pd.DataFrame:
        pieces = {s: df[col] for s, df in sym_rets.items()}
        return pd.concat(pieces, axis=1)  # columns = symbols

    print(f"  pivoting returns...")
    ret30_wide = pivot_wide("ret_30").sort_index()
    ret60_wide = pivot_wide("ret_60").sort_index()
    ret5_wide  = pivot_wide("ret_5").sort_index()

    # Compute per-timestamp cross-sectional aggregates
    print(f"  computing cross-sectional aggregates...")
    breadth_30 = (ret30_wide > 0).sum(axis=1) / ret30_wide.notna().sum(axis=1)
    breadth_60 = (ret60_wide > 0).sum(axis=1) / ret60_wide.notna().sum(axis=1)
    # Concurrent triggers: how many symbols had ret_5 ≥ 0.0075 at this bar?
    concurrent = (ret5_wide >= 0.0075).sum(axis=1)

    # SPY returns at the same timestamps
    spy_r30 = spy_rets["ret_30"].reindex(ret30_wide.index, method="nearest")
    spy_r60 = spy_rets["ret_60"].reindex(ret60_wide.index, method="nearest")

    # For each symbol × timestamp, compute spy-relative and rank
    print(f"  building per-symbol rows...")
    parts = []
    for sym in sym_rets:
        srets = sym_rets[sym].reindex(ret30_wide.index)
        rel_30 = srets["ret_30"] - spy_r30
        rel_60 = srets["ret_60"] - spy_r60
        # Rank: percentile of this symbol's ret_30 among all symbols
        # For each timestamp, rank column values
        row_rank = ret30_wide.rank(axis=1, pct=True)
        rank_30 = row_rank[sym]
        # Subtract 1 (self) from concurrent count so it's other-only
        conc_others = concurrent - (ret5_wide[sym] >= 0.0075).astype(int)

        df = pd.DataFrame({
            "symbol":               sym,
            "timestamp":            ret30_wide.index,
            "spy_rel_ret_30":       rel_30.values,
            "spy_rel_ret_60":       rel_60.values,
            "universe_breadth_30":  breadth_30.reindex(ret30_wide.index).values,
            "universe_breadth_60":  breadth_60.reindex(ret30_wide.index).values,
            "symbol_rank_30":       rank_30.values,
            "concurrent_triggers":  conc_others.reindex(ret30_wide.index).values,
        })
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    # Drop rows with NaN (warmup)
    out = out.dropna(subset=["spy_rel_ret_30", "spy_rel_ret_60"])
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir",   default="results/feature_matrix_v1/shards")
    ap.add_argument("--years",       nargs="+",
                     default=["2023", "2024", "2025", "2026"])
    ap.add_argument("--trigger-x",   type=float, default=0.0075)
    ap.add_argument("--output",      default="results/feature_matrix_v1/triggers_with_xs.pkl.gz")
    args = ap.parse_args()

    out_path = REPO / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Building XS features for {len(args.years)} years")
    all_out = []
    for year in args.years:
        t0 = time.time()
        print(f"\n[{year}]")
        # Load original trigger rows (features + labels already computed)
        shard = REPO / args.shard_dir / f"year={year}.pkl.gz"
        if not shard.exists():
            print(f"  ! missing {shard}")
            continue
        base = pd.read_pickle(shard)
        base = base.loc[base["ret_5"] >= args.trigger_x].copy()
        base["timestamp"] = pd.to_datetime(base["timestamp"])
        base["year"] = year
        print(f"  {len(base):,} base trigger rows")

        # Build XS features
        data_dir = REPO / DATA_DIRS[year]
        xs = build_xs_for_year(data_dir, STOCKS_50_BY_ADV)
        xs["timestamp"] = pd.to_datetime(xs["timestamp"])
        print(f"  {len(xs):,} XS rows built  (from {xs['symbol'].nunique()} symbols)")

        # Join
        merged = base.merge(xs, on=["timestamp", "symbol"], how="left")
        pre = len(merged)
        merged = merged.dropna(subset=["spy_rel_ret_30", "spy_rel_ret_60"])
        print(f"  merged: {pre:,} → {len(merged):,} after dropna")
        all_out.append(merged)
        print(f"  year done in {time.time()-t0:.1f}s")

    final = pd.concat(all_out, ignore_index=True)
    final.to_pickle(out_path, compression="gzip")

    print(f"\n{'='*60}")
    print(f"Wrote {out_path}  ({out_path.stat().st_size/1e6:.1f} MB)")
    print(f"  total rows: {len(final):,}")
    print(f"  columns   : {len(final.columns)}")
    # Print XS feature distributions
    xs_cols = ["spy_rel_ret_30", "spy_rel_ret_60", "universe_breadth_30",
                "universe_breadth_60", "symbol_rank_30", "concurrent_triggers"]
    desc = final[xs_cols].describe(percentiles=[0.01, 0.5, 0.99]).T
    desc = desc[["count", "mean", "std", "min", "1%", "50%", "99%", "max"]]
    print(f"\nXS feature distributions:")
    print(desc.to_string(float_format=lambda x: f"{x:>10.4f}"))


if __name__ == "__main__":
    main()

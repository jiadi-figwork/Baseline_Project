"""build_feature_matrix.py — produce results/feature_matrix_v1.parquet.

For each (year, symbol) in the Stocks-50 universe:
  - load the minute bars + SPY market index
  - call quantbot.features.build_features() → ~22 features per bar
  - call quantbot.features.build_labels()   → win / loss / timeout per bar
  - append (symbol, year, timestamp, *features, *labels) to a list

At the end, concat everything and write one parquet.

USAGE
-----
    # Smoke (one symbol, one year):
    python3 build_feature_matrix.py --symbols TSLA --years 2025

    # Full universe, all years (this is the production run):
    python3 build_feature_matrix.py --years 2023 2024 2025 2026 \\
            --output results/feature_matrix_v1.parquet
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from run_dynamic_intraday import (  # noqa: E402
    DATA_DIRS, STOCKS_50_BY_ADV,
)
from run_ytd_universe_scanner import _find_csv, _load_symbol_data  # noqa: E402
from quantbot.features import (  # noqa: E402
    build_features, build_labels, FEATURE_COLS, LabelConfig,
)


# ---------------------------------------------------------------------------
def _load_spy(year: str) -> pd.DataFrame | None:
    """Load SPY bars for the given year, or None if missing."""
    ddir = REPO / DATA_DIRS[year]
    try:
        path = _find_csv(ddir, "SPY")
    except FileNotFoundError:
        print(f"  ! SPY not found for {year} — market-context features will be NaN")
        return None
    return _load_symbol_data(path)


def _process_one(symbol: str, year: str, spy_bars: pd.DataFrame | None,
                  label_cfg: LabelConfig) -> pd.DataFrame:
    """Build features + labels for one symbol-year."""
    ddir = REPO / DATA_DIRS[year]
    try:
        bars = _load_symbol_data(_find_csv(ddir, symbol))
    except FileNotFoundError:
        return pd.DataFrame()
    if bars.empty:
        return pd.DataFrame()

    feats = build_features(bars, spy_bars=spy_bars)
    if feats.empty:
        return pd.DataFrame()
    labels = build_labels(bars, cfg=label_cfg)
    # Align on common index (both indexed by bar timestamp)
    df = feats.join(labels, how="inner")
    df = df.dropna(subset=FEATURE_COLS)
    if df.empty:
        return df
    df.insert(0, "symbol", symbol)
    df.insert(1, "year", year)
    df.insert(2, "timestamp", df.index)
    df = df.reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=STOCKS_50_BY_ADV,
                     help="Tickers to include (default: full stocks-50 universe)")
    ap.add_argument("--years", nargs="+", default=["2023", "2024", "2025", "2026"],
                     choices=list(DATA_DIRS.keys()))
    ap.add_argument("--output", default="results/feature_matrix_v1.pkl.gz",
                     help="Output path. Extension determines format: "
                          ".pkl/.pkl.gz (pickle, default), .parquet (needs "
                          "pyarrow), .csv/.csv.gz (slow & big, debug only).")
    ap.add_argument("--label-Y", type=float, default=0.005,
                     help="Target +Y%% (default 0.005 = +0.5%%)")
    ap.add_argument("--label-Z", type=float, default=0.010,
                     help="Stop -Z%% (default 0.010 = -1.0%%)")
    ap.add_argument("--label-M", type=int, default=60,
                     help="Max-hold bars (default 60 min)")
    ap.add_argument("--leak-check", action="store_true",
                     help="Run a slow but thorough no-look-ahead audit")
    args = ap.parse_args()

    label_cfg = LabelConfig(M=args.label_M, Y=args.label_Y, Z=args.label_Z)
    out_path = REPO / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Building feature matrix:")
    print(f"  universe : {len(args.symbols)} symbols")
    print(f"  years    : {args.years}")
    print(f"  label    : target +{label_cfg.Y*100:.2f}%, stop -{label_cfg.Z*100:.2f}%, M={label_cfg.M}")
    print(f"  output   : {out_path}")

    # Strategy: write one shard per (year), accumulate per-year sanity stats,
    # never hold more than one year × 50 symbols in memory at once.  Reading
    # back is `pd.concat([pd.read_pickle(p) for p in sorted(shard_dir.glob)])`.
    shard_dir = out_path.parent / out_path.stem.replace(".pkl", "") / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    grand_total_rows = 0
    grand_total_wins = 0
    nan_alerts: dict[str, float] = {}
    inf_alerts: dict[str, int] = {}
    t0 = time.time()

    for year in args.years:
        spy = _load_spy(year)
        print(f"\n[{year}] SPY bars loaded: {len(spy) if spy is not None else 0:,}")
        year_parts: list[pd.DataFrame] = []
        for i, sym in enumerate(args.symbols, 1):
            t1 = time.time()
            df = _process_one(sym, year, spy, label_cfg)
            if df.empty:
                print(f"  ({i}/{len(args.symbols)}) {sym:<6} — no data")
                continue
            year_parts.append(df)
            wins = df["y_win"].sum()
            print(f"  ({i}/{len(args.symbols)}) {sym:<6} "
                  f"rows={len(df):>7,}  wins={wins:>5,} "
                  f"({wins/len(df)*100:>5.1f}%)  "
                  f"in {time.time()-t1:5.2f}s")

        if not year_parts:
            print(f"  [{year}] no symbols produced rows")
            continue

        year_df = pd.concat(year_parts, ignore_index=True)
        del year_parts  # free

        # Per-year sanity (cheap on 1-year shard)
        nan_share = year_df[FEATURE_COLS].isna().mean()
        for c, v in nan_share[nan_share > 0].items():
            nan_alerts.setdefault(c, 0)
            nan_alerts[c] = max(nan_alerts[c], v)
        inf_mask = year_df[FEATURE_COLS].isin([np.inf, -np.inf])
        inf_counts = inf_mask.sum()
        for c, v in inf_counts[inf_counts > 0].items():
            inf_alerts[c] = inf_alerts.get(c, 0) + int(v)

        # Write shard
        shard_path = shard_dir / f"year={year}.pkl.gz"
        year_df.to_pickle(shard_path, compression="gzip")
        grand_total_rows += len(year_df)
        grand_total_wins += int(year_df["y_win"].sum())
        print(f"  → shard {shard_path.name}  rows={len(year_df):,}  "
              f"win_rate={year_df['y_win'].mean()*100:.1f}%  "
              f"file={shard_path.stat().st_size/1e6:.1f} MB")
        del year_df  # free

    print(f"\nTotal: {grand_total_rows:,} rows across {len(args.years)} years "
          f"in {time.time()-t0:.1f}s")

    print("\nSanity checks (aggregated across shards):")
    if nan_alerts:
        print("  ⚠ NaN observed in:")
        for c, v in nan_alerts.items():
            print(f"      {c:<28} max share = {v*100:.2f}%")
    else:
        print("  ✓ zero NaNs in feature columns (any year)")
    if inf_alerts:
        print("  ⚠ inf observed in:")
        for c, v in inf_alerts.items():
            print(f"      {c:<28} total = {v:,}")
    else:
        print("  ✓ no inf values")
    print(f"  base win rate: "
          f"{grand_total_wins/grand_total_rows*100:.2f}% "
          f"({grand_total_wins:,} / {grand_total_rows:,})")

    # Write a manifest so downstream code can find the shards
    manifest = pd.DataFrame({
        "year": args.years,
        "shard_path": [str((shard_dir / f"year={y}.pkl.gz").resolve())
                       for y in args.years],
    })
    manifest_path = out_path.parent / (out_path.stem.replace(".pkl", "")
                                         + "_manifest.csv")
    manifest.to_csv(manifest_path, index=False)
    print(f"\n→ shards in {shard_dir}")
    print(f"→ manifest at {manifest_path}")
    print(f"  load with: pd.concat([pd.read_pickle(p) for p in shard_paths])")

    # ----- Optional thorough leakage audit -----
    if args.leak_check:
        _audit_no_leakage(matrix.iloc[: min(2000, len(matrix))])


def _audit_no_leakage(sample: pd.DataFrame):
    """Recompute features on a small sample using ONLY bars ≤ each row's
    timestamp and confirm they match.  Slow — only run on a 2k-row sample.
    """
    print("\nRunning leakage audit on first 2,000 rows…")
    # Recompute per (symbol, year) using truncated history
    # NOTE: this is a paranoid check.  build_features is already structured
    # to use only causal rolling windows, so a mismatch here would mean
    # a bug in this script, not in the feature module.
    bad = 0
    for (sym, year), grp in sample.groupby(["symbol", "year"], sort=False):
        ddir = REPO / DATA_DIRS[year]
        try:
            bars = _load_symbol_data(_find_csv(ddir, sym))
        except FileNotFoundError:
            continue
        for _, row in grp.head(5).iterrows():
            # Truncate to bars ≤ this timestamp, recompute, check that
            # the last row matches.
            cutoff = row["timestamp"]
            truncated = bars.loc[bars.index <= cutoff]
            feats = build_features(truncated, spy_bars=None)
            if feats.empty:
                continue
            last = feats.iloc[-1]
            for c in FEATURE_COLS:
                if c.startswith("spy_") or c == "trigger_aligned_with_spy":
                    continue  # SPY context skipped in this paranoid recompute
                a, b = row[c], last[c]
                if pd.isna(a) and pd.isna(b):
                    continue
                if not np.isclose(a, b, equal_nan=True, atol=1e-8):
                    bad += 1
                    if bad < 10:
                        print(f"    {sym} {cutoff} {c}: full={a}  truncated={b}")
    if bad == 0:
        print("  ✓ no leakage detected on sample")
    else:
        print(f"  ⚠ {bad} mismatches — investigate")


if __name__ == "__main__":
    main()

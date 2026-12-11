"""proba_lookup.py — train + validate a forward-probability lookup table.

For every 1-min bar in the training period (default 2023-2024), compute:

  features at time t (backward-looking only):
    idx_pct      = (ema_fast - ema_slow) / close * 100
    area_pct     = cumsum since fresh_cross of idx_pct (when ema_above)
    atr_pct      = ATR_W / close * 100
    tod_bucket   = "morning" (0-90 min after open),
                   "midday"  (90-270),
                   "afternoon" (270-390)
    ema_above    = (ema_fast > ema_slow), boolean

  label:
    hit = max(close[t+1 : t+1+FWD_WINDOW]) / close[t] - 1 > HIT_THRESHOLD

Bucketize the continuous features into quantile bins (5 each by default,
edges fitted on training data only).  Cross with the categorical features.
For each bucket compute the empirical hit rate.  This is the trained table.

Validation: apply the same bucketization to the test period (default
2025-2026) using the train-fitted edges, look up predicted P from the
table, and compute the realized hit rate within each predicted-P decile.

Outputs (under --out-dir):
  proba_table.csv         per-bucket count + hit_rate + univariate stats
  bin_edges.json          fitted quantile edges (for reuse at runtime)
  calibration.csv         (decile, n, predicted_mean, realized_rate)
  calibration.png         calibration plot
  per_symbol_table.csv    if --per-symbol, separate table per symbol

Run:
  python3 proba_lookup.py --config config_xs_ma_area_v2.yaml
  python3 proba_lookup.py --all-stocks                    # 50-symbol universe
  python3 proba_lookup.py --per-symbol --symbols CAT MS   # per-symbol mode
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import yaml
except ImportError:
    yaml = None

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from run_dynamic_intraday import (  # noqa: E402
    DATA_DIRS, RTH_START, _load_universe, _slice_rth, STOCKS_50_BY_ADV,
)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
TRAIN_YEARS = ["2023", "2024"]
TEST_YEARS  = ["2025", "2026"]
MA_FAST     = 9
MA_SLOW     = 21
ATR_WINDOW  = 30
FWD_WINDOW  = 60          # next 60 bars (1 hour at 1-min)
HIT_THRESHOLD = 0.01      # 1% upside hit
N_QUANTILES = 5
TOD_EDGES   = [0, 90, 270, 390]            # minutes after RTH open
TOD_LABELS  = ["morning", "midday", "afternoon"]


# ---------------------------------------------------------------------------
# Per-bar feature + label computation
# ---------------------------------------------------------------------------
def _forward_max(close: pd.Series, w: int) -> np.ndarray:
    """For each index t, return max(close[t+1 : t+1+w]) — strictly forward."""
    arr = close.values.astype(float)
    n = len(arr)
    # Pad the *future* tail with NaN so the strided window has enough room.
    padded = np.concatenate([arr[1:], np.full(w, np.nan)])
    # sliding_window_view gives shape (n, w) — at row i, columns are
    # padded[i:i+w] = arr[i+1 : i+1+w].
    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(padded, w)
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning,
                                      message="All-NaN slice encountered")
            return np.nanmax(windows[:n], axis=1)


def _compute_one_day(bars: pd.DataFrame, day: pd.Timestamp,
                     symbol: str) -> pd.DataFrame:
    """Slice to RTH and compute (features, label) per bar for that day."""
    rth = _slice_rth(bars, day)
    if len(rth) < ATR_WINDOW + FWD_WINDOW + 5:
        return pd.DataFrame()

    close = rth["Close"].astype(float)
    high  = rth["High"].astype(float)
    low   = rth["Low"].astype(float)
    ema_f = close.ewm(span=MA_FAST, adjust=False).mean()
    ema_s = close.ewm(span=MA_SLOW, adjust=False).mean()
    ema_above = (ema_f > ema_s)
    above_prev = ema_above.shift(1, fill_value=False)
    fresh_cross = ema_above & ~above_prev

    idx_pct = (ema_f - ema_s) / close * 100.0
    group_key = fresh_cross.cumsum()
    masked = idx_pct.where(ema_above, 0.0)
    area_pct = masked.groupby(group_key).cumsum().where(ema_above, 0.0)

    prev_c = close.shift(1)
    tr = pd.concat([high - low,
                    (high - prev_c).abs(),
                    (low  - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean()
    atr_pct = (atr / close * 100.0)

    rth_open = day.normalize() + RTH_START
    tod_min = ((rth.index - rth_open).total_seconds() / 60).astype(int)

    fwd_max = _forward_max(close, FWD_WINDOW)
    hit = (fwd_max / close.values - 1 > HIT_THRESHOLD)
    valid_label = ~np.isnan(fwd_max)

    df = pd.DataFrame({
        "symbol": symbol,
        "year":   str(day.year),
        "date":   day.date().isoformat(),
        "ts":     rth.index,
        "tod_min": tod_min,
        "idx_pct": idx_pct.values,
        "area_pct": area_pct.values,
        "atr_pct": atr_pct.values,
        "ema_above": ema_above.values,
        "fwd_max_pct": (fwd_max / close.values - 1) * 100.0,
        "hit": hit.astype(int),
        "valid": valid_label & ~atr_pct.isna().values & ~idx_pct.isna().values,
    })
    df = df[df.valid].drop(columns="valid").reset_index(drop=True)
    return df


def _walk_universe(years: list[str], symbols: list[str]) -> pd.DataFrame:
    """Compute (features, label) DataFrame for the entire (years × symbols) cube.

    Note: keep this for the small/smoke path; large runs should use the
    streaming functions below.
    """
    out = []
    for y in years:
        ddir = REPO / DATA_DIRS[y]
        if not ddir.exists():
            print(f"  [{y}] missing data dir; skipping")
            continue
        uni = _load_universe(ddir, symbols)
        if not uni:
            continue
        days = sorted({d.normalize() for df in uni.values()
                       for d in df.index.normalize().unique()})
        print(f"  [{y}] {len(uni)} symbols × {len(days)} days = "
              f"{len(uni)*len(days):,} sym-days")
        for sym, bars in uni.items():
            for day in days:
                rows = _compute_one_day(bars, day, sym)
                if not rows.empty:
                    out.append(rows)
    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True)


def _iter_symbol_year(years: list[str], symbols: list[str]):
    """Yield (year, symbol, df_of_features_for_that_symbol_year) — streaming.

    Frees universe data after each year, so memory peak is bounded by the
    largest single year × all symbols' minute bars (manageable).
    """
    for y in years:
        ddir = REPO / DATA_DIRS[y]
        if not ddir.exists():
            continue
        uni = _load_universe(ddir, symbols)
        if not uni:
            continue
        days = sorted({d.normalize() for df in uni.values()
                       for d in df.index.normalize().unique()})
        print(f"  [{y}] {len(uni)} symbols × {len(days)} days = "
              f"{len(uni)*len(days):,} sym-days")
        for sym, bars in uni.items():
            chunks = []
            for day in days:
                rows = _compute_one_day(bars, day, sym)
                if not rows.empty:
                    chunks.append(rows)
            if not chunks:
                continue
            yield y, sym, pd.concat(chunks, ignore_index=True)
        # Release this year's universe before next iteration.
        del uni


# ---------------------------------------------------------------------------
# Bucketization
# ---------------------------------------------------------------------------
def _fit_edges(df: pd.DataFrame, q: int = N_QUANTILES) -> dict:
    """Fit quantile edges for the continuous features on the training set."""
    edges = {}
    for col in ("idx_pct", "area_pct", "atr_pct"):
        # Use only ema_above=True rows for area_pct (since area is masked to 0
        # otherwise and would skew the quantiles).
        sub = df[col].values
        if col == "area_pct":
            sub = df.loc[df.ema_above, col].values
        # Drop NaN/inf
        sub = sub[np.isfinite(sub)]
        edges[col] = np.quantile(sub, np.linspace(0, 1, q + 1)).tolist()
        # Replace exact 0/1 endpoints with -inf/+inf so test-time outliers
        # land in the extreme bins instead of NaN.
        edges[col][0]  = -np.inf
        edges[col][-1] =  np.inf
    edges["tod_min_bins"]   = TOD_EDGES
    edges["tod_min_labels"] = TOD_LABELS
    return edges


def _bucketize(df: pd.DataFrame, edges: dict) -> pd.DataFrame:
    """Add bucket-key columns to df using the fitted edges."""
    df = df.copy()
    for col in ("idx_pct", "area_pct", "atr_pct"):
        df[f"{col}_b"] = pd.cut(df[col], bins=edges[col], labels=False,
                                  include_lowest=True)
    df["tod_b"] = pd.cut(df["tod_min"], bins=edges["tod_min_bins"],
                          labels=edges["tod_min_labels"],
                          include_lowest=True, right=False)
    df["ema_above_b"] = df["ema_above"].astype(int)
    df["bucket"] = (df["idx_pct_b"].astype(str)  + "|" +
                     df["area_pct_b"].astype(str) + "|" +
                     df["atr_pct_b"].astype(str)  + "|" +
                     df["tod_b"].astype(str)      + "|" +
                     df["ema_above_b"].astype(str))
    return df


def _build_table(train_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-bucket count, hit rate, and feature centroids."""
    g = train_df.groupby("bucket")
    out = pd.DataFrame({
        "n": g.size(),
        "hits": g["hit"].sum(),
        "hit_rate": g["hit"].mean(),
        "avg_idx": g["idx_pct"].mean(),
        "avg_area": g["area_pct"].mean(),
        "avg_atr": g["atr_pct"].mean(),
        "avg_fwd_max": g["fwd_max_pct"].mean(),
    }).reset_index()
    out = out.sort_values("hit_rate", ascending=False)
    return out


def _apply_table(test_df: pd.DataFrame, table: pd.DataFrame,
                  prior: float) -> pd.DataFrame:
    """Look up predicted P per test bar; fall back to prior for unseen buckets."""
    rate_map = table.set_index("bucket")["hit_rate"].to_dict()
    n_map = table.set_index("bucket")["n"].to_dict()
    pred = test_df["bucket"].map(rate_map)
    n_in_bucket = test_df["bucket"].map(n_map).fillna(0).astype(int)
    pred = pred.fillna(prior)
    out = test_df.copy()
    out["predicted_p"] = pred.values
    out["bucket_n_train"] = n_in_bucket.values
    return out


def _calibration(test_with_pred: pd.DataFrame, n_deciles: int = 10
                  ) -> pd.DataFrame:
    """Bin test bars by predicted P and compute realized hit rates."""
    df = test_with_pred.copy()
    df["decile"] = pd.qcut(df["predicted_p"], n_deciles,
                             labels=False, duplicates="drop")
    g = df.groupby("decile")
    out = pd.DataFrame({
        "n": g.size(),
        "predicted_mean": g["predicted_p"].mean(),
        "predicted_min":  g["predicted_p"].min(),
        "predicted_max":  g["predicted_p"].max(),
        "realized_rate":  g["hit"].mean(),
        "avg_fwd_max_pct": g["fwd_max_pct"].mean(),
    }).reset_index()
    return out


def _plot_calibration(cal: pd.DataFrame, prior: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot([0, 1], [0, 1], color="#888", linewidth=0.8,
             linestyle="--", label="perfect calibration")
    ax.axhline(prior, color="#444", linewidth=0.6, linestyle=":",
                label=f"unconditional baseline ({prior*100:.1f}%)")
    ax.scatter(cal["predicted_mean"], cal["realized_rate"],
                s=60 + cal["n"] / 1000.0, color="#1f77b4",
                edgecolor="black", linewidth=0.5, zorder=3,
                label="decile (size = n)")
    for _, row in cal.iterrows():
        ax.text(row["predicted_mean"], row["realized_rate"] + 0.005,
                 f"{int(row['n']):,}", fontsize=7, ha="center")
    ax.set_xlabel("Predicted P(hit > 1% in 60 min)  — from 2023–2024 table")
    ax.set_ylabel("Realized hit rate on out-of-sample bars (2025–2026)")
    ax.set_title("Calibration: trained probability vs out-of-sample reality\n"
                  "Above the dashed line = under-predicting; below = over-predicting")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _load_yaml(path: str | None) -> dict:
    if not path:
        return {}
    if yaml is None:
        raise RuntimeError("PyYAML required for --config; pip install pyyaml")
    return yaml.safe_load(Path(path).read_text()) or {}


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
    p.add_argument("--all-stocks", action="store_true",
                   help="Override config + --symbols and use STOCKS_50_BY_ADV.")
    p.add_argument("--train-years", nargs="+", default=TRAIN_YEARS)
    p.add_argument("--test-years",  nargs="+", default=TEST_YEARS)
    p.add_argument("--per-symbol", action="store_true",
                   help="Build separate table per symbol instead of pooled.")
    p.add_argument("--n-quantiles", type=int, default=N_QUANTILES)
    p.add_argument("--out-dir", default="results/proba_lookup")
    return p.parse_args()


def _streaming_train(years: list[str], symbols: list[str], n_quantiles: int,
                       sample_target: int = 500_000) -> tuple[dict, pd.DataFrame, float]:
    """Two-pass streaming training:
       Pass 1: collect a feature sample (downsampled) to fit quantile edges.
       Pass 2: walk again, bucketize on the fly, accumulate per-bucket counts.

    Returns (edges, table_df, prior).  Memory peak: at most one symbol's
    worth of bars + the bucket counter dicts.
    """
    # ---- Pass 1: sample for quantile fit ----
    sample_chunks = []
    rows_seen = 0
    print("    pass 1: collecting sample for quantile-edge fit...")
    for y, sym, df in _iter_symbol_year(years, symbols):
        # Take roughly proportional sample from each symbol (capped).
        if rows_seen >= sample_target:
            # Still iterate to keep total counter, but skip sample appends
            rows_seen += len(df)
            continue
        # Take everything if we're under target; else thin out.
        sample_chunks.append(df[["idx_pct","area_pct","atr_pct","ema_above"]])
        rows_seen += len(df)
    sample_df = pd.concat(sample_chunks, ignore_index=True)
    edges = _fit_edges(sample_df, q=n_quantiles)
    print(f"    pass 1: fit edges from sample of {len(sample_df):,} bars")
    del sample_chunks, sample_df

    # ---- Pass 2: bucketize + accumulate ----
    print("    pass 2: streaming bucket aggregation...")
    bucket_n: dict[str, int] = {}
    bucket_hits: dict[str, int] = {}
    bucket_idx_sum: dict[str, float] = {}
    bucket_area_sum: dict[str, float] = {}
    bucket_atr_sum: dict[str, float] = {}
    bucket_fwdmax_sum: dict[str, float] = {}
    total_n = 0
    total_hits = 0
    for y, sym, df in _iter_symbol_year(years, symbols):
        df_b = _bucketize(df, edges)
        # Aggregate per bucket WITHIN this symbol-year, then merge into globals.
        g = df_b.groupby("bucket").agg(
            n=("hit","size"),
            hits=("hit","sum"),
            idx_sum=("idx_pct","sum"),
            area_sum=("area_pct","sum"),
            atr_sum=("atr_pct","sum"),
            fwd_sum=("fwd_max_pct","sum"),
        )
        for bucket, row in g.iterrows():
            bucket_n[bucket]    = bucket_n.get(bucket, 0) + int(row["n"])
            bucket_hits[bucket] = bucket_hits.get(bucket, 0) + int(row["hits"])
            bucket_idx_sum[bucket]  = bucket_idx_sum.get(bucket, 0.0) + float(row["idx_sum"])
            bucket_area_sum[bucket] = bucket_area_sum.get(bucket, 0.0) + float(row["area_sum"])
            bucket_atr_sum[bucket]  = bucket_atr_sum.get(bucket, 0.0) + float(row["atr_sum"])
            bucket_fwdmax_sum[bucket] = bucket_fwdmax_sum.get(bucket, 0.0) + float(row["fwd_sum"])
        total_n += len(df_b)
        total_hits += int(df_b["hit"].sum())
        del df, df_b, g

    if total_n == 0:
        return edges, pd.DataFrame(), 0.0

    table = pd.DataFrame({
        "bucket": list(bucket_n.keys()),
        "n":      [bucket_n[b]    for b in bucket_n],
        "hits":   [bucket_hits[b] for b in bucket_n],
    })
    table["hit_rate"]    = table["hits"] / table["n"]
    table["avg_idx"]     = [bucket_idx_sum[b]    / bucket_n[b] for b in table["bucket"]]
    table["avg_area"]    = [bucket_area_sum[b]   / bucket_n[b] for b in table["bucket"]]
    table["avg_atr"]     = [bucket_atr_sum[b]    / bucket_n[b] for b in table["bucket"]]
    table["avg_fwd_max"] = [bucket_fwdmax_sum[b] / bucket_n[b] for b in table["bucket"]]
    table = table.sort_values("hit_rate", ascending=False).reset_index(drop=True)
    prior = total_hits / total_n
    print(f"    pass 2: {total_n:,} train rows → {len(table):,} buckets, prior={prior*100:.2f}%")
    return edges, table, prior


def _streaming_validate(years: list[str], symbols: list[str],
                          edges: dict, table: pd.DataFrame, prior: float,
                          ) -> pd.DataFrame:
    """Walk test data, look up predicted P, accumulate (predicted_p, hit, fwd_max)
    triples and return a single DataFrame for calibration.

    The (predicted_p, hit) pairs are small (~16 bytes each), so 5M of them fit
    in ~80MB easily.
    """
    rate_map = table.set_index("bucket")["hit_rate"].to_dict()
    n_map = table.set_index("bucket")["n"].to_dict()
    chunks = []
    total = 0
    for y, sym, df in _iter_symbol_year(years, symbols):
        df_b = _bucketize(df, edges)
        df_b["predicted_p"] = df_b["bucket"].map(rate_map).fillna(prior)
        df_b["bucket_n_train"] = df_b["bucket"].map(n_map).fillna(0).astype(int)
        slim = df_b[["predicted_p", "hit", "fwd_max_pct", "bucket_n_train"]] \
            .copy()
        # Downcast for memory.
        slim["predicted_p"] = slim["predicted_p"].astype("float32")
        slim["fwd_max_pct"] = slim["fwd_max_pct"].astype("float32")
        slim["hit"] = slim["hit"].astype("int8")
        chunks.append(slim)
        total += len(slim)
        del df, df_b, slim
    if not chunks:
        return pd.DataFrame()
    out = pd.concat(chunks, ignore_index=True)
    print(f"    test rows scored: {total:,}")
    return out


def main() -> int:
    args = _parse_args()
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.all_stocks:
        symbols = list(STOCKS_50_BY_ADV)
    else:
        symbols = args.symbols or list(STOCKS_50_BY_ADV)

    print("=" * 86)
    print(f" proba_lookup  symbols={len(symbols)}  train={args.train_years}  test={args.test_years}")
    print(f" features: idx_pct, area_pct, atr_pct, tod_bucket, ema_above")
    print(f" label:    P(max close[t+1..t+{FWD_WINDOW}] / close[t] - 1 > {HIT_THRESHOLD*100:.1f}%)")
    print(f" mode:     STREAMING ({'PER-SYMBOL not yet streaming' if args.per_symbol else 'POOLED-UNIVERSE'})")
    print("=" * 86)

    if args.per_symbol:
        print("WARNING: --per-symbol uses the in-memory path; may OOM on 50 symbols.")
        print("         Continuing with the in-memory implementation for now.")
        train_df = _walk_universe(args.train_years, symbols)
        test_df  = _walk_universe(args.test_years,  symbols)
        edges = _fit_edges(train_df, q=args.n_quantiles)
        train_b = _bucketize(train_df, edges)
        test_b  = _bucketize(test_df,  edges)
        prior = train_df["hit"].mean()
        pooled = _build_table(train_b)
        scored_chunks = []
        per_sym_tables = []
        for sym in symbols:
            sym_train = train_b[train_b.symbol == sym]
            sym_test  = test_b [test_b .symbol == sym]
            if sym_test.empty:
                continue
            if len(sym_train) >= 5000:
                tbl = _build_table(sym_train)
                sparse = tbl[tbl["n"] < 30].set_index("bucket")
                if not sparse.empty:
                    pooled_idx = pooled.set_index("bucket")
                    for b in sparse.index:
                        if b in pooled_idx.index and pooled_idx.loc[b, "n"] >= 100:
                            tbl.loc[tbl.bucket == b, "hit_rate"] = pooled_idx.loc[b, "hit_rate"]
            else:
                tbl = pooled
            sym_test_scored = _apply_table(sym_test, tbl, prior)
            scored_chunks.append(sym_test_scored)
            tbl_out = tbl.copy()
            tbl_out["symbol"] = sym
            per_sym_tables.append(tbl_out)
        scored = pd.concat(scored_chunks, ignore_index=True)
        pd.concat(per_sym_tables, ignore_index=True).to_csv(
            out_dir / "per_symbol_table.csv", index=False, float_format="%.4f")
        pooled.to_csv(out_dir / "proba_table.csv",
                       index=False, float_format="%.4f")
    else:
        # Pooled universe — streaming path
        print("\n[1/3] Training (streaming, two passes over data)...")
        edges, table, prior = _streaming_train(
            args.train_years, symbols, args.n_quantiles)
        print(f"  unconditional hit rate (training): {prior*100:.2f}%")
        print(f"  unique buckets:                    {len(table):,}")
        table.to_csv(out_dir / "proba_table.csv",
                      index=False, float_format="%.4f")

        print("\n[2/3] Scoring test data (streaming)...")
        scored = _streaming_validate(
            args.test_years, symbols, edges, table, prior)
        if scored.empty:
            print("ERROR: no scored test rows")
            return 1

    # Save edges for runtime reuse
    edges_serial = {}
    for k, v in edges.items():
        if isinstance(v, list):
            edges_serial[k] = [(float(x) if not isinstance(x, str) else x)
                                for x in v]
        else:
            edges_serial[k] = v
    (out_dir / "bin_edges.json").write_text(json.dumps(edges_serial, indent=2))

    # ---- Validate ----
    print("\n[3/3] Computing calibration table...")
    cal = _calibration(scored, n_deciles=10)
    cal.to_csv(out_dir / "calibration.csv", index=False, float_format="%.4f")
    _plot_calibration(cal, prior, out_dir / "calibration.png")

    # Console summary
    print()
    print("=" * 86)
    print(" Calibration table — predicted P decile vs realized hit rate")
    print(" (bigger gap between top and bottom decile = stronger signal)")
    print("=" * 86)
    print(cal.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    top, bot = cal.iloc[-1], cal.iloc[0]
    lift = top["realized_rate"] / bot["realized_rate"] if bot["realized_rate"] > 0 else float("nan")
    print()
    print(f"  Top decile  (predicted ~{top['predicted_mean']*100:.1f}%):  "
          f"realized {top['realized_rate']*100:.2f}%  on {int(top['n']):,} bars")
    print(f"  Bottom decile (predicted ~{bot['predicted_mean']*100:.1f}%):  "
          f"realized {bot['realized_rate']*100:.2f}%  on {int(bot['n']):,} bars")
    print(f"  Top/bottom lift: {lift:.2f}x  (1.0 = no signal; >1.5 is meaningful)")
    print()
    print(f"  Outputs: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

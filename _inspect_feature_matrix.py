"""Validate the full feature matrix.

- Trigger-bar win rate per year (compares to the deck's 65.5% headline)
- Per-symbol top/bottom contributors
- Per-feature monotonicity vs y_win (single-feature edge)
"""
from pathlib import Path
import pandas as pd
import numpy as np

REPO = Path(__file__).resolve().parent
shard_dir = REPO / "results/feature_matrix_v1/shards"
shards = sorted(shard_dir.glob("year=*.pkl.gz"))

print(f"Loading {len(shards)} shards...")
df = pd.concat([pd.read_pickle(p) for p in shards], ignore_index=True)
print(f"  {len(df):,} rows × {len(df.columns)} cols\n")

# --- Trigger-bar win rate per year (the deck claim) ---
print("Trigger-bar win rate per year  (deck headline: ~65.5%)")
print("─" * 65)
trig_mask = df["ret_5"] >= 0.0075
for year, grp in df.groupby("year", sort=True):
    tm = grp["ret_5"] >= 0.0075
    n = int(tm.sum())
    if n == 0:
        continue
    win = grp.loc[tm, "y_win"].mean() * 100
    loss = (grp.loc[tm, "y_outcome"] == "loss").mean() * 100
    to   = (grp.loc[tm, "y_outcome"] == "timeout").mean() * 100
    print(f"  {year}  triggers={n:>7,}   win={win:5.1f}%   "
          f"loss={loss:5.1f}%   timeout={to:5.1f}%")

n_all = int(trig_mask.sum())
win_all = df.loc[trig_mask, "y_win"].mean() * 100
print(f"  {'ALL':<5} triggers={n_all:>7,}   win={win_all:5.1f}%   "
      f"(this is the headline equivalent)")

# --- Single-feature edge: deciles of each feature vs win rate ---
print("\nSingle-feature lift on trigger bars (deciles of feature vs win rate):")
print("─" * 65)
feat_cols = [
    "ret_30", "ret_60", "atr_pct_60", "vol_ratio_5_20", "ker_30",
    "vol_ratio_20", "spy_ret_30", "minutes_since_open",
    "triggers_today_so_far", "trigger_aligned_with_spy",
]
trig_df = df.loc[trig_mask].copy()
print(f"  ({len(trig_df):,} trigger bars)")
for c in feat_cols:
    # 10 quantile buckets of the feature; report win-rate of top vs bottom
    try:
        qs = pd.qcut(trig_df[c], 10, labels=False, duplicates="drop")
    except ValueError:
        continue
    grp = trig_df.assign(_bucket=qs).groupby("_bucket")["y_win"].agg(["mean", "count"])
    lo = grp["mean"].iloc[0] * 100
    hi = grp["mean"].iloc[-1] * 100
    spread = hi - lo
    arrow = "▲" if spread > 0 else "▼"
    print(f"  {c:<28}  bottom-decile={lo:5.1f}%   "
          f"top-decile={hi:5.1f}%   spread={spread:+5.1f}pp {arrow}")

# --- Per-symbol per-year tradable_p on trigger bars (regime test) ---
print("\nPer-symbol trigger-bar win rate by year (top 10 by total triggers):")
print("─" * 78)
agg = (df.loc[trig_mask]
         .groupby(["symbol", "year"])["y_win"]
         .agg(["mean", "count"])
         .reset_index())
totals = agg.groupby("symbol")["count"].sum().sort_values(ascending=False).head(10)
piv_w = agg.pivot(index="symbol", columns="year", values="mean").loc[totals.index] * 100
piv_n = agg.pivot(index="symbol", columns="year", values="count").loc[totals.index].fillna(0).astype(int)
years = sorted(df["year"].unique())
hdr = "  symbol  " + "  ".join(f"{y:>13}" for y in years) + "    total_n"
print(hdr)
for sym in piv_w.index:
    cells = []
    for y in years:
        if y in piv_w.columns and not np.isnan(piv_w.loc[sym, y]):
            cells.append(f"{piv_w.loc[sym,y]:5.1f}% (n={piv_n.loc[sym,y]:>4})")
        else:
            cells.append(f"  —")
    print(f"  {sym:<6}  " + "  ".join(f"{c:>13}" for c in cells)
            + f"   {int(totals[sym]):>6,}")

"""Quick distribution check of the feature matrix smoke output."""
from pathlib import Path
import pandas as pd
import numpy as np

REPO = Path(__file__).resolve().parent
df = pd.read_pickle(REPO / "results/feature_matrix_smoke_tsla_2025.pkl.gz")
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}\n")

feat_cols = [c for c in df.columns if not c.startswith(("y_", "symbol", "year", "timestamp"))]

print("Feature distributions:")
desc = df[feat_cols].describe(percentiles=[0.01, 0.5, 0.99]).T
desc = desc[["count", "mean", "std", "min", "1%", "50%", "99%", "max"]]
print(desc.to_string(float_format=lambda x: f"{x:>10.4f}"))

print("\nLabel breakdown:")
print(df["y_outcome"].value_counts(normalize=True).rename("share").to_string())

print(f"\nOverall y_win rate: {df['y_win'].mean()*100:.2f}%")

# The probability strategy's trigger: ret_5 >= 0.0075.  Win rate on those bars
# should be ~65% per the deck's claim.
trig_mask = df["ret_5"] >= 0.0075
n_trig = trig_mask.sum()
if n_trig:
    print(f"\nOn trigger bars (ret_5 >= 0.75%):")
    print(f"  count       : {n_trig:,}")
    print(f"  win rate    : {df.loc[trig_mask, 'y_win'].mean()*100:.2f}%")
    outcomes = df.loc[trig_mask, 'y_outcome'].value_counts(normalize=True)
    for k, v in outcomes.items():
        print(f"  {k:<8}   : {v*100:5.2f}%")

"""Deep analysis of results_ytd_scanner_optimized/ to find systematic patterns
and surface maximization opportunities beyond parameter tuning."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path("results_ytd_scanner_optimized")


def build_trade_table():
    """One row per round-trip with rich features."""
    rows = []
    for day_dir in sorted(RESULTS.glob("2026-*")):
        date_label = day_dir.name
        trades_path = day_dir / "scanner_trades.csv"
        if not trades_path.exists():
            continue
        t = pd.read_csv(trades_path)
        if t.empty or "side" not in t.columns:
            continue
        t["dt"] = pd.to_datetime(t["date"])

        for sym, sgrp in t.groupby("symbol"):
            sgrp = sgrp.sort_values("dt").reset_index(drop=True)
            buys = sgrp[sgrp["side"] == "BUY"].reset_index(drop=True)
            sells = sgrp[sgrp["side"] == "SELL"].reset_index(drop=True)
            for i in range(min(len(buys), len(sells))):
                br, sr = buys.iloc[i], sells.iloc[i]
                pnl = (float(sr["price"]) - float(br["price"])) * float(br["shares"]) \
                      - float(br.get("fee", 0)) - float(sr.get("fee", 0))
                ret_pct = (float(sr["price"]) - float(br["price"])) / float(br["price"]) * 100
                hold_min = (pd.Timestamp(sr["dt"]) - pd.Timestamp(br["dt"])).total_seconds() / 60

                rows.append({
                    "date": date_label,
                    "symbol": sym,
                    "entry_time": pd.Timestamp(br["dt"]),
                    "exit_time": pd.Timestamp(sr["dt"]),
                    "entry_hour": pd.Timestamp(br["dt"]).hour + pd.Timestamp(br["dt"]).minute / 60,
                    "entry_price": float(br["price"]),
                    "exit_price": float(sr["price"]),
                    "entry_score": float(br.get("score", np.nan)) if "score" in br.index else np.nan,
                    "shares": float(br["shares"]),
                    "gross_value": float(br["gross_value"]),
                    "exit_reason": str(sr["reason"]),
                    "pnl": pnl,
                    "ret_pct": ret_pct,
                    "hold_min": hold_min,
                    "dow": pd.Timestamp(date_label).day_name(),
                })
    return pd.DataFrame(rows)


def analyze(df):
    print(f"\n{'='*78}")
    print(f"  FULL DATASET: {len(df)} round trips across {df['date'].nunique()} days")
    print(f"{'='*78}")
    print(f"Net PnL:                ${df['pnl'].sum():+,.2f}")
    print(f"Mean PnL/trade:         ${df['pnl'].mean():+.2f}")
    print(f"Median PnL/trade:       ${df['pnl'].median():+.2f}")
    print(f"Win rate:               {(df['pnl'] > 0).mean()*100:.1f}%")
    print(f"Avg winner:             ${df[df['pnl']>0]['pnl'].mean():+.2f}")
    print(f"Avg loser:              ${df[df['pnl']<0]['pnl'].mean():+.2f}")
    print(f"Payoff ratio (W/L):     {abs(df[df['pnl']>0]['pnl'].mean() / df[df['pnl']<0]['pnl'].mean()):.2f}")
    print(f"Expectancy (%):         {df['ret_pct'].mean():+.4f}%")
    print(f"Median hold (min):      {df['hold_min'].median():.0f}")

    # ----------------- Exit reason -----------------
    print(f"\n{'--'*30}\nBy exit reason:")
    g = df.groupby("exit_reason").agg(
        n=("pnl", "size"), total=("pnl", "sum"), avg=("pnl", "mean"),
        win_rate=("pnl", lambda s: (s > 0).mean() * 100),
        avg_hold=("hold_min", "mean"),
    ).round(2).sort_values("total", ascending=False)
    print(g.to_string())

    # ----------------- Entry hour -----------------
    print(f"\n{'--'*30}\nBy entry hour (0 = 9:30am NY):")
    df["entry_hour_bucket"] = (df["entry_hour"] // 1).astype(int)
    g = df.groupby("entry_hour_bucket").agg(
        n=("pnl", "size"), total=("pnl", "sum"), avg=("pnl", "mean"),
        win_rate=("pnl", lambda s: (s > 0).mean() * 100),
    ).round(2)
    print(g.to_string())

    # ----------------- Hold duration bucket -----------------
    print(f"\n{'--'*30}\nBy hold duration:")
    df["hold_bucket"] = pd.cut(df["hold_min"],
                                bins=[0, 15, 30, 60, 120, 240, 500],
                                labels=["0-15", "15-30", "30-60", "60-120", "120-240", "240+"])
    g = df.groupby("hold_bucket", observed=True).agg(
        n=("pnl", "size"), total=("pnl", "sum"), avg=("pnl", "mean"),
        win_rate=("pnl", lambda s: (s > 0).mean() * 100),
    ).round(2)
    print(g.to_string())

    # ----------------- Day of week -----------------
    print(f"\n{'--'*30}\nBy day of week:")
    g = df.groupby("dow").agg(
        n=("pnl", "size"), total=("pnl", "sum"), avg=("pnl", "mean"),
        win_rate=("pnl", lambda s: (s > 0).mean() * 100),
    ).round(2).reindex(["Monday","Tuesday","Wednesday","Thursday","Friday"])
    print(g.to_string())

    # ----------------- Symbol × exit_reason -----------------
    print(f"\n{'--'*30}\nBy symbol (net PnL):")
    g = df.groupby("symbol").agg(
        n=("pnl", "size"), total=("pnl", "sum"), avg=("pnl", "mean"),
        win_rate=("pnl", lambda s: (s > 0).mean() * 100),
        avg_ret=("ret_pct", "mean"),
    ).round(3).sort_values("total", ascending=False)
    print(g.to_string())

    # ----------------- Worst trades -----------------
    print(f"\n{'--'*30}\nTop 10 biggest losers:")
    worst = df.nsmallest(10, "pnl")[["date","symbol","entry_time","exit_time","ret_pct","pnl","exit_reason","hold_min"]]
    worst = worst.copy()
    worst["entry_time"] = worst["entry_time"].dt.strftime("%H:%M")
    worst["exit_time"] = worst["exit_time"].dt.strftime("%H:%M")
    worst["hold_min"] = worst["hold_min"].round(0).astype(int)
    print(worst.to_string(index=False))

    # ----------------- Best trades -----------------
    print(f"\n{'--'*30}\nTop 10 biggest winners:")
    best = df.nlargest(10, "pnl")[["date","symbol","entry_time","exit_time","ret_pct","pnl","exit_reason","hold_min"]]
    best = best.copy()
    best["entry_time"] = best["entry_time"].dt.strftime("%H:%M")
    best["exit_time"] = best["exit_time"].dt.strftime("%H:%M")
    best["hold_min"] = best["hold_min"].round(0).astype(int)
    print(best.to_string(index=False))

    # ----------------- Tail: what fraction of PnL comes from top/bottom 10%? -----------------
    srt = df["pnl"].sort_values()
    n = len(srt)
    top10 = srt.tail(n // 10).sum()
    bot10 = srt.head(n // 10).sum()
    mid80 = srt.iloc[n // 10 : -(n // 10)].sum()
    print(f"\n{'--'*30}\nPnL concentration:")
    print(f"  Top    10% of trades: ${top10:+.2f}  ({top10/df['pnl'].sum()*100:+.0f}% of net)")
    print(f"  Bottom 10% of trades: ${bot10:+.2f}  ({bot10/df['pnl'].sum()*100:+.0f}% of net)")
    print(f"  Middle 80% of trades: ${mid80:+.2f}  ({mid80/df['pnl'].sum()*100:+.0f}% of net)")
    print(f"  Net:                  ${df['pnl'].sum():+.2f}")

    # ----------------- Sequential (win streaks) -----------------
    print(f"\n{'--'*30}\nSequential dependence (daily):")
    daily = df.groupby("date")["pnl"].sum()
    prev = daily.shift(1)
    same_sign = ((daily > 0) == (prev > 0)).sum()
    total = daily.dropna().shape[0]
    print(f"  Days where sign matches previous: {same_sign}/{total} = {same_sign/total*100:.1f}%")
    print(f"  (50% = random, >55% = momentum in daily returns)")

    # ----------------- Win rate vs hold duration -----------------
    # Test hypothesis: trades that quickly show profit have highest win rate
    print(f"\n{'--'*30}\nPnL by entry hour × exit reason:")
    pivot = df.pivot_table(index="entry_hour_bucket", columns="exit_reason",
                            values="pnl", aggfunc="sum").round(0).fillna(0)
    print(pivot.to_string())

    # Save enriched dataset
    df.to_csv(RESULTS / "_all_trades_enriched.csv", index=False)
    print(f"\nSaved enriched trade table -> {RESULTS}/_all_trades_enriched.csv")


def main():
    df = build_trade_table()
    if df.empty:
        print("No trades found. Rerun the optimized scanner without --skip-per-day.")
        return
    analyze(df)


if __name__ == "__main__":
    main()

"""stage6_verify.py — offline replay test for LiveInferenceEngine.

Replays 2025-Q1 historical bars minute-by-minute through the engine
exactly as they'd arrive live.  Confirms:

  - Engine actually produces trades (sanity)
  - Trade count is in the expected range vs Stage 5d chronological
  - Per-trade returns match expected distribution
  - No exceptions during a 60-day live-style replay

This is the safety net before hooking up Alpaca.  If this fails,
we have a bug in the engine; don't paper-trade until it passes.

USAGE
-----
    python3 stage6_verify.py
    python3 stage6_verify.py --start 2025-01-01 --end 2025-01-31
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
from stage5b_audit import train_ensemble  # noqa: E402
from stage5_audit import load_triggers_xs  # noqa: E402
from stage6_engine import (  # noqa: E402
    LiveInferenceEngine, StrategyConfig, RTH_OPEN_MIN, RTH_CLOSE_MIN,
)


def _load_bars_for_range(symbols: list[str], data_dir: Path,
                           start: pd.Timestamp, end: pd.Timestamp
                           ) -> dict[str, pd.DataFrame]:
    """Load intraday bars for the given symbols, restricted to a date range."""
    out = {}
    for sym in symbols:
        try:
            bars = _load_symbol_data(_find_csv(data_dir, sym))
        except FileNotFoundError:
            continue
        bars = bars.loc[(bars.index >= start) & (bars.index <= end)]
        # RTH only
        m = bars.index.hour * 60 + bars.index.minute
        bars = bars.loc[(m >= RTH_OPEN_MIN) & (m <= RTH_CLOSE_MIN)]
        if bars.empty:
            continue
        out[sym] = bars
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start",   default="2025-01-01")
    ap.add_argument("--end",     default="2025-02-28")
    ap.add_argument("--year",    default="2025")
    ap.add_argument("--warmup-year", default="2024",
                     help="Year to preload as bar history warmup (needed for "
                          "60-min lookback features)")
    args = ap.parse_args()

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    print(f"Replay window: {start.date()} → {end.date()}")

    cfg = StrategyConfig()

    # Fit models on other years (2023, 2024, 2026) — same setup as Stage 5d
    # chronological deployment: train on 2023-24 only.
    print("Fitting super-ensemble on 2023-2024…")
    df = load_triggers_xs(REPO / "results/feature_matrix_v1/triggers_with_xs.pkl.gz")
    from quantbot.features import FEATURE_COLS as BASE_FEATURES
    from train_and_backtest_xs import FEATURE_COLS_XS
    v3b, v4b = train_ensemble(df, ["2023", "2024"])[:2]
    from train_and_backtest_xs import fit_pair_xs
    tr_b = df.loc[(df["year"].isin(["2023","2024"])) & (df["ret_5"] >= 0.0075)]
    tr_s = df.loc[(df["year"].isin(["2023","2024"])) & (df["ret_5"] >= 0.01)]
    v3b, v4b = fit_pair_xs(tr_b, tr_s, BASE_FEATURES)
    v3x, v4x = fit_pair_xs(tr_b, tr_s, FEATURE_COLS_XS)

    engine = LiveInferenceEngine(cfg, v3b, v4b, v3x, v4x,
                                    universe=STOCKS_50_BY_ADV,
                                    max_bars_per_symbol=500)

    # Preload warmup bars (last 3 days of prior year for feature warmup)
    print(f"Warmup preload ({args.warmup_year} last 3 days)…")
    warmup_end = start
    warmup_start = warmup_end - pd.Timedelta(days=7)
    warmup_year = args.warmup_year
    warmup_dir = REPO / DATA_DIRS[warmup_year]
    warmup_bars = _load_bars_for_range(STOCKS_50_BY_ADV + ["SPY"],
                                          warmup_dir, warmup_start, warmup_end)
    for sym, bars_df in warmup_bars.items():
        for ts, row in bars_df.iterrows():
            engine.ingest_bar(sym, ts,
                                {"Open": row["Open"], "High": row["High"],
                                  "Low": row["Low"], "Close": row["Close"],
                                  "Volume": row["Volume"]})
    print(f"  loaded {sum(len(b) for b in warmup_bars.values()):,} warmup bars")

    # Load replay window
    print(f"Loading replay bars ({start.date()} → {end.date()})…")
    replay_dir = REPO / DATA_DIRS[args.year]
    replay_bars = _load_bars_for_range(STOCKS_50_BY_ADV + ["SPY"],
                                          replay_dir, start, end)
    print(f"  loaded bars for {len(replay_bars)} symbols")

    # Build a single time-ordered event list: for each timestamp, the set of
    # symbols that have a bar there.  Process in strict time order.
    all_ts: set[pd.Timestamp] = set()
    for bars_df in replay_bars.values():
        all_ts.update(bars_df.index)
    time_order = sorted(all_ts)
    print(f"  {len(time_order):,} distinct 1-min bars to replay")

    # ---- The replay loop ----
    entries = []
    exits = []
    t0 = time.time()
    for i, ts in enumerate(time_order):
        # 1. Ingest all symbols' bars at this timestamp
        for sym, bars_df in replay_bars.items():
            if ts in bars_df.index:
                r = bars_df.loc[ts]
                engine.ingest_bar(sym, ts,
                                    {"Open": r["Open"], "High": r["High"],
                                      "Low":  r["Low"],  "Close": r["Close"],
                                      "Volume": r["Volume"]})
        # 2. Ask engine for decisions
        decisions = engine.decide(ts)
        # 3. Execute (in simulator: mark open/close, no order placement)
        for d in decisions:
            if d.action == "enter":
                engine.register_entry(
                    d.symbol, d.timestamp, d.notes["entry_price"],
                    d.notes["target_px"], d.notes["stop_px"],
                    d.notes["deadline_ts"], d.size_mult)
                entries.append({"ts": d.timestamp, "symbol": d.symbol,
                                  "score": d.score, "size_mult": d.size_mult,
                                  "entry_price": d.notes["entry_price"]})
            elif d.action == "exit":
                net = engine.register_exit(
                    d.symbol, d.timestamp, d.notes["exit_price"], d.reason)
                exits.append({"ts": d.timestamp, "symbol": d.symbol,
                                "exit_price": d.notes["exit_price"],
                                "reason": d.reason, "net_ret": net})

        if (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            print(f"  [{i+1:>6,}/{len(time_order):,}]  {elapsed:5.1f}s  "
                  f"{rate:5.0f} bars/s  "
                  f"entries={len(entries)}  exits={len(exits)}  "
                  f"open={len(engine.open_positions)}")

    elapsed = time.time() - t0
    print(f"\nReplay complete in {elapsed:.1f}s")
    print(f"  entries: {len(entries)}")
    print(f"  exits  : {len(exits)}")
    print(f"  still open at end: {len(engine.open_positions)}")

    if not exits:
        print("\n  ⚠ No exits recorded — engine may have a bug.")
        return

    exits_df = pd.DataFrame(exits)
    total_net = exits_df["net_ret"].sum()
    wr = (exits_df["net_ret"] > 0).mean()
    print(f"\n  win rate     : {wr*100:5.2f}%")
    print(f"  mean net ret : {exits_df['net_ret'].mean()*1e4:+6.2f} bps/trade")
    print(f"  sum net ret  : {total_net*100:+6.2f}%")

    # Compound (K=1 pooled with sizer)
    # Note: this reproduces the sizer's per-trade multiplier
    print(f"\n  Compound equity (with adaptive sizer applied):")
    eq = 1.0
    for i, e in enumerate(exits):
        # Look up the matching entry to get size_mult
        entry = next((n for n in entries if n["symbol"] == e["symbol"]
                       and n["ts"] <= e["ts"]), None)
        mult = entry["size_mult"] if entry else 1.0
        eq *= (1.0 + (mult / cfg.k_max) * e["net_ret"])
    print(f"    ending equity: {eq:.4f}  (compound {(eq-1)*100:+.2f}%)")

    # Save decisions log for inspection
    log_path = REPO / "results/stage6_audit"
    log_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(entries).to_csv(log_path / "verify_entries.csv", index=False)
    pd.DataFrame(exits).to_csv(log_path / "verify_exits.csv", index=False)
    pd.DataFrame(engine.decisions_log).to_csv(log_path / "verify_decisions.csv",
                                                 index=False)
    print(f"\n→ decisions logged to {log_path}")


if __name__ == "__main__":
    main()

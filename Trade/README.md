# Trade — XS MA-area v2 strategy snapshot + paper-trade harness

Self-contained snapshot of the XS MA-area v2 strategy, plus a live
paper-trade runner that hooks into Alpaca.

## What's here

```
Trade/
  xs_ma_area.py                  Run + report (4-year backtest entry)
  run_xs_ma_area_v2.py           Backtest engine
  compare_xs_ma_area_v2.py       Report builder (equity, signal charts, symbols)
  run_dynamic_intraday.py        Universe loader + RTH slicer
  run_ytd_universe_scanner.py    CSV reader helpers (used by the loader)
  config_xs_ma_area_v2.yaml      All strategy / sweep / report knobs

  xs_ma_area_paper.py            *** Live paper-trade harness ***
  CRON.md                        How to schedule overnight start

  data/                          Symlinks to Baseline_Project/data/*
  logs/                          Paper-trade decision logs (per day)
  state/                         JSON state snapshot (held positions)
```

## One-time setup

```bash
# 1. Move this folder out of Baseline_Project/ to its parent
mv Baseline_Project/Trade ./Trade
cd Trade

# 2. (Optional, only if you want to re-run backtests) fix data symlinks
#    They were created assuming Trade/ would sit alongside Baseline_Project.
ls -la data/
# market_data_*  ->  ../../Baseline_Project/data/market_data_*
# This works if your layout is:  parent/Baseline_Project + parent/Trade

# 3. Install dependencies
pip install pandas numpy pyyaml matplotlib alpaca-py

# 4. Set Alpaca paper credentials
export ALPACA_API_KEY="<your paper key>"
export ALPACA_SECRET_KEY="<your paper secret>"
```

## Smoke test (no orders submitted)

```bash
python3 xs_ma_area_paper.py --config config_xs_ma_area_v2.yaml \
    --dry-run --once
```

Outside market hours this just logs `outside RTH/warmup window; idle`.
Inside market hours it fetches the day's bars so far and prints what it
would do.

## Backtest from the snapshot

```bash
python3 xs_ma_area.py --config config_xs_ma_area_v2.yaml \
    --out-dir results/local_backtest
```

(This requires the `data/` symlinks to resolve to the historical CSVs.
Skip this if you're only running paper trade.)

## Live paper trading

```bash
# Manual run (24/5 — sleeps when closed, exits at 16:00 ET)
python3 xs_ma_area_paper.py --config config_xs_ma_area_v2.yaml \
    --submit-orders --loop
```

For overnight scheduling so it auto-starts before market open, see
`CRON.md`.

## Important notes

- **Paper account only.** `xs_ma_area_paper.py` always sets `paper=True`
  on the Alpaca TradingClient.  Live money would require a code change.

- **No state reconciliation with Alpaca on startup.** If the harness
  crashes mid-session and restarts, it loads positions from
  `state/live_state.json`.  If that file is stale, you may double-buy.
  Always check `state/live_state.json` aligns with the actual broker
  account before letting it run unattended.

- **Fractional shares.** Position sizing uses `equity * slot_weight` to
  derive notional, then divides by price — fractional qty is fine on
  Alpaca paper.

- **Market data feed.** Default is the `iex` feed (free).  Last-trade
  prints lag SIP by ~15 min, which doesn't matter for the 1-min-bar
  strategy but is worth knowing.

- **EOD flatten.** Hard-coded at the `exit_minute_of_day` setting in
  config (default 15:55 ET).  All open positions are sold at that time
  regardless of P&L.

- **The strategy is volatility-regime sensitive.** See
  `../Baseline_Project/results/results_xs_ma_area_v2/REGIME_ANALYSIS.md`
  — it works best in high-intraday-range regimes (most of 2025/26),
  modestly negative in low-range regimes (2023/24).  Don't anchor
  forward expectations on the 2025/26 backtest alone.

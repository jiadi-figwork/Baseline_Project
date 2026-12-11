"""run_scanner_backtest.py — Single-day cross-sectional momentum scanner backtest.

Every `scan_interval_bars` bars (default 5), re-ranks the universe by
ma_gap_cumsum and switches the active trading symbol to the winner.
Buy/sell signals come from the same accumulated-gap strategy used in
run_backtest.py, so there is no strategy change — only the target symbol
can change.

How it works
------------
1.  Pre-load + prepare signals for every symbol in the universe.
2.  Walk every 1-min bar in the execution window chronologically.
3.  At each scan bar, rank all symbols; switch to the top scorer if it
    differs from the current symbol (and close any open position first).
4.  Within the active symbol, honour buy_signal / sell_signal exactly as
    the single-symbol backtest does (plus optional stop-loss / take-profit).
5.  Save outputs: equity curve, trade log, summary JSON, two charts.

Usage
-----
    python run_scanner_backtest.py --config config.yaml --date 2026-04-10

    # Custom universe and scan cadence
    python run_scanner_backtest.py --config config.yaml --date 2026-04-10 \\
        --symbols AAPL MSFT NVDA AMZN META TSLA JPM V \\
        --scan-interval 5

    # Require a minimum momentum score before entering
    python run_scanner_backtest.py --config config.yaml --date 2026-04-10 \\
        --min-score 0.001

Output layout
-------------
    results_scanner/<date>/
        scanner_summary.json          overall P&L, switches, win rate …
        scanner_trades.csv            every BUY / SELL with active symbol
        scanner_equity_curve.csv      bar-by-bar equity + active symbol
        scanner_equity.png            equity curve + active-symbol timeline
        scanner_score_heatmap.png     momentum scores across symbols over the day
        scanner_rankings.csv          score snapshot at every scan point
        <SYMBOL>/                     one folder per symbol actually traded
            backtest_summary.json     standalone return, Sharpe, drawdown …
            trades.csv                every BUY / SELL with reason
            equity_curve.csv          bar-by-bar equity
            equity_curve.png          equity chart
            market_data_with_trades.png  price + MA lines + trade markers
            market_data.csv           raw OHLCV for the session
            signal_data.csv           all indicator columns
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import pandas as pd

from src.quantbot.backtest import _max_drawdown, _annualization_factor, run_backtest, BacktestResult
from src.quantbot.config import load_config
# NOTE: `download_ohlcv` is imported lazily inside `_load_universe` to avoid
# pulling in yfinance/alpaca-py at module import time.  That keeps the scanner
# simulation + reporting helpers (reused by run_ytd_universe_scanner.py)
# importable in environments that only need the CSV path.
from src.quantbot.date_utils import (
    compute_history_start,
    filter_execution_window,
    resolve_backtest_dates,
)
from src.quantbot.reporting import save_backtest_outputs
from src.quantbot.scanner import rank_universe, select_symbol, snapshot
from src.quantbot.strategy import prepare_signals


# ---------------------------------------------------------------------------
# Default universe — top liquid S&P 500 names (fast for 1-min data)
# ---------------------------------------------------------------------------
DEFAULT_UNIVERSE: list[str] = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META",
    "GOOGL", "TSLA", "JPM", "V",    "UNH",
    "XOM",  "LLY",  "AVGO","MA",   "JNJ",
    "PG",   "HD",   "COST","ABBV", "BAC",
    "WMT",  "MRK",  "CRM", "ORCL", "NFLX",
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_universe(
    symbols: list[str],
    execution_start: pd.Timestamp,
    execution_end: pd.Timestamp,
    strategy_cfg: dict[str, Any],
    bt_cfg: dict[str, Any],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Download + prepare signals for every symbol.

    Returns:
        universe_signals     — {symbol: execution-window signal DataFrame}
        universe_market_data — {symbol: execution-window raw OHLCV DataFrame}

    Failed symbols are skipped with a warning.
    """
    from src.quantbot.data import download_ohlcv  # lazy — needs yfinance/alpaca-py

    interval = str(bt_cfg.get("interval", "1Min"))
    provider = str(bt_cfg.get("provider", "yfinance"))
    history_start = compute_history_start(execution_start, strategy_cfg, interval=interval)

    universe_signals: dict[str, pd.DataFrame] = {}
    universe_market_data: dict[str, pd.DataFrame] = {}
    total = len(symbols)

    print(f"\nLoading universe data ({total} symbols) …")
    for i, symbol in enumerate(symbols, start=1):
        try:
            raw = download_ohlcv(
                symbol,
                history_start.isoformat(),
                execution_end.isoformat(),
                interval=interval,
                provider=provider,
                provider_kwargs=bt_cfg,
            )
            signals = prepare_signals(raw, strategy_cfg)
            # Keep only the execution window (signals computed on full history for warmup)
            exec_signals = filter_execution_window(signals, execution_start, execution_end)
            exec_market  = filter_execution_window(raw,     execution_start, execution_end)
            if exec_signals.empty:
                print(f"  [{i:2d}/{total}] {symbol:<6s}  — no execution-window bars, skipping")
                continue
            universe_signals[symbol]     = exec_signals
            universe_market_data[symbol] = exec_market
            print(f"  [{i:2d}/{total}] {symbol:<6s}  {len(exec_signals)} bars loaded")
        except Exception as exc:
            print(f"  [{i:2d}/{total}] {symbol:<6s}  ERROR: {exc}")

    return universe_signals, universe_market_data


# ---------------------------------------------------------------------------
# Bar-by-bar scanner simulation
# ---------------------------------------------------------------------------

def _run_scanner_sim(
    universe_signals: dict[str, pd.DataFrame],
    initial_cash: float,
    position_size_pct: float,
    commission_pct: float,
    stop_loss_pct: float,
    take_profit_pct: float,
    scan_interval_bars: int,
    min_score: float,
    open_buffer_bars: int = 15,
    min_hold_bars: int = 10,
    allow_mid_position_switch: bool = False,
    entry_cutoff_bars: int | None = None,
    profit_giveback_pct: float = 0.0,
    giveback_min_hold_bars: int = 0,
    daily_stop_pct: float = 0.0,
    max_consecutive_losses: int = 0,
    max_per_symbol_losses: int = 0,
    score_column: str = "ma_gap_cumsum",
    atr_stop_mult: float = 0.0,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Walk every bar chronologically, applying scanner + strategy logic.

    Args:
        open_buffer_bars:          Number of bars after open to skip entries.
                                   Opening volatility creates false crossovers.
                                   15 = skip 9:30–9:44.
        min_hold_bars:             Minimum bars held before signal_exit can fire.
                                   Stop-loss always overrides.
        giveback_min_hold_bars:    Minimum bars held before profit_giveback can
                                   fire.  Protects young trades that briefly
                                   poke above entry then whipsaw — the scanner
                                   needs time to let a real trend develop
                                   before the giveback rule locks in.
                                   0 = giveback can fire on any bar (legacy).
                                   Stop-loss still overrides.
        daily_stop_pct:            Daily loss circuit breaker. When session
                                   equity falls below initial_cash * (1 -
                                   daily_stop_pct), close any open position
                                   and block all further entries until the
                                   session ends.  Targets choppy-day
                                   whipsaws where multiple losing trades
                                   stack on one symbol.  0 = disabled.
        max_consecutive_losses:    After N back-to-back losing round trips in
                                   one session, block further entries for the
                                   rest of the day (does NOT force-close the
                                   current position if any).  Targets the
                                   "scanner keeps picking the same chopping
                                   symbol" failure mode without cutting off
                                   intraday recoveries.  0 = disabled.
        max_per_symbol_losses:     After N losing round trips on a SPECIFIC
                                   symbol in one session, block that symbol
                                   only for the rest of the day.  Other
                                   symbols remain eligible, so the scanner can
                                   rotate to a working symbol while avoiding
                                   the whipsaw culprit.  Unlike
                                   max_consecutive_losses this tracks per
                                   symbol and does not reset on wins from
                                   other symbols.  0 = disabled.
        entry_cutoff_bars:         Hard cutoff (bars from open) after which NO new
                                   entries fire — existing positions are still
                                   managed normally (stop-loss / signal_exit /
                                   forced_end).  None or 0 = no cutoff.
                                   Example: 150 = block entries after 12:00
                                   (since bar 0 is 9:30 and bars are 1 min).
                                   Motivation: afternoon entries were net-negative
                                   across the April 2026 baseline; morning-only
                                   entries captured the edge.
        allow_mid_position_switch: If False (default), the scanner NEVER forces
                                   a close while a position is open.  The scanner
                                   still re-ranks every scan_interval_bars to pick
                                   the next entry target, but an existing position
                                   can only be closed by signal_exit, stop_loss,
                                   take_profit, or forced_end.  This preserves the
                                   full momentum run instead of rotating mid-trade.
                                   Set True to restore the old switching behaviour.

    Returns:
        trades         — list of trade dicts (BUY/SELL records)
        equity_rows    — bar-by-bar equity snapshots
        ranking_rows   — score snapshots at each scan point
    """
    # Build a unified chronological timeline across all symbols
    all_timestamps: pd.DatetimeIndex = pd.DatetimeIndex(
        sorted({ts for df in universe_signals.values() for ts in df.index})
    )

    cash = float(initial_cash)
    shares = 0
    entry_price: float | None = None
    peak_since_entry: float | None = None
    active_symbol: str | None = None
    entry_bar_idx: int | None = None   # tracks when we entered for min_hold
    dynamic_stop_price: float | None = None  # ATR-adaptive stop set at entry
    last_valid_close: dict[str, float] = {}  # last seen close per symbol (nan guard)

    trades: list[dict] = []
    equity_rows: list[dict] = []
    ranking_rows: list[dict] = []

    def _bars_held(current_idx: int) -> int:
        return (current_idx - entry_bar_idx) if entry_bar_idx is not None else 0

    def _close_position(ts: pd.Timestamp, price: float, reason: str) -> None:
        nonlocal cash, shares, entry_price, peak_since_entry, entry_bar_idx
        nonlocal dynamic_stop_price
        nonlocal _consec_losses, _consec_losses_block_tripped
        nonlocal _symbol_losses, _blocked_symbols
        # Compute round-trip PnL before mutating state so we can classify
        # the trade as a win or loss for the consecutive-loss tracker.
        gross = shares * price
        fee = gross * commission_pct
        trade_pnl = 0.0
        if entry_price is not None and shares > 0:
            # Approximate entry fee from share × entry_price × commission_pct
            entry_fee = shares * entry_price * commission_pct
            trade_pnl = (price - entry_price) * shares - entry_fee - fee
        cash += gross - fee
        trades.append({
            "date": ts, "symbol": active_symbol, "side": "SELL",
            "price": price, "shares": shares,
            "gross_value": gross, "fee": fee, "reason": reason,
        })
        # Update consecutive-loss counter (only for real closes, not forced_end)
        if _consec_loss_enabled and reason != "forced_end":
            if trade_pnl < 0:
                _consec_losses += 1
                if _consec_losses >= max_consecutive_losses:
                    _consec_losses_block_tripped = True
            else:
                _consec_losses = 0  # any non-loss resets
        # Update per-symbol loss counter.  Unlike the session-wide counter
        # this is monotonic (wins on this symbol don't reset it) and only
        # affects entries for this one symbol.
        if _per_symbol_loss_enabled and reason != "forced_end" and active_symbol is not None:
            if trade_pnl < 0:
                _symbol_losses[active_symbol] = _symbol_losses.get(active_symbol, 0) + 1
                if _symbol_losses[active_symbol] >= max_per_symbol_losses:
                    _blocked_symbols.add(active_symbol)
        shares = 0
        entry_price = None
        peak_since_entry = None
        entry_bar_idx = None
        dynamic_stop_price = None

    def _open_position(ts: pd.Timestamp, price: float, current_idx: int) -> None:
        nonlocal cash, shares, entry_price, peak_since_entry, entry_bar_idx
        nonlocal dynamic_stop_price
        budget = cash * position_size_pct
        candidate = math.floor(budget / (price * (1 + commission_pct)))
        if candidate <= 0:
            return
        gross = candidate * price
        fee = gross * commission_pct
        cash -= gross + fee
        shares = candidate
        entry_price = price
        peak_since_entry = price
        entry_bar_idx = current_idx
        # ATR-adaptive stop: if enabled and atr_pct is available at the
        # entry bar, size the stop at entry * (1 - atr_pct * atr_stop_mult).
        # Fall back to the fixed stop_loss_pct when ATR isn't present.
        dynamic_stop_price = None
        if atr_stop_mult > 0 and active_symbol is not None:
            try:
                entry_row = universe_signals[active_symbol].loc[ts]
                atr_pct_at_entry = float(entry_row.get("atr_pct", 0.0) or 0.0)
                if atr_pct_at_entry > 0:
                    dynamic_stop_price = price * (1.0 - atr_pct_at_entry * atr_stop_mult)
            except Exception:
                dynamic_stop_price = None
        trades.append({
            "date": ts, "symbol": active_symbol, "side": "BUY",
            "price": price, "shares": shares,
            "gross_value": gross, "fee": fee, "reason": "signal_entry",
        })

    # Normalize cutoff: treat 0 or negative as "no cutoff"
    _cutoff_enabled = entry_cutoff_bars is not None and entry_cutoff_bars > 0

    # Daily-stop circuit breaker state.  Once tripped it stays tripped for the
    # remainder of the session — no re-entry attempts until tomorrow.
    _daily_stop_enabled = daily_stop_pct > 0.0
    _daily_stop_floor = initial_cash * (1.0 - daily_stop_pct) if _daily_stop_enabled else 0.0
    _daily_stop_tripped = False

    # Consecutive-loss entry block.  Counts back-to-back losing round trips
    # in THIS session; resets on any win.  Once _consec_losses_block_tripped
    # is True, no further entries fire for the rest of the session.
    _consec_loss_enabled = max_consecutive_losses > 0
    _consec_losses = 0
    _consec_losses_block_tripped = False

    # Per-symbol loss block.  Tracks total losing round trips for each
    # symbol within this session; once a symbol hits max_per_symbol_losses
    # it joins _blocked_symbols and no further entries on that symbol
    # fire for the rest of the day.  Other symbols stay eligible.
    _per_symbol_loss_enabled = max_per_symbol_losses > 0
    _symbol_losses: dict[str, int] = {}
    _blocked_symbols: set[str] = set()

    for bar_idx, timestamp in enumerate(all_timestamps):

        in_open_buffer = bar_idx < open_buffer_bars
        past_entry_cutoff = _cutoff_enabled and bar_idx >= entry_cutoff_bars

        # ------------------------------------------------------------------
        # Scanner: re-rank and possibly switch the active symbol
        # ------------------------------------------------------------------
        if bar_idx % scan_interval_bars == 0:
            best, best_score = select_symbol(universe_signals, timestamp, min_score, score_column)
            ranking_snap = snapshot(universe_signals, timestamp, score_column)
            # Per-symbol loss block: if the top pick is blocked, walk down
            # the ranking to the first non-blocked symbol above min_score.
            # The scanner keeps finding replacements until the universe is
            # exhausted.  Skipping only affects the active_symbol target —
            # held positions on a blocked symbol continue to be managed
            # normally (exits still fire).
            if _per_symbol_loss_enabled and best is not None and best in _blocked_symbols:
                best, best_score = None, 0.0
                for _, rank_row in ranking_snap.iterrows():
                    cand = rank_row["symbol"]
                    cand_score = float(rank_row["score"])
                    if cand in _blocked_symbols or cand_score < min_score:
                        continue
                    best, best_score = cand, cand_score
                    break
            for _, rank_row in ranking_snap.iterrows():
                ranking_rows.append({
                    "scan_timestamp": timestamp,
                    "symbol": rank_row["symbol"],
                    "score": rank_row["score"],
                    "selected": rank_row["symbol"] == best,
                })

            if best != active_symbol:
                # --- Mid-position switch (optional, off by default) ---
                # When allow_mid_position_switch is True we close the current
                # position and rotate to the better-scoring symbol immediately.
                # The data showed this destroys the edge: every scanner_switch
                # exit was net-negative while every signal_exit was profitable.
                if allow_mid_position_switch:
                    held_long_enough = shares == 0 or _bars_held(bar_idx) >= min_hold_bars
                    if shares > 0 and active_symbol is not None and held_long_enough:
                        if timestamp in universe_signals[active_symbol].index:
                            old_close = float(universe_signals[active_symbol].loc[timestamp, "Close"])
                        else:
                            old_close = float(entry_price)
                        _close_position(timestamp, old_close, "scanner_switch")

                # Only update the target symbol when flat (always respected)
                if shares == 0:
                    prev = active_symbol
                    active_symbol = best
                    if active_symbol is not None:
                        print(
                            f"  [{timestamp}] Scanner → {active_symbol:<6s}  "
                            f"score={best_score:.5f}"
                            + (f"  (was {prev})" if prev else "")
                        )

                        # Regime entry on switch — but not during opening buffer
                        # or after the entry cutoff (morning-only trading window),
                        # never after the daily-stop circuit breaker trips,
                        # and never after the consecutive-loss circuit breaker trips.
                        if (
                            not in_open_buffer
                            and not past_entry_cutoff
                            and not _daily_stop_tripped
                            and not _consec_losses_block_tripped
                            and active_symbol not in _blocked_symbols
                            and best_score > 0
                            and timestamp in universe_signals[active_symbol].index
                        ):
                            row_now = universe_signals[active_symbol].loc[timestamp]
                            if not bool(row_now.get("sell_signal", False)):
                                _open_position(timestamp, float(row_now["Close"]), bar_idx)

        # ------------------------------------------------------------------
        # If no symbol selected (or timestamp missing from symbol data),
        # use the last known close as a price fallback so equity is never nan.
        # ------------------------------------------------------------------
        if active_symbol is None or timestamp not in universe_signals[active_symbol].index:
            fallback_close = last_valid_close.get(active_symbol) if active_symbol else None
            equity_rows.append({
                "date": timestamp, "active_symbol": active_symbol or "",
                "close": fallback_close if fallback_close is not None else float("nan"),
                "cash": cash,
                "shares": shares,
                "equity": cash + (shares * fallback_close if shares and fallback_close is not None else 0),
            })
            continue

        row = universe_signals[active_symbol].loc[timestamp]
        close = float(row["Close"])
        last_valid_close[active_symbol] = close   # keep nan-safe fallback fresh
        buy_signal = bool(row["buy_signal"])
        sell_signal = bool(row["sell_signal"])

        # Update peak for drawdown tracking
        if shares > 0 and peak_since_entry is not None:
            peak_since_entry = max(peak_since_entry, close)

        # ------------------------------------------------------------------
        # Exit checks
        # ------------------------------------------------------------------
        if shares > 0 and entry_price is not None:
            exit_reason: str | None = None
            held_long_enough = _bars_held(bar_idx) >= min_hold_bars

            # Stop-loss always fires regardless of hold time.  If an
            # ATR-adaptive stop was set at entry it takes precedence;
            # otherwise fall back to the fixed stop_loss_pct.
            if dynamic_stop_price is not None and close <= dynamic_stop_price:
                exit_reason = "stop_loss"
            elif dynamic_stop_price is None and stop_loss_pct > 0 and close <= entry_price * (1 - stop_loss_pct):
                exit_reason = "stop_loss"
            elif take_profit_pct > 0 and close >= entry_price * (1 + take_profit_pct):
                exit_reason = "take_profit"
            # Profit giveback: once the trade has been green, cap how much
            # of that unrealised gain we're willing to return before exiting.
            # Gated by giveback_min_hold_bars — we don't want to lock in a
            # small wiggle in the first few minutes when the MA-crossover
            # signal hasn't had time to prove itself.  Stop-loss above still
            # overrides regardless of hold time.
            elif (
                profit_giveback_pct > 0.0
                and peak_since_entry is not None
                and peak_since_entry > entry_price
                and _bars_held(bar_idx) >= giveback_min_hold_bars
                and (peak_since_entry - close) / (peak_since_entry - entry_price) >= profit_giveback_pct
            ):
                exit_reason = "profit_giveback"
            elif sell_signal and held_long_enough:
                exit_reason = "signal_exit"

            if exit_reason:
                _close_position(timestamp, close, exit_reason)

        # ------------------------------------------------------------------
        # Daily-stop circuit breaker: once session equity dips below the
        # floor, close any open position and block further entries for the
        # rest of the session.  Checked AFTER the exit block (so we can
        # use any just-closed cash) and BEFORE the entry block.
        # ------------------------------------------------------------------
        if _daily_stop_enabled and not _daily_stop_tripped:
            current_equity = cash + shares * close
            if current_equity <= _daily_stop_floor:
                if shares > 0:
                    _close_position(timestamp, close, "daily_stop")
                _daily_stop_tripped = True

        # ------------------------------------------------------------------
        # Entry check — blocked during opening buffer, after entry cutoff,
        # or after EITHER circuit breaker has tripped.
        # ------------------------------------------------------------------
        if (
            shares == 0 and buy_signal
            and not in_open_buffer
            and not past_entry_cutoff
            and not _daily_stop_tripped
            and not _consec_losses_block_tripped
            and active_symbol not in _blocked_symbols
        ):
            _open_position(timestamp, close, bar_idx)

        # ------------------------------------------------------------------
        # Equity snapshot
        # ------------------------------------------------------------------
        equity_rows.append({
            "date": timestamp, "active_symbol": active_symbol,
            "close": close, "cash": cash,
            "shares": shares, "equity": cash + shares * close,
        })

    # ------------------------------------------------------------------
    # Force-close any open position at end of session
    # ------------------------------------------------------------------
    if shares > 0 and equity_rows:
        last_ts = equity_rows[-1]["date"]
        # Prefer the last real close we recorded; fall back to equity_rows only
        # if we have nothing better (avoids nan when last bar was a missing-data row).
        last_close = (
            last_valid_close.get(active_symbol)
            if active_symbol and active_symbol in last_valid_close
            else equity_rows[-1]["close"]
        )
        _close_position(last_ts, last_close, "forced_end")
        equity_rows[-1].update({
            "cash": cash, "shares": 0, "equity": cash,
        })

    return trades, equity_rows, ranking_rows


# ---------------------------------------------------------------------------
# Summary stats (mirrors backtest.py logic)
# ---------------------------------------------------------------------------

def _compute_summary(
    trades: list[dict],
    equity_rows: list[dict],
    initial_cash: float,
    num_switches: int,
) -> dict[str, Any]:
    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_rows)

    final_equity = float(equity_df["equity"].iloc[-1]) if not equity_df.empty else initial_cash
    total_return = (final_equity / initial_cash) - 1.0

    returns_series = equity_df["equity"].pct_change().dropna() if not equity_df.empty else pd.Series(dtype=float)
    sharpe = 0.0
    if not returns_series.empty and returns_series.std() > 0:
        ann_factor = _annualization_factor(pd.Index(equity_df["date"]))
        sharpe = float((returns_series.mean() / returns_series.std()) * ann_factor)

    max_dd = _max_drawdown(equity_df["equity"]) if not equity_df.empty else 0.0

    if trades_df.empty:
        return {
            "initial_cash": round(initial_cash, 2),
            "final_equity": round(final_equity, 2),
            "total_return_pct": round(total_return * 100, 2),
            "max_drawdown_pct": round(max_dd * 100, 2),
            "annualized_sharpe": round(sharpe, 3),
            "num_trades": 0,
            "round_trips": 0,
            "win_rate_pct": 0.0,
            "avg_round_trip_pnl": 0.0,
            "num_symbol_switches": num_switches,
        }

    buys = trades_df[trades_df["side"] == "BUY"].reset_index(drop=True)
    sells = trades_df[trades_df["side"] == "SELL"].reset_index(drop=True)
    trips = min(len(buys), len(sells))

    pnls, wins = [], 0
    for i in range(trips):
        br, sr = buys.iloc[i], sells.iloc[i]
        pnl = (sr["price"] - br["price"]) * br["shares"] - br["fee"] - sr["fee"]
        pnls.append(float(pnl))
        if pnl > 0:
            wins += 1

    # Symbols traded
    symbols_traded = sorted(trades_df["symbol"].dropna().unique().tolist())

    return {
        "initial_cash": round(initial_cash, 2),
        "final_equity": round(final_equity, 2),
        "total_return_pct": round(total_return * 100, 2),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "annualized_sharpe": round(sharpe, 3),
        "num_trades": int(len(trades_df)),
        "round_trips": int(trips),
        "win_rate_pct": round((wins / trips) * 100, 2) if trips else 0.0,
        "avg_round_trip_pnl": round(sum(pnls) / len(pnls), 2) if pnls else 0.0,
        "num_symbol_switches": int(num_switches),
        "symbols_traded": symbols_traded,
    }


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

SYMBOL_COLORS = [
    "#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6",
    "#1abc9c", "#e67e22", "#34495e", "#e91e63", "#00bcd4",
    "#ff5722", "#607d8b", "#8bc34a", "#ff9800", "#673ab7",
]


def _plot_scanner_results(
    equity_rows: list[dict],
    trades: list[dict],
    date_label: str,
    out_path: Path,
) -> None:
    """Two-panel chart: (1) equity curve, (2) active symbol over time."""
    if not equity_rows:
        return

    eq_df = pd.DataFrame(equity_rows)
    eq_df["date"] = pd.to_datetime(eq_df["date"])
    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(columns=["date", "side", "price", "symbol"])

    # Assign a color per symbol
    symbols = sorted(eq_df["active_symbol"].dropna().unique())
    color_map = {sym: SYMBOL_COLORS[i % len(SYMBOL_COLORS)] for i, sym in enumerate(symbols)}

    fig, (ax_eq, ax_sym) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    # --- Equity curve ---
    ax_eq.plot(eq_df["date"], eq_df["equity"], color="#2c3e50", linewidth=1.2, label="Equity")
    ax_eq.axhline(eq_df["equity"].iloc[0], color="grey", linewidth=0.8, linestyle="--", alpha=0.6)

    # Mark buy/sell executions
    if not trades_df.empty:
        buys = trades_df[trades_df["side"] == "BUY"]
        sells = trades_df[trades_df["side"] == "SELL"]
        if not buys.empty:
            buy_eq = eq_df.set_index("date")["equity"].reindex(pd.to_datetime(buys["date"]))
            ax_eq.scatter(pd.to_datetime(buys["date"]), buy_eq, marker="^", s=80,
                          color="#27ae60", zorder=5, label="BUY", alpha=0.85)
        if not sells.empty:
            sell_eq = eq_df.set_index("date")["equity"].reindex(pd.to_datetime(sells["date"]))
            ax_eq.scatter(pd.to_datetime(sells["date"]), sell_eq, marker="v", s=80,
                          color="#c0392b", zorder=5, label="SELL", alpha=0.85)

    ax_eq.set_ylabel("Equity ($)")
    ax_eq.set_title(f"Scanner Backtest — {date_label}")
    ax_eq.legend(loc="upper left", fontsize=8)
    ax_eq.grid(True, alpha=0.25)

    # --- Active symbol timeline (colored bands) ---
    prev_sym = None
    prev_ts = None
    for _, row in eq_df.iterrows():
        sym = row["active_symbol"]
        ts = row["date"]
        if prev_sym is not None and sym != prev_sym:
            color = color_map.get(prev_sym, "#888888")
            ax_sym.axvspan(prev_ts, ts, alpha=0.5, color=color, label=prev_sym)
            prev_sym = sym
            prev_ts = ts
        elif prev_sym is None:
            prev_sym = sym
            prev_ts = ts

    if prev_sym is not None and prev_ts is not None:
        color = color_map.get(prev_sym, "#888888")
        ax_sym.axvspan(prev_ts, eq_df["date"].iloc[-1], alpha=0.5, color=color, label=prev_sym)

    # Deduplicate legend entries
    handles, labels = ax_sym.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax_sym.legend(by_label.values(), by_label.keys(), loc="upper left", fontsize=7, ncol=3)
    ax_sym.set_ylabel("Active Symbol")
    ax_sym.set_yticks([])
    ax_sym.set_xlabel("Time")
    ax_sym.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_score_heatmap(
    ranking_rows: list[dict],
    date_label: str,
    out_path: Path,
) -> None:
    """Heatmap of momentum scores at each scan point, one row per symbol."""
    if not ranking_rows:
        return

    rank_df = pd.DataFrame(ranking_rows)
    rank_df["scan_timestamp"] = pd.to_datetime(rank_df["scan_timestamp"])
    pivot = rank_df.pivot_table(index="symbol", columns="scan_timestamp", values="score", aggfunc="first")

    if pivot.empty:
        return

    fig, ax = plt.subplots(figsize=(14, max(4, len(pivot) * 0.5 + 1)))
    data = pivot.values
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn", interpolation="nearest")

    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)

    # Show only a subset of x-tick labels to avoid crowding
    col_count = len(pivot.columns)
    step = max(1, col_count // 12)
    ax.set_xticks(range(0, col_count, step))
    ax.set_xticklabels(
        [str(pivot.columns[i].strftime("%H:%M")) for i in range(0, col_count, step)],
        rotation=45, ha="right", fontsize=7,
    )

    plt.colorbar(im, ax=ax, label="ma_gap_cumsum score")
    ax.set_title(f"Momentum Score Heatmap — {date_label}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-symbol reports using actual scanner executions
# ---------------------------------------------------------------------------

def _build_symbol_result(
    symbol: str,
    scanner_trades: list[dict],
    exec_signals: pd.DataFrame,
    initial_cash: float,
) -> BacktestResult:
    """Reconstruct a BacktestResult for one symbol using the scanner's actual
    entry/exit timestamps and prices.

    The equity curve is computed bar-by-bar through the symbol's execution
    window, applying each scanner trade exactly as it happened — so the chart
    markers and P&L reflect real scanner decisions, not a hypothetical replay.
    """
    # Scanner trades for this symbol only, sorted chronologically
    sym_trades = sorted(
        [t for t in scanner_trades if t.get("symbol") == symbol],
        key=lambda t: t["date"],
    )

    # Index trades by timestamp for O(1) lookup during the bar walk
    buys_at:  dict[pd.Timestamp, dict] = {}
    sells_at: dict[pd.Timestamp, dict] = {}
    for t in sym_trades:
        ts = pd.Timestamp(t["date"])
        if t["side"] == "BUY":
            buys_at[ts] = t
        else:
            sells_at[ts] = t

    # Walk every bar of the symbol's execution window
    cash   = float(initial_cash)
    shares = 0
    equity_rows: list[dict] = []

    for ts, row in exec_signals.iterrows():
        close = float(row["Close"])

        # Apply sell first (avoid selling after buying on the same bar)
        if ts in sells_at and shares > 0:
            t = sells_at[ts]
            cash  += t["shares"] * t["price"] - t["fee"]
            shares = 0

        if ts in buys_at and shares == 0:
            t = buys_at[ts]
            cash  -= t["shares"] * t["price"] + t["fee"]
            shares = t["shares"]

        equity_rows.append({
            "date": ts, "close": close, "cash": cash,
            "shares": shares, "equity": cash + shares * close,
        })

    # Force-close at end of session if still holding
    if shares > 0 and equity_rows:
        last = equity_rows[-1]
        gross = shares * last["close"]
        cash += gross  # no extra fee — already accounted for in scanner sim
        shares = 0
        equity_rows[-1].update({"cash": cash, "shares": 0, "equity": cash})
        sym_trades.append({
            "date": equity_rows[-1]["date"], "symbol": symbol,
            "side": "SELL", "price": last["close"],
            "shares": last["shares"], "gross_value": gross,
            "fee": 0.0, "reason": "forced_end",
        })

    equity_df  = pd.DataFrame(equity_rows)
    trades_df  = pd.DataFrame(sym_trades)

    # Drop the symbol column — not part of standard BacktestResult schema
    if "symbol" in trades_df.columns:
        trades_df = trades_df.drop(columns=["symbol"])

    # Align trades_df columns to match standard format
    standard_cols = ["date", "side", "price", "shares", "gross_value", "fee", "reason"]
    for col in standard_cols:
        if col not in trades_df.columns:
            trades_df[col] = None
    trades_df = trades_df[standard_cols]

    # Summary stats
    final_equity = float(equity_df["equity"].iloc[-1]) if not equity_df.empty else initial_cash
    total_return = (final_equity / initial_cash) - 1.0

    returns_s = equity_df["equity"].pct_change().dropna()
    sharpe = 0.0
    if not returns_s.empty and returns_s.std() > 0:
        ann = _annualization_factor(pd.Index(equity_df["date"]))
        sharpe = float((returns_s.mean() / returns_s.std()) * ann)

    buys  = trades_df[trades_df["side"] == "BUY"].reset_index(drop=True)
    sells = trades_df[trades_df["side"] == "SELL"].reset_index(drop=True)
    trips = min(len(buys), len(sells))
    pnls, wins = [], 0
    for j in range(trips):
        br, sr = buys.iloc[j], sells.iloc[j]
        pnl = (float(sr["price"]) - float(br["price"])) * float(br["shares"]) \
              - float(br["fee"]) - float(sr["fee"])
        pnls.append(pnl)
        if pnl > 0:
            wins += 1

    exit_counts: dict[str, int] = {}
    for reason in ["stop_loss", "take_profit", "profit_giveback", "peak_drawdown",
                   "signal_exit", "scanner_switch", "forced_end"]:
        exit_counts[f"exits_{reason}"] = int((trades_df["reason"] == reason).sum())

    summary: dict[str, Any] = {
        "initial_cash":        round(initial_cash, 2),
        "final_equity":        round(final_equity, 2),
        "total_return_pct":    round(total_return * 100, 2),
        "max_drawdown_pct":    round(_max_drawdown(equity_df["equity"]) * 100, 2),
        "annualized_sharpe":   round(sharpe, 3),
        "num_trade_records":   int(len(trades_df)),
        "round_trips":         int(trips),
        "win_rate_pct":        round((wins / trips) * 100, 2) if trips else 0.0,
        "avg_round_trip_pnl":  round(sum(pnls) / len(pnls), 2) if pnls else 0.0,
        **exit_counts,
    }

    return BacktestResult(summary=summary, trades=trades_df, equity_curve=equity_df)


def _save_per_symbol_reports(
    symbols_traded: list[str],
    universe_signals: dict[str, pd.DataFrame],
    universe_market_data: dict[str, pd.DataFrame],
    scanner_trades: list[dict],
    initial_cash: float,
    bt_cfg: dict[str, Any],
    strat_cfg: dict[str, Any],
    out_dir: Path,
    date_label: str,
) -> None:
    """For every symbol the scanner actually traded, save a full
    run_backtest.py-style output bundle to out_dir/<SYMBOL>/.

    Buy/sell markers on the chart reflect the scanner's actual entry and
    exit timestamps — not a hypothetical single-symbol replay.

    Each sub-folder contains:
        backtest_summary.json       — return, Sharpe, drawdown, win rate …
        trades.csv                  — scanner BUY / SELL records for this symbol
        equity_curve.csv            — bar-by-bar equity
        equity_curve.png            — equity chart
        market_data_with_trades.png — price + MA lines + actual trade markers
        market_data.csv             — raw OHLCV for the session
        signal_data.csv             — all indicator columns (short MA, long MA …)
    """
    if not symbols_traded:
        return

    total = len(symbols_traded)
    print(f"\nGenerating per-symbol reports ({total} symbols) …")

    for i, symbol in enumerate(symbols_traded, start=1):
        if symbol not in universe_signals:
            print(f"  [{i:2d}/{total}] {symbol:<6s}  — no signal data, skipping")
            continue

        sym_dir = out_dir / symbol
        sym_dir.mkdir(parents=True, exist_ok=True)

        exec_signals = universe_signals[symbol]
        exec_market  = universe_market_data.get(symbol, pd.DataFrame())

        try:
            result = _build_symbol_result(
                symbol=symbol,
                scanner_trades=scanner_trades,
                exec_signals=exec_signals,
                initial_cash=initial_cash,
            )

            save_backtest_outputs(
                result,
                sym_dir,
                market_data=exec_market,
                signal_data=exec_signals,
                symbol=symbol,
                run_metadata={
                    "symbol":   symbol,
                    "date":     date_label,
                    "source":   "scanner_actual_executions",
                    "provider": str(bt_cfg.get("provider", "yfinance")),
                    "interval": str(bt_cfg.get("interval", "1Min")),
                    "strategy": strat_cfg,
                },
            )

            ret   = result.summary.get("total_return_pct", 0.0)
            trips = result.summary.get("round_trips", 0)
            win   = result.summary.get("win_rate_pct", 0.0)
            print(f"  [{i:2d}/{total}] {symbol:<6s}  {ret:+.2f}%  {trips} trips  win={win:.0f}%")

        except Exception as exc:
            print(f"  [{i:2d}/{total}] {symbol:<6s}  ERROR: {exc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single-day cross-sectional momentum scanner backtest"
    )
    parser.add_argument("--config",       required=True, help="Path to YAML config file")
    parser.add_argument("--date",         required=True, help="Trading date (YYYY-MM-DD)")
    parser.add_argument(
        "--symbols", nargs="+", default=DEFAULT_UNIVERSE, metavar="SYM",
        help=f"Universe of symbols to scan (default: {DEFAULT_UNIVERSE})",
    )
    parser.add_argument(
        "--scan-interval", type=int, default=5, metavar="N",
        help="Re-rank the universe every N bars (default: 5)",
    )
    parser.add_argument(
        "--min-score", type=float, default=0.0, metavar="SCORE",
        help="Minimum ma_gap_cumsum required to select a symbol (default: 0.0)",
    )
    parser.add_argument(
        "--output-dir", default="results_scanner",
        help="Root output directory (default: results_scanner)",
    )
    args = parser.parse_args()

    cfg       = load_config(args.config)
    bt        = cfg["backtest"]
    strat     = cfg["strategy"]

    # Allow scanner overrides from config
    scan_interval              = int(strat.get("scan_interval_bars",  args.scan_interval))
    min_score                  = float(strat.get("min_score_threshold", args.min_score))
    open_buffer_bars           = int(strat.get("open_buffer_bars", 15))
    min_hold_bars              = int(strat.get("min_hold_bars", 10))
    allow_mid_position_switch  = bool(strat.get("allow_mid_position_switch", False))
    entry_cutoff_bars          = int(strat.get("entry_cutoff_bars", 0))
    profit_giveback_pct        = float(strat.get("profit_giveback_pct", 0.0))

    date_label = args.date
    out_dir    = Path(args.output_dir) / date_label
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve execution window for the requested date
    bt_for_date = copy.deepcopy(bt)
    bt_for_date["start"] = f"{date_label}T09:30:00"
    bt_for_date["end"]   = f"{date_label}T16:00:00"
    execution_start, execution_end = resolve_backtest_dates(bt_for_date)

    print(f"\nScanner Backtest — {date_label}")
    print(f"Universe      : {args.symbols}")
    print(f"Scan interval : every {scan_interval} bars")
    print(f"Min score     : {min_score}")
    print(f"Open buffer   : {open_buffer_bars} bars ({open_buffer_bars} min)")
    if entry_cutoff_bars > 0:
        cutoff_hhmm = (9 * 60 + 30 + entry_cutoff_bars)
        print(f"Entry cutoff  : {entry_cutoff_bars} bars (no new entries after "
              f"{cutoff_hhmm // 60:02d}:{cutoff_hhmm % 60:02d})")
    else:
        print(f"Entry cutoff  : disabled (entries allowed all day)")
    print(f"Min hold      : {min_hold_bars} bars ({min_hold_bars} min)")
    print(f"Mid-pos switch: {'ON (rotate while in position)' if allow_mid_position_switch else 'OFF (hold until signal/stop)'}")
    print(f"Stop-loss     : {float(strat.get('stop_loss_pct', 0.0))*100:.1f}%")
    print(f"Execution     : {execution_start} → {execution_end}")

    # ------------------------------------------------------------------
    # Load + prepare signals for all symbols
    # ------------------------------------------------------------------
    universe_signals, universe_market_data = _load_universe(
        args.symbols, execution_start, execution_end,
        strat, bt_for_date,
    )

    if not universe_signals:
        print("\nERROR: No symbols loaded successfully. Aborting.")
        return

    print(f"\nLoaded {len(universe_signals)} symbols: {sorted(universe_signals)}")

    # ------------------------------------------------------------------
    # Run scanner simulation
    # ------------------------------------------------------------------
    print(f"\nRunning scanner simulation …\n{'─'*55}")
    trades, equity_rows, ranking_rows = _run_scanner_sim(
        universe_signals=universe_signals,
        initial_cash=float(bt["initial_cash"]),
        position_size_pct=float(bt["position_size_pct"]),
        commission_pct=float(bt["commission_pct"]),
        stop_loss_pct=float(strat.get("stop_loss_pct", 0.0)),
        take_profit_pct=float(strat.get("take_profit_pct", 0.0)),
        scan_interval_bars=scan_interval,
        min_score=min_score,
        open_buffer_bars=open_buffer_bars,
        min_hold_bars=min_hold_bars,
        allow_mid_position_switch=allow_mid_position_switch,
        entry_cutoff_bars=entry_cutoff_bars,
        profit_giveback_pct=profit_giveback_pct,
        atr_stop_mult=float(strat.get("atr_stop_mult", 0.0)),
    )

    # ------------------------------------------------------------------
    # Compute summary stats
    # ------------------------------------------------------------------
    num_switches = sum(
        1 for t in trades
        if t.get("reason") == "scanner_switch"
    )
    summary = _compute_summary(trades, equity_rows, float(bt["initial_cash"]), num_switches)
    summary["run_metadata"] = {
        "date":                      date_label,
        "universe":                  sorted(universe_signals.keys()),
        "scan_interval":             scan_interval,
        "min_score":                 min_score,
        "open_buffer_bars":          open_buffer_bars,
        "min_hold_bars":             min_hold_bars,
        "allow_mid_position_switch": allow_mid_position_switch,
        "entry_cutoff_bars":         entry_cutoff_bars,
        "strategy":                  strat,
    }

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    trades_df  = pd.DataFrame(trades)
    equity_df  = pd.DataFrame(equity_rows)
    ranking_df = pd.DataFrame(ranking_rows)

    (out_dir / "scanner_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    trades_df.to_csv(out_dir / "scanner_trades.csv", index=False)
    equity_df.to_csv(out_dir / "scanner_equity_curve.csv", index=False)
    if not ranking_df.empty:
        ranking_df.to_csv(out_dir / "scanner_rankings.csv", index=False)

    _plot_scanner_results(equity_rows, trades, date_label, out_dir / "scanner_equity.png")
    _plot_score_heatmap(ranking_rows, date_label, out_dir / "scanner_score_heatmap.png")

    # ------------------------------------------------------------------
    # Per-symbol standalone backtest reports (run_backtest.py style)
    # ------------------------------------------------------------------
    symbols_traded = summary.get("symbols_traded", [])
    _save_per_symbol_reports(
        symbols_traded=symbols_traded,
        universe_signals=universe_signals,
        universe_market_data=universe_market_data,
        scanner_trades=trades,
        initial_cash=float(bt["initial_cash"]),
        bt_cfg=bt,
        strat_cfg=strat,
        out_dir=out_dir,
        date_label=date_label,
    )

    # ------------------------------------------------------------------
    # Console summary
    # ------------------------------------------------------------------
    print(f"\n{'═'*55}")
    print(f"  Date              : {date_label}")
    print(f"  Symbols loaded    : {len(universe_signals)}")
    print(f"  Initial cash      : ${summary['initial_cash']:,.2f}")
    print(f"  Final equity      : ${summary['final_equity']:,.2f}")
    print(f"  Total return      : {summary['total_return_pct']:+.2f}%")
    print(f"  Max drawdown      : {summary['max_drawdown_pct']:.2f}%")
    print(f"  Sharpe (ann.)     : {summary['annualized_sharpe']:.3f}")
    print(f"  Round trips       : {summary['round_trips']}")
    print(f"  Win rate          : {summary['win_rate_pct']:.1f}%")
    print(f"  Avg P&L per trip  : ${summary['avg_round_trip_pnl']:.2f}")
    print(f"  Symbol switches   : {summary['num_symbol_switches']}")
    print(f"  Symbols traded    : {summary.get('symbols_traded', [])}")
    print(f"\n  Outputs saved to  : {out_dir.resolve()}")
    print(f"{'═'*55}\n")


if __name__ == "__main__":
    main()

"""run_scanner_paper_trader.py — live scanner-aware Alpaca paper trading.

Reproduces the `_run_scanner_sim` state machine from run_scanner_backtest.py,
but driven by real-time 1-min bars from Alpaca and submits real market
orders to the paper-trading endpoint.  This is the LIVE counterpart of the
backtest driver used by run_ytd_universe_scanner.py — every strategy knob
(chop detector, open buffer, entry cutoff, giveback, min hold, per-symbol
loss block, daily stop) is read from the same config.yaml section, so a
winning backtest config should trade identically live.

Usage
-----
    # dry run (print what WOULD happen, no orders submitted)
    python run_scanner_paper_trader.py --config config.yaml

    # live paper trading, today's session
    python run_scanner_paper_trader.py --config config.yaml --submit-order

    # keep running across days, sleeping through nights + weekends
    python run_scanner_paper_trader.py --config config.yaml --submit-order --daemon

    # custom universe override
    python run_scanner_paper_trader.py --config config.yaml --submit-order \
        --symbols XLK XLE XLV XLY GLD TLT

Environment
-----------
    ALPACA_API_KEY     paper-trading key (from https://app.alpaca.markets)
    ALPACA_SECRET_KEY  paper-trading secret

Per-session output
------------------
    <log-dir>/<YYYY-MM-DD>/
        paper_trades.csv     BUY / SELL records (timestamp, symbol, price, reason)
        paper_equity.csv     bar-by-bar equity + active-symbol snapshot
        paper_rankings.csv   scanner score snapshot at each re-rank point
        paper_summary.json   final equity, round trips, preview flag, universe

Mid-day restarts
----------------
If the script starts after 9:30 ET, it replays every 1-min bar from 9:30 up
to "now" internally (with order submission disabled) so that bar_idx, the
chop detector history, and circuit-breaker counters are rebuilt correctly.
After the replay it queries Alpaca for any open position and, if one exists
in the universe, adopts it as the current active symbol.  Safe to kill and
restart at any time during a session.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

# Local imports — match the path setup of the other run_*.py scripts
sys.path.insert(0, "src")

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

from src.quantbot.config import load_config
from src.quantbot.scanner import select_symbol, snapshot
from src.quantbot.strategy import prepare_signals


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
EXCHANGE_TZ = "America/New_York"
RTH_START = pd.Timedelta(hours=9, minutes=30)
RTH_END = pd.Timedelta(hours=16)
# Flatten five minutes before the closing bell so market orders have time to
# fill during RTH.  Orders submitted at exactly 16:00:00 ET hit Alpaca after
# the market has already closed and sit in "accepted" limbo overnight.
FLATTEN_OFFSET = pd.Timedelta(hours=15, minutes=55)

# Same universe used by run_ytd_universe_scanner.py's RECOMMENDED_UNIVERSE.
# Duplicated here so the paper trader is self-contained even if imports shift.
DEFAULT_UNIVERSE = ["XLK", "XLE", "XLV", "XLY", "GLD", "TLT"]


# ---------------------------------------------------------------------------
# Alpaca helpers
# ---------------------------------------------------------------------------

def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"Missing environment variable: {name}. "
            f"Export it before running (paper keys from Alpaca dashboard)."
        )
    return value


def _fetch_universe_bars(
    data_client: StockHistoricalDataClient,
    symbols: list[str],
    history_start: pd.Timestamp,
    history_end: pd.Timestamp,
    feed: str = "iex",
) -> dict[str, pd.DataFrame]:
    """Pull 1-min OHLCV bars for every symbol, keyed by symbol."""
    request = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame(1, TimeFrameUnit.Minute),
        start=history_start.to_pydatetime(),
        end=history_end.to_pydatetime(),
        feed=feed,
    )
    bars = data_client.get_stock_bars(request).df
    out: dict[str, pd.DataFrame] = {}
    if bars.empty:
        return out

    for sym in symbols:
        try:
            sym_df = (
                bars.xs(sym, level="symbol")
                if isinstance(bars.index, pd.MultiIndex)
                else bars
            )
        except KeyError:
            continue
        sym_df = sym_df.rename(columns={
            "open": "Open", "high": "High", "low": "Low",
            "close": "Close", "volume": "Volume",
        })
        sym_df = sym_df[["Open", "High", "Low", "Close", "Volume"]].copy()
        idx = pd.to_datetime(sym_df.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_convert(EXCHANGE_TZ).tz_localize(None)
        sym_df.index = idx
        sym_df = sym_df[~sym_df.index.duplicated(keep="last")].sort_index()
        out[sym] = sym_df
    return out


# ---------------------------------------------------------------------------
# Live scanner state
# ---------------------------------------------------------------------------

@dataclass
class PaperState:
    """Mirrors the local variables inside _run_scanner_sim's main loop."""
    cash: float
    shares: int = 0
    entry_price: float | None = None
    peak_since_entry: float | None = None
    active_symbol: str | None = None
    entry_bar_idx: int | None = None
    last_valid_close: dict[str, float] = field(default_factory=dict)

    # Circuit-breaker state
    daily_stop_tripped: bool = False
    consec_losses: int = 0
    consec_losses_block_tripped: bool = False
    symbol_losses: dict[str, int] = field(default_factory=dict)
    blocked_symbols: set[str] = field(default_factory=set)

    # Per-session artifacts (written at EOD)
    trades: list[dict] = field(default_factory=list)
    equity: list[dict] = field(default_factory=list)
    rankings: list[dict] = field(default_factory=list)


class ScannerPaperTrader:
    """Live cross-sectional scanner wrapped around Alpaca paper trading."""

    def __init__(
        self,
        cfg: dict[str, Any],
        universe: list[str],
        submit_order: bool,
        log_dir: Path,
    ) -> None:
        self.cfg = cfg
        self.strat = cfg["strategy"]
        self.bt = cfg["backtest"]
        self.pt = cfg.get("paper_trading", {}) or {}
        self.universe = universe
        self.submit_order = submit_order
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Strategy knobs (identical names to config.yaml + _run_scanner_sim)
        self.scan_interval = int(self.strat.get("scan_interval_bars", 10))
        self.min_score = float(self.strat.get("min_score_threshold", 0.0))
        self.open_buffer_bars = int(self.strat.get("open_buffer_bars", 30))
        self.min_hold_bars = int(self.strat.get("min_hold_bars", 15))
        self.allow_mid_switch = bool(self.strat.get("allow_mid_position_switch", False))
        self.entry_cutoff_bars = int(self.strat.get("entry_cutoff_bars", 0))
        self.stop_loss_pct = float(self.strat.get("stop_loss_pct", 0.0))
        self.take_profit_pct = float(self.strat.get("take_profit_pct", 0.0))
        self.profit_giveback_pct = float(self.strat.get("profit_giveback_pct", 0.0))
        self.giveback_min_hold = int(self.strat.get("giveback_min_hold_bars", 0))
        self.daily_stop_pct = float(self.strat.get("daily_stop_pct", 0.0))
        self.max_consecutive_losses = int(self.strat.get("max_consecutive_losses", 0))
        self.max_per_symbol_losses = int(self.strat.get("max_per_symbol_losses", 0))
        self.score_column = str(self.strat.get("score_column", "ma_gap_cumsum"))

        self.initial_cash = float(self.bt.get("initial_cash", 10000))
        self.position_size_pct = float(self.bt.get("position_size_pct", 0.95))
        self.commission_pct = float(self.bt.get("commission_pct", 0.0))

        self.feed = str(self.pt.get("data_feed", "iex"))
        self.lookback_days = int(self.pt.get("lookback_days", 5))
        self.qty_override = self.pt.get("qty", 0) or 0  # 0 = disabled → use pct sizing

        # Circuit-breaker enablement
        self.daily_stop_enabled = self.daily_stop_pct > 0.0
        self.consec_loss_enabled = self.max_consecutive_losses > 0
        self.per_symbol_loss_enabled = self.max_per_symbol_losses > 0

        # Alpaca clients
        api_key = _require_env("ALPACA_API_KEY")
        secret = _require_env("ALPACA_SECRET_KEY")
        self.data_client = StockHistoricalDataClient(api_key, secret)
        self.trading_client = TradingClient(api_key, secret, paper=True)

        self.state = PaperState(cash=self.initial_cash)

    # ------------------------------------------------------------------
    # Time helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _now_et() -> pd.Timestamp:
        return pd.Timestamp.now(tz=EXCHANGE_TZ).tz_localize(None)

    @staticmethod
    def _session_start(day: pd.Timestamp) -> pd.Timestamp:
        return day.normalize() + RTH_START

    @staticmethod
    def _session_end(day: pd.Timestamp) -> pd.Timestamp:
        return day.normalize() + RTH_END

    @staticmethod
    def _flatten_time(day: pd.Timestamp) -> pd.Timestamp:
        """EOD flatten trigger — earlier than session_end so orders fill."""
        return day.normalize() + FLATTEN_OFFSET

    @staticmethod
    def _bar_idx(ts: pd.Timestamp, day: pd.Timestamp) -> int:
        """Index of the minute bar within the RTH session (0 = 9:30)."""
        delta = ts - ScannerPaperTrader._session_start(day)
        return int(delta.total_seconds() // 60)

    # ------------------------------------------------------------------
    # Order submission
    # ------------------------------------------------------------------
    def _submit(self, symbol: str, qty: int, side: OrderSide, reason: str) -> None:
        if qty <= 0:
            return
        if not self.submit_order:
            print(f"      [PREVIEW] would {side.name} {qty} {symbol} ({reason})", flush=True)
            return
        try:
            order = MarketOrderRequest(
                symbol=symbol, qty=qty, side=side,
                time_in_force=TimeInForce.DAY,
            )
            submitted = self.trading_client.submit_order(order_data=order)
            print(f"      [ALPACA] {side.name} {qty} {symbol}  id={submitted.id}  ({reason})", flush=True)
        except Exception as exc:
            print(f"      [ALPACA] FAILED {side.name} {qty} {symbol} ({reason}): {exc}", flush=True)

    # ------------------------------------------------------------------
    # Position transitions — logic copy of _open/_close in _run_scanner_sim
    # ------------------------------------------------------------------
    def _open_position(self, ts: pd.Timestamp, price: float, bar_idx: int) -> None:
        st = self.state
        if self.qty_override > 0:
            qty = int(self.qty_override)
        else:
            budget = st.cash * self.position_size_pct
            qty = math.floor(budget / (price * (1 + self.commission_pct)))
        if qty <= 0:
            return
        gross = qty * price
        fee = gross * self.commission_pct
        st.cash -= gross + fee
        st.shares = qty
        st.entry_price = price
        st.peak_since_entry = price
        st.entry_bar_idx = bar_idx
        st.trades.append({
            "date": ts, "symbol": st.active_symbol, "side": "BUY",
            "price": price, "shares": qty, "gross_value": gross, "fee": fee,
            "reason": "signal_entry",
        })
        self._submit(st.active_symbol, qty, OrderSide.BUY, "signal_entry")

    def _close_position(self, ts: pd.Timestamp, price: float, reason: str) -> None:
        st = self.state
        if st.shares <= 0 or st.active_symbol is None:
            return
        qty = st.shares
        sym = st.active_symbol
        gross = qty * price
        fee = gross * self.commission_pct
        trade_pnl = 0.0
        if st.entry_price is not None:
            entry_fee = qty * st.entry_price * self.commission_pct
            trade_pnl = (price - st.entry_price) * qty - entry_fee - fee
        st.cash += gross - fee
        st.trades.append({
            "date": ts, "symbol": sym, "side": "SELL",
            "price": price, "shares": qty, "gross_value": gross, "fee": fee,
            "reason": reason,
        })
        if self.consec_loss_enabled and reason != "forced_end":
            if trade_pnl < 0:
                st.consec_losses += 1
                if st.consec_losses >= self.max_consecutive_losses:
                    st.consec_losses_block_tripped = True
            else:
                st.consec_losses = 0
        if self.per_symbol_loss_enabled and reason != "forced_end":
            if trade_pnl < 0:
                st.symbol_losses[sym] = st.symbol_losses.get(sym, 0) + 1
                if st.symbol_losses[sym] >= self.max_per_symbol_losses:
                    st.blocked_symbols.add(sym)
        self._submit(sym, qty, OrderSide.SELL, reason)
        st.shares = 0
        st.entry_price = None
        st.peak_since_entry = None
        st.entry_bar_idx = None

    # ------------------------------------------------------------------
    # Per-bar state machine — mirrors _run_scanner_sim's main for-loop body
    # ------------------------------------------------------------------
    def _process_bar(
        self,
        bar_idx: int,
        ts: pd.Timestamp,
        universe_signals: dict[str, pd.DataFrame],
    ) -> None:
        st = self.state
        in_open_buffer = bar_idx < self.open_buffer_bars
        past_entry_cutoff = self.entry_cutoff_bars > 0 and bar_idx >= self.entry_cutoff_bars

        # Scanner re-rank
        if bar_idx % self.scan_interval == 0:
            best, best_score = select_symbol(universe_signals, ts, self.min_score, self.score_column)
            ranking_snap = snapshot(universe_signals, ts, self.score_column)

            if self.per_symbol_loss_enabled and best is not None and best in st.blocked_symbols:
                best, best_score = None, 0.0
                for _, rank_row in ranking_snap.iterrows():
                    cand = rank_row["symbol"]
                    cand_score = float(rank_row["score"])
                    if cand in st.blocked_symbols or cand_score < self.min_score:
                        continue
                    best, best_score = cand, cand_score
                    break

            for _, rank_row in ranking_snap.iterrows():
                st.rankings.append({
                    "scan_timestamp": ts,
                    "symbol": rank_row["symbol"],
                    "score": rank_row["score"],
                    "selected": rank_row["symbol"] == best,
                })

            if best != st.active_symbol:
                if self.allow_mid_switch:
                    held_long = (
                        st.shares == 0
                        or (bar_idx - (st.entry_bar_idx or bar_idx)) >= self.min_hold_bars
                    )
                    if st.shares > 0 and st.active_symbol and held_long:
                        old_close = (
                            float(universe_signals[st.active_symbol].loc[ts, "Close"])
                            if ts in universe_signals[st.active_symbol].index
                            else float(st.entry_price or 0.0)
                        )
                        self._close_position(ts, old_close, "scanner_switch")

                if st.shares == 0:
                    prev = st.active_symbol
                    st.active_symbol = best
                    if st.active_symbol is not None:
                        suffix = f"  (was {prev})" if prev else ""
                        print(f"  [{ts}] Scanner → {st.active_symbol}  "
                              f"score={best_score:.5f}{suffix}", flush=True)
                        if (
                            not in_open_buffer
                            and not past_entry_cutoff
                            and not st.daily_stop_tripped
                            and not st.consec_losses_block_tripped
                            and st.active_symbol not in st.blocked_symbols
                            and best_score > 0
                            and ts in universe_signals[st.active_symbol].index
                        ):
                            row_now = universe_signals[st.active_symbol].loc[ts]
                            if not bool(row_now.get("sell_signal", False)):
                                self._open_position(ts, float(row_now["Close"]), bar_idx)

        # Missing-data guard — equity row still written so the log is complete
        active_df = universe_signals.get(st.active_symbol) if st.active_symbol else None
        if active_df is None or ts not in active_df.index:
            fallback = st.last_valid_close.get(st.active_symbol) if st.active_symbol else None
            st.equity.append({
                "date": ts, "active_symbol": st.active_symbol or "",
                "close": fallback if fallback is not None else float("nan"),
                "cash": st.cash, "shares": st.shares,
                "equity": (
                    st.cash
                    + (st.shares * fallback if st.shares and fallback is not None else 0)
                ),
            })
            return

        row = active_df.loc[ts]
        close = float(row["Close"])
        st.last_valid_close[st.active_symbol] = close
        buy_signal = bool(row.get("buy_signal", False))
        sell_signal = bool(row.get("sell_signal", False))

        if st.shares > 0 and st.peak_since_entry is not None:
            st.peak_since_entry = max(st.peak_since_entry, close)

        # Exit checks
        if st.shares > 0 and st.entry_price is not None:
            bars_held = bar_idx - (st.entry_bar_idx or bar_idx)
            held_long = bars_held >= self.min_hold_bars
            exit_reason: str | None = None
            if self.stop_loss_pct > 0 and close <= st.entry_price * (1 - self.stop_loss_pct):
                exit_reason = "stop_loss"
            elif self.take_profit_pct > 0 and close >= st.entry_price * (1 + self.take_profit_pct):
                exit_reason = "take_profit"
            elif (
                self.profit_giveback_pct > 0.0
                and st.peak_since_entry is not None
                and st.peak_since_entry > st.entry_price
                and bars_held >= self.giveback_min_hold
                and (st.peak_since_entry - close) / (st.peak_since_entry - st.entry_price)
                    >= self.profit_giveback_pct
            ):
                exit_reason = "profit_giveback"
            elif sell_signal and held_long:
                exit_reason = "signal_exit"
            if exit_reason:
                self._close_position(ts, close, exit_reason)

        # Daily-stop circuit breaker
        if self.daily_stop_enabled and not st.daily_stop_tripped:
            current_equity = st.cash + st.shares * close
            if current_equity <= self.initial_cash * (1.0 - self.daily_stop_pct):
                if st.shares > 0:
                    self._close_position(ts, close, "daily_stop")
                st.daily_stop_tripped = True

        # Entry
        if (
            st.shares == 0 and buy_signal
            and not in_open_buffer
            and not past_entry_cutoff
            and not st.daily_stop_tripped
            and not st.consec_losses_block_tripped
            and st.active_symbol not in st.blocked_symbols
        ):
            self._open_position(ts, close, bar_idx)

        st.equity.append({
            "date": ts, "active_symbol": st.active_symbol,
            "close": close, "cash": st.cash, "shares": st.shares,
            "equity": st.cash + st.shares * close,
        })

    # ------------------------------------------------------------------
    # Mid-day startup: replay morning in dry-run, then trust Alpaca
    # ------------------------------------------------------------------
    def _replay_and_adopt(
        self,
        trade_date: pd.Timestamp,
        universe_signals: dict[str, pd.DataFrame],
        up_to_ts: pd.Timestamp,
    ) -> pd.Timestamp | None:
        """Replay bars [9:30, up_to_ts] silently to rebuild state, then
        reconcile with Alpaca's actual open positions.  Returns the last
        processed timestamp (or None if no bars)."""
        save_submit = self.submit_order
        self.submit_order = False  # suppress order submission during replay

        all_ts = sorted({ts for df in universe_signals.values() for ts in df.index})
        replay_ts = [
            ts for ts in all_ts
            if self._session_start(trade_date) <= ts <= up_to_ts
        ]
        for ts in replay_ts:
            bar_idx = self._bar_idx(ts, trade_date)
            if bar_idx < 0:
                continue
            self._process_bar(bar_idx, ts, universe_signals)

        # Discard synthetic trade/equity rows so the live log only shows live activity
        self.state.trades.clear()
        self.state.equity.clear()
        self.state.rankings.clear()
        self.submit_order = save_submit

        # Reconcile with Alpaca truth
        try:
            positions = self.trading_client.get_all_positions()
        except Exception as exc:
            print(f"    [RECONCILE] could not fetch positions: {exc}.  Assuming flat.", flush=True)
            positions = []

        alp: dict[str, tuple[int, float]] = {}
        for pos in positions:
            sym = pos.symbol
            qty = int(float(pos.qty))
            if qty <= 0 or sym not in self.universe:
                continue
            alp[sym] = (qty, float(pos.avg_entry_price))

        st = self.state
        if st.shares > 0 and st.active_symbol not in alp:
            print(f"    [RECONCILE] sim held {st.shares} {st.active_symbol} but Alpaca is flat "
                  f"— trusting Alpaca (resetting to flat).", flush=True)
            st.shares = 0
            st.active_symbol = None
            st.entry_price = None
            st.peak_since_entry = None
            st.entry_bar_idx = None

        if alp:
            # Adopt first position (scanner only ever holds one at a time)
            sym, (qty, avg_entry) = next(iter(alp.items()))
            if st.shares == 0 or st.active_symbol != sym:
                cur_bar = self._bar_idx(up_to_ts, trade_date)
                print(f"    [ADOPT] Resuming {qty} {sym} @ {avg_entry:.4f} "
                      f"(bar {cur_bar}).", flush=True)
                st.active_symbol = sym
                st.shares = qty
                st.entry_price = avg_entry
                st.peak_since_entry = avg_entry  # conservative — we lost the true peak
                # Set entry_bar_idx far enough back that min_hold has already elapsed
                st.entry_bar_idx = cur_bar - max(self.min_hold_bars, self.giveback_min_hold) - 1
                # Deduct notional from sim cash so future sizing math stays consistent
                st.cash = max(0.0, self.initial_cash - qty * avg_entry)

        if len(alp) > 1:
            extras = list(alp.keys())[1:]
            print(f"    [ADOPT] WARNING: multiple positions open; ignoring {extras}. "
                  f"Scanner only manages one at a time — close the extras manually.", flush=True)

        return replay_ts[-1] if replay_ts else None

    # ------------------------------------------------------------------
    # Session driver
    # ------------------------------------------------------------------
    def run_one_session(self, trade_date: pd.Timestamp, poll_seconds: int = 15) -> None:
        """Manage one RTH session end-to-end.  Returns after EOD flatten."""
        session_start = self._session_start(trade_date)
        session_end = self._session_end(trade_date)
        flatten_time = self._flatten_time(trade_date)

        print(f"\n{'=' * 76}")
        print(f" Scanner paper trader — {trade_date.date()}")
        print(f" universe       : {self.universe}")
        print(f" scan interval  : every {self.scan_interval} bars")
        print(f" open buffer    : {self.open_buffer_bars} bars")
        print(f" entry cutoff   : {self.entry_cutoff_bars or 'disabled'}")
        print(f" min hold       : {self.min_hold_bars} bars")
        giveback_desc = (
            f"{self.profit_giveback_pct * 100:.0f}% "
            f"(delay {self.giveback_min_hold} bars)"
            if self.profit_giveback_pct > 0 else "disabled"
        )
        print(f" giveback       : {giveback_desc}")
        print(f" stop loss      : {self.stop_loss_pct * 100:.2f}%")
        chop_w = int(self.strat.get("chop_window_bars", 0))
        chop_a = float(self.strat.get("chop_weight_alpha", 1.0))
        if self.score_column == "ma_gap_cumsum_chop" and chop_w > 0:
            print(f" ranking score  : {self.score_column} (KER W={chop_w}, α={chop_a})")
        else:
            print(f" ranking score  : {self.score_column}")
        print(f" sizing         : "
              f"{'fixed qty=' + str(self.qty_override) if self.qty_override > 0 else f'{self.position_size_pct * 100:.0f}% of ${self.initial_cash:,.0f}'}")
        print(f" submit orders  : {'YES (live paper)' if self.submit_order else 'NO (preview only)'}")
        print(f" feed           : {self.feed}")
        print(f"{'=' * 76}", flush=True)

        # Bail out immediately if today's session has already closed — otherwise
        # the user gets a silent no-op.  Point them at --daemon for auto-waiting.
        now = self._now_et()
        if now >= session_end:
            print(f"\n  Current time {now} is past session close {session_end}.")
            print(f"  Today's market session is already over — nothing to trade.")
            print(f"  Options:")
            print(f"    • Run this command tomorrow before/during 9:30–16:00 ET.")
            print(f"    • Add --daemon to sleep until the next open and run every session"
                  f" automatically.")
            return

        # Wait until the session actually starts
        while self._now_et() < session_start:
            remaining = int((session_start - self._now_et()).total_seconds())
            sleep_for = max(1, min(60, remaining))
            print(f"  [{self._now_et()}] pre-market, session opens {session_start} "
                  f"(sleeping {sleep_for}s)", flush=True)
            time.sleep(sleep_for)

        last_processed_ts: pd.Timestamp | None = None
        replayed_once = False

        while True:
            now = self._now_et()
            if now >= session_end + pd.Timedelta(minutes=2):
                break

            try:
                history_start = (trade_date - pd.Timedelta(days=self.lookback_days)).normalize()
                history_end = min(now, session_end)
                universe_signals = self._load_signals(history_start, history_end, trade_date)

                if not universe_signals:
                    print(f"  [{now}] no bars available yet, retrying in {poll_seconds}s …", flush=True)
                    time.sleep(poll_seconds)
                    continue

                # First pass: replay morning if we started mid-session
                if not replayed_once:
                    cutoff = min(now, session_end)
                    if cutoff > session_start + pd.Timedelta(minutes=1):
                        print(f"  [{now}] replaying 09:30 → {cutoff} to rebuild state …", flush=True)
                        last_processed_ts = self._replay_and_adopt(
                            trade_date, universe_signals, cutoff,
                        )
                    replayed_once = True

                # Live forward walk — process any bars newer than last_processed_ts
                all_ts = sorted({ts for df in universe_signals.values() for ts in df.index})
                fresh = [
                    ts for ts in all_ts
                    if session_start <= ts <= session_end
                    and (last_processed_ts is None or ts > last_processed_ts)
                ]
                for ts in fresh:
                    bar_idx = self._bar_idx(ts, trade_date)
                    if bar_idx < 0:
                        continue
                    self._process_bar(bar_idx, ts, universe_signals)
                    last_processed_ts = ts

                # EOD flatten once we're past the flatten trigger (15:55 ET by
                # default).  Firing before the closing bell gives the broker
                # time to route/fill the market order during RTH.
                if self._now_et() >= flatten_time and self.state.shares > 0:
                    sym = self.state.active_symbol
                    close = self.state.last_valid_close.get(sym, self.state.entry_price or 0.0)
                    if close > 0:
                        print(f"  [{self._now_et()}] EOD flatten ({sym}) "
                              f"— trigger {flatten_time}, close {session_end}", flush=True)
                        self._close_position(flatten_time, close, "forced_end")

            except Exception as exc:
                print(f"  [{self._now_et()}] loop iteration error: {exc}", flush=True)

            if self._now_et() >= session_end:
                break
            time.sleep(max(1, int(poll_seconds)))

        self._write_session_log(trade_date)

    def _load_signals(
        self,
        history_start: pd.Timestamp,
        history_end: pd.Timestamp,
        trade_date: pd.Timestamp,
    ) -> dict[str, pd.DataFrame]:
        """Fetch bars → prepare signals → trim to today's RTH window."""
        bars_by_sym = _fetch_universe_bars(
            self.data_client, self.universe, history_start, history_end, feed=self.feed,
        )
        if not bars_by_sym:
            return {}
        session_start = self._session_start(trade_date)
        session_end = self._session_end(trade_date)

        universe_signals: dict[str, pd.DataFrame] = {}
        for sym, df in bars_by_sym.items():
            if df.empty:
                continue
            sig = prepare_signals(df, self.strat)
            exec_sig = sig.loc[(sig.index >= session_start) & (sig.index <= session_end)]
            if exec_sig.empty:
                continue
            universe_signals[sym] = exec_sig
        return universe_signals

    def _write_session_log(self, trade_date: pd.Timestamp) -> None:
        date_label = trade_date.strftime("%Y-%m-%d")
        day_dir = self.log_dir / date_label
        day_dir.mkdir(parents=True, exist_ok=True)
        st = self.state

        pd.DataFrame(st.trades).to_csv(day_dir / "paper_trades.csv", index=False)
        pd.DataFrame(st.equity).to_csv(day_dir / "paper_equity.csv", index=False)
        if st.rankings:
            pd.DataFrame(st.rankings).to_csv(day_dir / "paper_rankings.csv", index=False)

        final_equity = float(st.equity[-1]["equity"]) if st.equity else self.initial_cash
        pnl_pct = (final_equity / self.initial_cash - 1) * 100 if self.initial_cash else 0.0
        round_trips = sum(1 for t in st.trades if t["side"] == "SELL")
        summary = {
            "date": date_label,
            "initial_cash": round(self.initial_cash, 2),
            "sim_final_equity": round(final_equity, 2),
            "sim_return_pct": round(pnl_pct, 3),
            "num_trades": len(st.trades),
            "round_trips": round_trips,
            "symbols_traded": sorted({t["symbol"] for t in st.trades if t.get("symbol")}),
            "universe": self.universe,
            "preview_mode": not self.submit_order,
            "score_column": self.score_column,
        }
        (day_dir / "paper_summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8",
        )
        print(f"\n  Session log   : {day_dir}")
        print(f"  Sim return    : {pnl_pct:+.3f}% (final ${final_equity:,.2f})")
        print(f"  Round trips   : {round_trips}", flush=True)


# ---------------------------------------------------------------------------
# Daemon loop — sleep through closed markets, run a fresh session each open
# ---------------------------------------------------------------------------

def _wait_for_next_open(trader: ScannerPaperTrader) -> pd.Timestamp:
    """Block until Alpaca's clock reports is_open=True, then return the
    session date (normalized ET)."""
    while True:
        try:
            clock = trader.trading_client.get_clock()
        except Exception as exc:
            print(f"  [{trader._now_et()}] clock fetch failed: {exc}; retrying in 60s", flush=True)
            time.sleep(60)
            continue

        if clock.is_open:
            return trader._now_et().normalize()

        next_open = pd.Timestamp(clock.next_open).tz_convert(EXCHANGE_TZ).tz_localize(None)
        wait_s = max(30, int((next_open - trader._now_et()).total_seconds()))
        # Cap each sleep at 30 min so we can recover promptly from clock issues
        sleep_for = min(wait_s, 1800)
        print(f"  [{trader._now_et()}] market closed, next open {next_open} "
              f"(sleeping {sleep_for}s)", flush=True)
        time.sleep(sleep_for)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--config", required=True, help="Path to YAML config file")
    p.add_argument("--symbols", nargs="+", default=None,
                   help="Universe override (default: paper_trading.universe in config "
                        "or the 6-sym XLK/XLE/XLV/XLY/GLD/TLT production set)")
    p.add_argument("--date", default=None,
                   help="Force a specific trade date (YYYY-MM-DD).  Useful with --preview "
                        "to dry-run today against an intra-day partial session.  Without "
                        "this flag, defaults to today's date in America/New_York.")
    p.add_argument("--submit-order", action="store_true",
                   help="Actually submit orders to Alpaca paper.  Omit this flag for dry run.")
    p.add_argument("--poll-seconds", type=int, default=15,
                   help="Polling cadence (default 15s — Alpaca 1-min bars settle ~45s after close)")
    p.add_argument("--daemon", action="store_true",
                   help="Run continuously across days, sleeping overnight and through weekends.")
    p.add_argument("--log-dir", default="results_paper_trader",
                   help="Root directory for per-session logs (default: results_paper_trader)")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    cfg = load_config(args.config)

    # Universe resolution: CLI > paper_trading.universe > DEFAULT_UNIVERSE
    universe = args.symbols
    if universe is None:
        pt_universe = (cfg.get("paper_trading", {}) or {}).get("universe")
        universe = list(pt_universe) if pt_universe else list(DEFAULT_UNIVERSE)

    trader = ScannerPaperTrader(
        cfg=cfg,
        universe=universe,
        submit_order=args.submit_order,
        log_dir=Path(args.log_dir),
    )

    if args.daemon:
        while True:
            session_date = _wait_for_next_open(trader)
            # Reset state for the new session (cash resets to config initial_cash;
            # real Alpaca account balance continues to compound independently).
            trader.state = PaperState(cash=trader.initial_cash)
            try:
                trader.run_one_session(session_date, poll_seconds=args.poll_seconds)
            except KeyboardInterrupt:
                print("\n  [KeyboardInterrupt] exiting daemon loop.", flush=True)
                break
            except Exception as exc:
                print(f"  [{trader._now_et()}] session aborted: {exc}", flush=True)
            time.sleep(60)  # brief cool-off before looking for the next open
    else:
        trade_date = (
            pd.Timestamp(args.date).normalize() if args.date
            else trader._now_et().normalize()
        )
        trader.run_one_session(trade_date, poll_seconds=args.poll_seconds)

    return 0


if __name__ == "__main__":
    sys.exit(main())

"""run_scanner_multi.py — Multi-position cross-sectional momentum scanner.

Holds the top-N ranked symbols simultaneously in independent slots.  Each slot
runs the same entry / exit logic as the single-position scanner — stop_loss,
take_profit, profit_giveback, signal_exit, forced_end — but with its own
peak, entry_price, and entry_bar_idx.

Slots are equal-weighted at entry: each new position targets
    total_equity * position_size_pct / max_positions
in gross value.  Cash is shared across all slots.  Symbols are never doubled
(slot_2 won't enter XLK if slot_1 already holds it).

Entry check order: at each scan bar, for every empty slot (in slot index
order), try the next unheld ranked symbol that passes min_score AND the
entry-signal gates.  Exits run independently per slot on every bar.

This module exposes a single public function, `run_scanner_multi_sim`, that
returns the same (trades, equity_rows, ranking_rows) triple as the single-
position simulator — so the YTD driver can switch over with one import.

For max_positions=1 the behavior should match run_scanner_backtest._run_scanner_sim
bit-for-bit (regression-tested by the validation sweep).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.quantbot.scanner import rank_universe, snapshot


@dataclass
class _Slot:
    """Per-slot state.  All None/0 when empty.

    tracked_symbol is the symbol this slot is currently watching for a
    buy_signal.  Updated only at scan bars (mirrors the single-position sim's
    active_symbol behavior — sticky between scans so buy_signal entries fire
    on a stable target instead of chasing every 1-min ranking flip).
    """
    symbol: str | None = None
    shares: int = 0
    entry_price: float | None = None
    peak_since_entry: float | None = None
    entry_bar_idx: int | None = None
    tracked_symbol: str | None = None  # sticky between scan bars

    @property
    def is_open(self) -> bool:
        return self.shares > 0

    def bars_held(self, current_idx: int) -> int:
        return (current_idx - self.entry_bar_idx) if self.entry_bar_idx is not None else 0


def run_scanner_multi_sim(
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
    entry_cutoff_bars: int | None = None,
    profit_giveback_pct: float = 0.0,
    giveback_min_hold_bars: int = 0,
    max_positions: int = 1,
    verbose: bool = True,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Multi-slot cross-sectional scanner simulation.

    Args:
        max_positions:  Number of simultaneous slots.  1 = single-position
                        (matches run_scanner_backtest._run_scanner_sim).
                        >=2 activates multi-slot.

    Notes on sizing:
        Each entry targets target_size = equity * position_size_pct / max_positions,
        capped at available cash (post-fee).  When all slots fill, gross
        exposure ≈ equity * position_size_pct; when only k of N are filled,
        exposure ≈ equity * position_size_pct * k/N.  This keeps a uniform
        per-slot weight and avoids a rebalance step.

    Returns:
        trades, equity_rows, ranking_rows  (same shape as single-position sim,
        plus a `slot` integer column in trades to identify per-slot flows).
    """
    if max_positions < 1:
        raise ValueError("max_positions must be >= 1")

    # Unified timeline
    all_timestamps: pd.DatetimeIndex = pd.DatetimeIndex(
        sorted({ts for df in universe_signals.values() for ts in df.index})
    )

    cash = float(initial_cash)
    slots: list[_Slot] = [_Slot() for _ in range(max_positions)]
    last_valid_close: dict[str, float] = {}

    trades: list[dict] = []
    equity_rows: list[dict] = []
    ranking_rows: list[dict] = []

    _cutoff_enabled = entry_cutoff_bars is not None and entry_cutoff_bars > 0

    def _current_equity(timestamp: pd.Timestamp) -> float:
        """Mark-to-market equity = cash + sum of open positions priced at close."""
        mtm = 0.0
        for s in slots:
            if s.is_open and s.symbol is not None:
                px = (universe_signals[s.symbol].loc[timestamp, "Close"]
                      if timestamp in universe_signals[s.symbol].index
                      else last_valid_close.get(s.symbol, s.entry_price or 0.0))
                mtm += s.shares * float(px)
        return cash + mtm

    def _held_symbols() -> set[str]:
        return {s.symbol for s in slots if s.is_open and s.symbol}

    def _close_slot(slot: _Slot, ts: pd.Timestamp, price: float,
                    reason: str, slot_idx: int) -> None:
        nonlocal cash
        gross = slot.shares * price
        fee = gross * commission_pct
        cash += gross - fee
        trades.append({
            "date": ts, "symbol": slot.symbol, "side": "SELL",
            "price": price, "shares": slot.shares,
            "gross_value": gross, "fee": fee, "reason": reason,
            "slot": slot_idx,
        })
        slot.symbol = None
        slot.shares = 0
        slot.entry_price = None
        slot.peak_since_entry = None
        slot.entry_bar_idx = None

    def _open_slot(slot: _Slot, slot_idx: int, ts: pd.Timestamp, symbol: str,
                   price: float, current_idx: int, equity: float) -> bool:
        nonlocal cash
        # Target size: equity * pct / N, capped at cash
        target_size = equity * position_size_pct / max_positions
        budget = min(target_size, cash * 0.999)  # tiny buffer for fees
        if budget <= 0:
            return False
        candidate = math.floor(budget / (price * (1 + commission_pct)))
        if candidate <= 0:
            return False
        gross = candidate * price
        fee = gross * commission_pct
        if gross + fee > cash:
            return False
        cash -= gross + fee
        slot.symbol = symbol
        slot.shares = candidate
        slot.entry_price = price
        slot.peak_since_entry = price
        slot.entry_bar_idx = current_idx
        trades.append({
            "date": ts, "symbol": symbol, "side": "BUY",
            "price": price, "shares": candidate,
            "gross_value": gross, "fee": fee, "reason": "signal_entry",
            "slot": slot_idx,
        })
        return True

    for bar_idx, timestamp in enumerate(all_timestamps):
        in_open_buffer = bar_idx < open_buffer_bars
        past_entry_cutoff = _cutoff_enabled and bar_idx >= entry_cutoff_bars

        # --------------------------------------------------------------
        # EXIT CHECKS — each slot independently, every bar
        # --------------------------------------------------------------
        for slot_idx, slot in enumerate(slots):
            if not slot.is_open:
                continue
            sym = slot.symbol
            if sym is None or timestamp not in universe_signals[sym].index:
                continue  # no bar for this symbol — leave slot untouched
            row = universe_signals[sym].loc[timestamp]
            close = float(row["Close"])
            last_valid_close[sym] = close

            # Update peak
            if slot.peak_since_entry is None or close > slot.peak_since_entry:
                slot.peak_since_entry = close

            sell_signal = bool(row["sell_signal"])
            exit_reason: str | None = None
            held = slot.bars_held(bar_idx)

            # 1. stop-loss (always)
            if stop_loss_pct > 0 and close <= slot.entry_price * (1 - stop_loss_pct):
                exit_reason = "stop_loss"
            # 2. take-profit (always)
            elif take_profit_pct > 0 and close >= slot.entry_price * (1 + take_profit_pct):
                exit_reason = "take_profit"
            # 3. profit-giveback (gated by giveback_min_hold_bars)
            elif (
                profit_giveback_pct > 0.0
                and slot.peak_since_entry is not None
                and slot.peak_since_entry > slot.entry_price
                and held >= giveback_min_hold_bars
                and (slot.peak_since_entry - close) / (slot.peak_since_entry - slot.entry_price) >= profit_giveback_pct
            ):
                exit_reason = "profit_giveback"
            # 4. MA-reversal signal exit (gated by min_hold_bars)
            elif sell_signal and held >= min_hold_bars:
                exit_reason = "signal_exit"

            if exit_reason:
                _close_slot(slot, timestamp, close, exit_reason, slot_idx)

        # --------------------------------------------------------------
        # SCAN BAR — assign tracked_symbol to every empty slot and
        # opportunistically enter if score > 0 and no sell signal.
        # Mirrors the single-position sim's "regime entry on switch".
        # Between scan bars, tracked_symbol is sticky (see ENTRY below).
        # --------------------------------------------------------------
        is_scan_bar = (bar_idx % scan_interval_bars == 0)
        if is_scan_bar:
            ranked_list = rank_universe(universe_signals, timestamp)
            top_symbol = ranked_list[0][0] if ranked_list else None
            ranking_snap = snapshot(universe_signals, timestamp)
            for _, rank_row in ranking_snap.iterrows():
                ranking_rows.append({
                    "scan_timestamp": timestamp,
                    "symbol": rank_row["symbol"],
                    "score": rank_row["score"],
                    "selected": rank_row["symbol"] == top_symbol,
                })

            # Re-assign tracked_symbol for every empty slot (open slots
            # keep their current symbol — we never rotate mid-position).
            # Track which symbols are already claimed (held or tracked by
            # other slots) so slots get distinct targets.  Remember the
            # old tracked_symbol per slot so we can fire the "regime entry
            # on switch" opportunistic entry only when it actually changed.
            claimed: set[str] = set()
            for s in slots:
                if s.is_open and s.symbol:
                    claimed.add(s.symbol)

            prev_tracked: dict[int, str | None] = {}
            for slot_idx, slot in enumerate(slots):
                if slot.is_open:
                    continue
                prev_tracked[slot_idx] = slot.tracked_symbol
                slot.tracked_symbol = None
                for candidate_sym, candidate_score in ranked_list:
                    if candidate_sym in claimed:
                        continue
                    if candidate_score < min_score:
                        break
                    slot.tracked_symbol = candidate_sym
                    claimed.add(candidate_sym)
                    break

            # Opportunistic scan-bar entry — fires ONLY when tracked_symbol
            # just changed for this slot (mirrors single-position sim's
            # `if best != active_symbol` gate).  Avoids spurious re-entries
            # every scan cycle when the top pick is stable.
            if not in_open_buffer and not past_entry_cutoff:
                equity_now = _current_equity(timestamp)
                for slot_idx, slot in enumerate(slots):
                    if slot.is_open or slot.tracked_symbol is None:
                        continue
                    if prev_tracked.get(slot_idx) == slot.tracked_symbol:
                        continue  # no switch, wait for buy_signal path
                    sym = slot.tracked_symbol
                    score_lookup = next((s for (t, s) in ranked_list if t == sym),
                                        float("-inf"))
                    if score_lookup <= 0:
                        continue
                    if timestamp not in universe_signals[sym].index:
                        continue
                    row_c = universe_signals[sym].loc[timestamp]
                    if bool(row_c.get("sell_signal", False)):
                        continue
                    price_c = float(row_c["Close"])
                    if _open_slot(slot, slot_idx, timestamp, sym,
                                  price_c, bar_idx, equity_now):
                        if verbose:
                            print(f"  [{timestamp}] slot{slot_idx} → "
                                  f"{sym:<5s} score={score_lookup:.5f} (scan)")

        # --------------------------------------------------------------
        # ENTRY on EVERY bar (not just scan bars) — fires when the
        # slot's tracked_symbol has a live buy_signal.  Sticky between
        # scans, so we don't chase 1-min ranking flips.
        # --------------------------------------------------------------
        if not in_open_buffer and not past_entry_cutoff:
            equity_now = _current_equity(timestamp)
            for slot_idx, slot in enumerate(slots):
                if slot.is_open or slot.tracked_symbol is None:
                    continue
                sym = slot.tracked_symbol
                if timestamp not in universe_signals[sym].index:
                    continue
                row_c = universe_signals[sym].loc[timestamp]
                if not bool(row_c.get("buy_signal", False)):
                    continue
                price_c = float(row_c["Close"])
                if _open_slot(slot, slot_idx, timestamp, sym,
                              price_c, bar_idx, equity_now):
                    if verbose:
                        print(f"  [{timestamp}] slot{slot_idx} → "
                              f"{sym:<5s} (buy_sig)")

        # --------------------------------------------------------------
        # Equity snapshot for this bar
        # --------------------------------------------------------------
        equity_now = _current_equity(timestamp)
        open_syms = ",".join(s.symbol for s in slots if s.is_open and s.symbol) or ""
        # Opportunistically refresh last_valid_close for bookkeeping
        for s in slots:
            if s.is_open and s.symbol and timestamp in universe_signals[s.symbol].index:
                last_valid_close[s.symbol] = float(universe_signals[s.symbol].loc[timestamp, "Close"])

        equity_rows.append({
            "date": timestamp,
            "active_symbol": open_syms,
            "close": float("nan"),  # not meaningful for multi-position
            "cash": cash,
            "shares": sum(s.shares for s in slots),
            "equity": equity_now,
        })

    # ----------------------------------------------------------------------
    # Force-close every open slot at session end
    # ----------------------------------------------------------------------
    if equity_rows:
        last_ts = equity_rows[-1]["date"]
        for slot_idx, slot in enumerate(slots):
            if not slot.is_open or slot.symbol is None:
                continue
            last_close = last_valid_close.get(slot.symbol, slot.entry_price or 0.0)
            _close_slot(slot, last_ts, last_close, "forced_end", slot_idx)
        equity_rows[-1].update({
            "cash": cash,
            "shares": 0,
            "equity": cash,
            "active_symbol": "",
        })

    return trades, equity_rows, ranking_rows

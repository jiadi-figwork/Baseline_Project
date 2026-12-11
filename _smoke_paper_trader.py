"""Smoke-test the live paper trader's state machine against the backtest.

Stubs out the alpaca-py module so imports resolve, instantiates the
ScannerPaperTrader without network, and drives its per-bar _process_bar()
in chronological order over one day's prepared signals.  Then runs the
same day through _run_scanner_sim() and compares the trade log.

If the live state machine is a faithful translation of _run_scanner_sim,
the trades produced by both paths are byte-identical.  Any diff means a
bug in the translation.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

# ---------------------------------------------------------------------------
# Stub alpaca-py before the paper-trader module is imported
# ---------------------------------------------------------------------------
for name in [
    "alpaca",
    "alpaca.data",
    "alpaca.data.historical",
    "alpaca.data.requests",
    "alpaca.data.timeframe",
    "alpaca.trading",
    "alpaca.trading.client",
    "alpaca.trading.requests",
    "alpaca.trading.enums",
]:
    sys.modules[name] = types.ModuleType(name)

# Populate the attributes the paper trader imports by name.
sys.modules["alpaca.data.historical"].StockHistoricalDataClient = MagicMock
sys.modules["alpaca.data.requests"].StockBarsRequest = MagicMock

tf_mod = sys.modules["alpaca.data.timeframe"]


class _TimeFrame:  # pragma: no cover — stub
    def __init__(self, amount, unit):
        self.amount = amount
        self.unit = unit


class _TFUnit:
    Minute = "Min"
    Hour = "Hour"
    Day = "Day"


tf_mod.TimeFrame = _TimeFrame
tf_mod.TimeFrameUnit = _TFUnit
sys.modules["alpaca.trading.client"].TradingClient = MagicMock
sys.modules["alpaca.trading.requests"].MarketOrderRequest = MagicMock


class _OrderSide:
    BUY = type("BUY", (), {"name": "BUY"})()
    SELL = type("SELL", (), {"name": "SELL"})()


class _TIF:
    DAY = "day"


sys.modules["alpaca.trading.enums"].OrderSide = _OrderSide
sys.modules["alpaca.trading.enums"].TimeInForce = _TIF

# Provide dummy env for _require_env (the class actually instantiates them)
import os
os.environ.setdefault("ALPACA_API_KEY", "dummy")
os.environ.setdefault("ALPACA_SECRET_KEY", "dummy")

# ---------------------------------------------------------------------------
# Now safe to import everything
# ---------------------------------------------------------------------------
import pandas as pd

sys.path.insert(0, "src")
from quantbot.config import load_config
from run_ytd_universe_scanner import (
    _find_csv,
    _load_symbol_data,
    _slice_day,
    RTH_START,
    RTH_END,
)
from src.quantbot.strategy import prepare_signals
from run_scanner_backtest import _run_scanner_sim

import run_scanner_paper_trader as live_mod


def _build_universe_signals(symbols, data_dir, trade_date, strat_cfg):
    """Replicate _run_one_day's signal preparation."""
    rth_start = trade_date + RTH_START
    rth_end = trade_date + RTH_END
    universe_signals = {}
    for s in symbols:
        df = _load_symbol_data(_find_csv(Path(data_dir), s))
        day_df = _slice_day(df, trade_date)
        if day_df.empty:
            continue
        sig = prepare_signals(day_df, strat_cfg)
        exec_sig = sig.loc[(sig.index >= rth_start) & (sig.index <= rth_end)].copy()
        if exec_sig.empty:
            continue
        universe_signals[s] = exec_sig
    return universe_signals


def run_backtest_trades(universe_signals, bt, strat):
    trades, equity_rows, _ = _run_scanner_sim(
        universe_signals=universe_signals,
        initial_cash=float(bt["initial_cash"]),
        position_size_pct=float(bt["position_size_pct"]),
        commission_pct=float(bt["commission_pct"]),
        stop_loss_pct=float(strat.get("stop_loss_pct", 0.0)),
        take_profit_pct=float(strat.get("take_profit_pct", 0.0)),
        scan_interval_bars=int(strat.get("scan_interval_bars", 10)),
        min_score=float(strat.get("min_score_threshold", 0.0)),
        open_buffer_bars=int(strat.get("open_buffer_bars", 30)),
        min_hold_bars=int(strat.get("min_hold_bars", 15)),
        allow_mid_position_switch=bool(strat.get("allow_mid_position_switch", False)),
        entry_cutoff_bars=int(strat.get("entry_cutoff_bars", 0)),
        profit_giveback_pct=float(strat.get("profit_giveback_pct", 0.0)),
        giveback_min_hold_bars=int(strat.get("giveback_min_hold_bars", 0)),
        score_column=str(strat.get("score_column", "ma_gap_cumsum")),
    )
    return trades, equity_rows


def run_live_trades(cfg, universe_signals, trade_date, universe):
    # Force pct-based sizing for 1:1 comparison with backtest (config has qty:1
    # for cautious paper testing, which differs from backtest's cash-based sizing).
    cfg = {**cfg, "paper_trading": {**(cfg.get("paper_trading") or {}), "qty": 0}}
    trader = live_mod.ScannerPaperTrader(
        cfg=cfg,
        universe=universe,
        submit_order=False,
        log_dir=Path("/tmp/_smoke_paper"),
    )
    # Walk bars in chronological order exactly like the backtest
    all_ts = sorted({ts for df in universe_signals.values() for ts in df.index})
    for ts in all_ts:
        bar_idx = trader._bar_idx(ts, trade_date)
        if bar_idx < 0:
            continue
        trader._process_bar(bar_idx, ts, universe_signals)
    # EOD flatten, mirroring run_one_session end behavior
    if trader.state.shares > 0 and trader.state.active_symbol:
        last_close = trader.state.last_valid_close.get(trader.state.active_symbol)
        if last_close:
            trader._close_position(
                trade_date + RTH_END, last_close, "forced_end",
            )
    return trader.state.trades, trader.state.equity


def _norm(trades):
    """Project to comparable tuples."""
    out = []
    for t in trades:
        out.append((
            pd.Timestamp(t["date"]),
            t["symbol"],
            t["side"],
            round(float(t["price"]), 6),
            int(t["shares"]),
            t["reason"],
        ))
    return out


def main():
    cfg = load_config("config.yaml")
    strat = cfg["strategy"]
    bt = cfg["backtest"]
    universe = ["XLK", "XLE", "XLV", "XLY", "GLD", "TLT"]

    # Pick a few trading days across the YTD — one from H1 chop, one from H2 trend, one recent
    for trade_date in [
        pd.Timestamp("2026-01-16"),
        pd.Timestamp("2026-03-15"),
        pd.Timestamp("2026-04-15"),
    ]:
        universe_signals = _build_universe_signals(
            universe, "data/market_data_2026_ytd", trade_date, strat,
        )
        if not universe_signals:
            print(f"[{trade_date.date()}] no data, skipping")
            continue

        bt_trades, bt_eq = run_backtest_trades(universe_signals, bt, strat)
        live_trades, live_eq = run_live_trades(cfg, universe_signals, trade_date, universe)

        bt_norm = _norm(bt_trades)
        live_norm = _norm(live_trades)

        match = bt_norm == live_norm
        print(f"[{trade_date.date()}] backtest={len(bt_trades)} trades, "
              f"live={len(live_trades)} trades, match={match}")
        if not match:
            print("  DIFF:")
            for i, (b, l) in enumerate(zip(bt_norm, live_norm)):
                if b != l:
                    print(f"    trade {i}: bt={b}   live={l}")
            extra_bt = bt_norm[len(live_norm):]
            extra_live = live_norm[len(bt_norm):]
            if extra_bt:
                print(f"  backtest extra: {extra_bt}")
            if extra_live:
                print(f"  live extra:     {extra_live}")
            return 1

        # Also compare final equity (should match since trades match)
        bt_final = bt_eq[-1]["equity"] if bt_eq else bt["initial_cash"]
        live_final = live_eq[-1]["equity"] if live_eq else bt["initial_cash"]
        if abs(bt_final - live_final) > 1e-6:
            print(f"  EQUITY MISMATCH: bt={bt_final:.4f} vs live={live_final:.4f}")
            return 1
        print(f"  final equity both = ${bt_final:.4f}")

    print("\nAll days matched — live state machine is a faithful copy of _run_scanner_sim.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""stage6_paper.py — Alpaca paper-trading harness for the Stage 5d strategy.

Runs the LiveInferenceEngine against Alpaca's paper account.

Loop:
  Every minute at :05 seconds (giving Alpaca time to publish the just-closed bar):
    1. Poll Alpaca for the last completed 1-min bar of every universe symbol
    2. Ingest bars into the engine
    3. Call engine.decide(current_bar_ts)
    4. For each decision:
        - action="enter": place a MARKET BUY at latest price, register position
        - action="exit":  place a MARKET SELL, register exit + feed sizer
        - action="skip":  log reason
    5. Persist state (open positions + sizer state) to disk

State persistence supports restart: on start, load the pickle and resume
where we left off.  Combined with the idempotent bar-ingest, this makes
crash-safe operation possible.

USAGE
-----
    export ALPACA_API_KEY=your_key
    export ALPACA_SECRET_KEY=your_secret
    python3 stage6_paper.py           # runs indefinitely until Ctrl+C
    python3 stage6_paper.py --dry-run # scores + logs but places no orders
    python3 stage6_paper.py --once    # single loop iteration (for testing)

REQUIREMENTS
    - alpaca-py installed
    - ALPACA_API_KEY / ALPACA_SECRET_KEY set
    - Trained models available (script re-fits from feature matrix on startup)
    - Universe = same 50 symbols as backtest
"""
from __future__ import annotations
import argparse
import json
import os
import pickle
import signal
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from run_dynamic_intraday import STOCKS_50_BY_ADV  # noqa: E402
from stage6_engine import (  # noqa: E402
    LiveInferenceEngine, StrategyConfig, Decision, RTH_OPEN_MIN, RTH_CLOSE_MIN,
)


EXCHANGE_TZ = "America/New_York"


# ---------------------------------------------------------------------------
def _require_env(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        raise SystemExit(f"Missing env var {name}.  Set ALPACA_API_KEY + ALPACA_SECRET_KEY.")
    return v


def _now_ny() -> pd.Timestamp:
    return pd.Timestamp.now(tz=EXCHANGE_TZ)


def _is_rth_now() -> bool:
    now = _now_ny()
    if now.weekday() >= 5:  # weekend
        return False
    m = now.hour * 60 + now.minute
    return RTH_OPEN_MIN <= m <= RTH_CLOSE_MIN


# ---------------------------------------------------------------------------
def _fit_models():
    """Refit v3b/v4b/v3x/v4x on Stage 5d training split (2023-24)."""
    from stage5_audit import load_triggers_xs
    from quantbot.features import FEATURE_COLS as BASE_FEATURES
    from train_and_backtest_xs import fit_pair_xs, FEATURE_COLS_XS
    print("Loading feature matrix and fitting super-ensemble…")
    df = load_triggers_xs(REPO / "results/feature_matrix_v1/triggers_with_xs.pkl.gz")
    tr_b = df.loc[(df["year"].isin(["2023","2024"])) & (df["ret_5"] >= 0.0075)]
    tr_s = df.loc[(df["year"].isin(["2023","2024"])) & (df["ret_5"] >= 0.01)]
    v3b, v4b = fit_pair_xs(tr_b, tr_s, BASE_FEATURES)
    v3x, v4x = fit_pair_xs(tr_b, tr_s, FEATURE_COLS_XS)
    print("  models trained")
    return v3b, v4b, v3x, v4x


# ---------------------------------------------------------------------------
class AlpacaClient:
    """Thin wrapper around alpaca-py's REST clients."""

    def __init__(self, feed: str = "iex"):
        self.feed = feed
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.trading.client import TradingClient
        api = _require_env("ALPACA_API_KEY")
        sec = _require_env("ALPACA_SECRET_KEY")
        self.data = StockHistoricalDataClient(api, sec)
        self.trade = TradingClient(api, sec, paper=True)

    def latest_bars(self, symbols: list[str], lookback_min: int = 90
                      ) -> dict[str, pd.DataFrame]:
        """Fetch the last N minutes of bars for each symbol.
        Returns dict {sym: DataFrame indexed by NY-naive timestamp with OHLCV}."""
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        end = pd.Timestamp.now(tz="UTC")
        start = end - pd.Timedelta(minutes=lookback_min + 5)
        req = StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=TimeFrame(1, TimeFrameUnit.Minute),
            start=start.to_pydatetime(),
            end=end.to_pydatetime(),
            feed=self.feed,
        )
        bars = self.data.get_stock_bars(req).df
        if bars.empty:
            return {}
        out = {}
        # Alpaca returns MultiIndex (symbol, timestamp)
        if isinstance(bars.index, pd.MultiIndex):
            for sym in symbols:
                if sym in bars.index.get_level_values(0):
                    d = bars.xs(sym).copy()
                    d = d.rename(columns={
                        "open":"Open","high":"High","low":"Low",
                        "close":"Close","volume":"Volume"})
                    d.index = pd.to_datetime(d.index, utc=True).tz_convert(
                                    EXCHANGE_TZ).tz_localize(None)
                    out[sym] = d[["Open","High","Low","Close","Volume"]]
        return out

    def get_position(self, sym: str) -> int:
        try:
            p = self.trade.get_open_position(sym)
            return int(float(p.qty))
        except Exception:
            return 0

    def get_equity(self) -> float:
        acct = self.trade.get_account()
        return float(acct.equity)

    def submit_market(self, sym: str, qty: int, side: str) -> Any:
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        req = MarketOrderRequest(
            symbol=sym, qty=qty,
            side=(OrderSide.BUY if side == "buy" else OrderSide.SELL),
            time_in_force=TimeInForce.DAY)
        return self.trade.submit_order(order_data=req)


# ---------------------------------------------------------------------------
class PaperRunner:
    """Bridges the engine and Alpaca."""

    def __init__(self, engine: LiveInferenceEngine, client: AlpacaClient,
                  target_notional_per_slot: float = 5000.0,
                  dry_run: bool = False,
                  state_path: Path | None = None):
        self.engine = engine
        self.client = client
        self.notional = target_notional_per_slot
        self.dry_run = dry_run
        self.state_path = state_path or (REPO / "results/stage6_state/paper_state.pkl")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.trade_log: list[dict] = []
        self.last_bar_ts: pd.Timestamp | None = None
        # Restore prior state if present
        if self.state_path.exists():
            self._restore()

    def _restore(self):
        try:
            with self.state_path.open("rb") as f:
                snap = pickle.load(f)
            self.engine.restore_state(snap.get("engine", {}))
            self.trade_log = snap.get("trade_log", [])
            print(f"→ restored state: {len(self.engine.open_positions)} open, "
                  f"{len(self.engine.sizer_recent)} sizer records, "
                  f"{len(self.trade_log)} trade log entries")
        except Exception as e:
            print(f"  ! could not restore state: {e}")

    def _persist(self):
        snap = {"engine": self.engine.snapshot_state(),
                 "trade_log": self.trade_log,
                 "last_bar_ts": str(self.last_bar_ts) if self.last_bar_ts else None}
        with self.state_path.open("wb") as f:
            pickle.dump(snap, f)

    # ------------------------------------------------------------
    def step(self) -> bool:
        """One iteration: poll bars → ingest → decide → execute → persist.
        Returns True if a new bar was found and processed."""
        # 1. Fetch latest bars for all universe symbols + SPY
        syms = list(self.engine.universe) + ["SPY"]
        bars = self.client.latest_bars(syms, lookback_min=90)
        if not bars:
            return False

        # 2. Determine the latest COMPLETED bar timestamp (common to most symbols)
        latest_ts_per_sym = {}
        for sym, df in bars.items():
            if not df.empty:
                latest_ts_per_sym[sym] = df.index.max()
        if not latest_ts_per_sym:
            return False
        ts = max(latest_ts_per_sym.values())
        if self.last_bar_ts is not None and ts <= self.last_bar_ts:
            return False  # not a new bar yet

        # 3. Ingest every bar available in each symbol's history
        for sym, df in bars.items():
            for bar_ts, row in df.iterrows():
                self.engine.ingest_bar(sym, bar_ts,
                                          {"Open": row["Open"], "High": row["High"],
                                           "Low": row["Low"], "Close": row["Close"],
                                           "Volume": row["Volume"]})

        # 4. Decide
        decisions = self.engine.decide(ts)
        for d in decisions:
            self._act(d)

        # 5. Persist state and log
        self.last_bar_ts = ts
        self._persist()
        print(f"[{_now_ny().strftime('%H:%M:%S')}] bar={ts}  "
              f"decisions={len(decisions)}  open={len(self.engine.open_positions)}  "
              f"sizer_history={len(self.engine.sizer_recent)}")
        return True

    def _act(self, d: Decision):
        if d.action == "enter":
            entry_price = float(d.notes["entry_price"])
            qty = max(1, int(self.notional * d.size_mult / entry_price))
            print(f"  ENTER {d.symbol}  score={d.score:.3f}  "
                  f"size_mult={d.size_mult:.2f}  qty={qty}  px={entry_price:.2f}")
            if not self.dry_run:
                try:
                    self.client.submit_market(d.symbol, qty, "buy")
                except Exception as e:
                    print(f"    ! order failed: {e}")
                    return
            self.engine.register_entry(
                d.symbol, d.timestamp, entry_price,
                d.notes["target_px"], d.notes["stop_px"],
                pd.Timestamp(d.notes["deadline_ts"]), d.size_mult,
                entry_qty=qty)
            self.trade_log.append({
                "action": "enter", "symbol": d.symbol,
                "ts": str(d.timestamp),
                "entry_price": entry_price, "qty": qty,
                "score": d.score, "size_mult": d.size_mult,
            })
        elif d.action == "exit":
            pos = self.engine.open_positions.get(d.symbol)
            if pos is None:
                return
            exit_price = float(d.notes["exit_price"])
            qty = int(pos.entry_qty) if pos.entry_qty else 0
            # Fallback if we lost qty knowledge — poll Alpaca
            if qty == 0 and not self.dry_run:
                qty = self.client.get_position(d.symbol)
            print(f"  EXIT  {d.symbol}  reason={d.reason}  px={exit_price:.2f}  qty={qty}")
            if not self.dry_run and qty > 0:
                try:
                    self.client.submit_market(d.symbol, qty, "sell")
                except Exception as e:
                    print(f"    ! close failed: {e}")
            net = self.engine.register_exit(
                d.symbol, d.timestamp, exit_price, d.reason)
            self.trade_log.append({
                "action": "exit", "symbol": d.symbol,
                "ts": str(d.timestamp),
                "exit_price": exit_price, "qty": qty,
                "reason": d.reason, "net_ret": net,
            })
        elif d.action == "skip":
            # No-op; just log
            self.trade_log.append({
                "action": "skip", "symbol": d.symbol,
                "ts": str(d.timestamp),
                "reason": d.reason, "score": d.score,
            })

    # ------------------------------------------------------------
    def run_forever(self, poll_seconds: int = 30):
        """Main loop.  Polls Alpaca every poll_seconds; exits on Ctrl+C."""
        print(f"\nStarting paper-trade loop  (poll every {poll_seconds}s)")
        print(f"  dry_run={self.dry_run}  notional=${self.notional:.0f}/slot")
        print(f"  universe={len(self.engine.universe)} symbols  "
              f"K={self.engine.cfg.k_max}")

        stopping = False
        def _handle_sig(sig, frame):
            nonlocal stopping
            stopping = True
            print("\n[Ctrl+C] Stopping after current iteration…")
        signal.signal(signal.SIGINT, _handle_sig)
        signal.signal(signal.SIGTERM, _handle_sig)

        while not stopping:
            try:
                if _is_rth_now():
                    self.step()
                else:
                    now = _now_ny()
                    print(f"[{now.strftime('%H:%M:%S')}] outside RTH — sleeping")
            except Exception as e:
                print(f"  ! iteration failed: {e}")
            time.sleep(poll_seconds)
        self._persist()
        print("Shut down cleanly.")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run",  action="store_true",
                     help="Score + log but never submit orders")
    ap.add_argument("--once",     action="store_true",
                     help="Single iteration then exit (for testing)")
    ap.add_argument("--poll",     type=int, default=30,
                     help="Poll interval seconds (default 30)")
    ap.add_argument("--notional", type=float, default=5000.0,
                     help="Target dollar notional per slot at size=1.0 (default $5000)")
    ap.add_argument("--feed",     default="iex", choices=["iex", "sip"])
    args = ap.parse_args()

    cfg = StrategyConfig()
    v3b, v4b, v3x, v4x = _fit_models()
    engine = LiveInferenceEngine(cfg, v3b, v4b, v3x, v4x,
                                    universe=STOCKS_50_BY_ADV)
    client = AlpacaClient(feed=args.feed)
    runner = PaperRunner(engine, client,
                            target_notional_per_slot=args.notional,
                            dry_run=args.dry_run)

    print(f"\nAccount equity: ${client.get_equity():,.2f}")
    print(f"Sizer floor={cfg.sizer.floor}  ceiling={cfg.sizer.ceiling}  "
          f"window={cfg.sizer.window}")

    if args.once:
        runner.step()
    else:
        runner.run_forever(poll_seconds=args.poll)


if __name__ == "__main__":
    main()

"""xs_ma_area_paper.py — live paper-trade harness for XS MA-area v2.

Mirrors the entry/exit logic of run_xs_ma_area_v2._run_one_day but operates
on a *live* feed.  Fetches recent 1-min bars from Alpaca every poll cycle,
recomputes indicators across the universe, evaluates fresh_edge candidates,
manages held positions through hard_stop / give_back / cross_down / EOD.

Two modes (default: dry-run):
  --dry-run       (default) log all decisions; do NOT submit any orders
  --submit-orders                actually submit market orders to Alpaca paper

Positions are sized as fractions of *current account equity*, using the
slot_weights from the config.  Slot 0 (largest area) gets the biggest weight.

Required env vars (set before running):
    ALPACA_API_KEY      Your Alpaca paper API key
    ALPACA_SECRET_KEY   Your Alpaca paper secret

Quick start:
    cd ~/.../Trade
    pip install alpaca-py pandas numpy pyyaml      # one-time
    export ALPACA_API_KEY=...
    export ALPACA_SECRET_KEY=...

    # Dry-run smoke test against today's market (no orders submitted)
    python3 xs_ma_area_paper.py --config config_xs_ma_area_v2.yaml \\
        --dry-run --once

    # Live paper trade for the full session (loops at 1-min cadence)
    python3 xs_ma_area_paper.py --config config_xs_ma_area_v2.yaml \\
        --submit-orders --loop

The harness is idle when the market is closed and "kicks in" automatically
when RTH begins.  Safe to start the night before — see CRON.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

ET = ZoneInfo("America/New_York")
RTH_OPEN  = (9, 30)    # 9:30 ET
RTH_CLOSE = (16, 0)    # 16:00 ET

REPO = Path(__file__).resolve().parent
STATE_DIR = REPO / "state"
LOG_DIR   = REPO / "logs"
STATE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def _setup_logger() -> logging.Logger:
    log_path = LOG_DIR / f"paper_{datetime.now(ET).strftime('%Y%m%d')}.log"
    logger = logging.getLogger("xs_paper")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                             datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
@dataclass
class HeldPosition:
    symbol: str
    slot: int
    weight: float                  # fraction of equity at entry
    entry_ts: str                  # ISO 8601
    entry_price: float
    qty: float
    entry_index: float
    entry_area: float
    high_since_entry: float
    stop_pct: float                # locked at entry
    trail_act_pct: float           # locked at entry
    atr_pct_at_entry: float


@dataclass
class State:
    trade_date: str = ""
    held: list[HeldPosition] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "State":
        if not path.exists():
            return cls()
        d = json.loads(path.read_text())
        return cls(
            trade_date=d.get("trade_date", ""),
            held=[HeldPosition(**h) for h in d.get("held", [])],
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({
            "trade_date": self.trade_date,
            "held": [asdict(h) for h in self.held],
        }, indent=2))


# ---------------------------------------------------------------------------
# Indicators (mirrors run_xs_ma_area_v2._build_indicators)
# ---------------------------------------------------------------------------
def build_indicators(bars: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Bars must have Close, High, Low columns indexed by timestamp."""
    close = bars["close"].astype(float)
    high  = bars["high"].astype(float)
    low   = bars["low"].astype(float)
    f = int(cfg["ma_fast"]); s = int(cfg["ma_slow"])

    ema_fast = close.ewm(span=f, adjust=False).mean()
    ema_slow = close.ewm(span=s, adjust=False).mean()
    ema_above = ema_fast > ema_slow
    above_prev = ema_above.shift(1, fill_value=False)
    fresh_cross = ema_above & ~above_prev
    cross_down_edge = (~ema_above) & above_prev

    index_pct = (ema_fast - ema_slow) / close * 100.0
    group_key = fresh_cross.cumsum()
    masked = index_pct.where(ema_above, 0.0)
    area_pct = masked.groupby(group_key).cumsum()
    area_pct = area_pct.where(ema_above, 0.0)

    # ATR
    prev_c = close.shift(1)
    tr = pd.concat([high - low,
                    (high - prev_c).abs(),
                    (low  - prev_c).abs()], axis=1).max(axis=1)
    W = max(2, int(cfg.get("atr_window_bars", 30)))
    atr = tr.rolling(W, min_periods=W).mean()
    atr_pct = (atr / close * 100.0).fillna(0.0)

    sig = (ema_above
            & (index_pct > cfg["idx_threshold"])
            & (area_pct  > cfg["area_threshold"]))
    sig_prev = sig.shift(1, fill_value=False)
    fresh_edge = sig & ~sig_prev

    return pd.DataFrame({
        "close": close, "high": high, "low": low,
        "ema_fast": ema_fast, "ema_slow": ema_slow,
        "ema_above": ema_above,
        "index_pct": index_pct, "area_pct": area_pct,
        "atr_pct": atr_pct,
        "fresh_edge": fresh_edge,
        "cross_down_edge": cross_down_edge,
    })


# ---------------------------------------------------------------------------
# Alpaca abstraction
# ---------------------------------------------------------------------------
class AlpacaBroker:
    """Thin wrapper around alpaca-py.  All env-var lookups happen here."""

    def __init__(self, paper: bool = True):
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.trading.client import TradingClient
        api = os.environ["ALPACA_API_KEY"]
        sec = os.environ["ALPACA_SECRET_KEY"]
        self.data = StockHistoricalDataClient(api, sec)
        self.trade = TradingClient(api, sec, paper=paper)

    def get_minute_bars(self, symbols: list[str], start: datetime, end: datetime,
                          feed: str = "iex") -> dict[str, pd.DataFrame]:
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
        req = StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=TimeFrame(1, TimeFrameUnit.Minute),
            start=start, end=end, feed=feed,
        )
        bars = self.data.get_stock_bars(req)
        out: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            df = bars.df.loc[sym] if sym in bars.df.index.get_level_values(0) else None
            if df is None or df.empty:
                continue
            df = df.copy()
            df.index = pd.to_datetime(df.index).tz_convert(ET).tz_localize(None)
            df = df.rename(columns={"open":"open","high":"high","low":"low",
                                      "close":"close","volume":"volume"})
            out[sym] = df
        return out

    def equity(self) -> float:
        acct = self.trade.get_account()
        return float(acct.equity)

    def open_positions(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for p in self.trade.get_all_positions():
            out[p.symbol] = {
                "qty": float(p.qty),
                "avg_entry_price": float(p.avg_entry_price),
                "market_value": float(p.market_value),
            }
        return out

    def submit_market(self, symbol: str, qty: float, side: str) -> dict[str, Any]:
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        req = MarketOrderRequest(
            symbol=symbol,
            qty=abs(qty),
            side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
        )
        order = self.trade.submit_order(req)
        return {"id": str(order.id), "status": str(order.status)}


# ---------------------------------------------------------------------------
# Strategy step (one cycle of "what to do right now")
# ---------------------------------------------------------------------------
def step(state: State, broker: AlpacaBroker, cfg: dict[str, Any], now: datetime,
         dry_run: bool, log: logging.Logger) -> None:
    universe: list[str] = cfg["symbols"]
    end = now
    # Pull enough lookback for indicators to be warm: ma_slow + atr_window + buffer
    lookback_min = int(cfg["ma_slow"]) + int(cfg.get("atr_window_bars", 30)) + 60
    start = end - timedelta(minutes=max(lookback_min, 90))
    bars = broker.get_minute_bars(universe,
                                    start.astimezone(timezone.utc),
                                    end.astimezone(timezone.utc))

    sym_stack: dict[str, pd.DataFrame] = {}
    for sym in universe:
        if sym not in bars or len(bars[sym]) < int(cfg["ma_slow"]) + 5:
            continue
        sym_stack[sym] = build_indicators(bars[sym], cfg)
    if not sym_stack:
        log.info("no symbol bars yet (warmup); skipping")
        return

    # Latest bar timestamp shared across symbols (use the most-recent close)
    latest_ts = max(df.index.max() for df in sym_stack.values())
    log.info(f"[step] now={now:%H:%M:%S} latest_bar={latest_ts:%H:%M} "
             f"universe={len(sym_stack)} held={len(state.held)}")

    cutoff_min = int(cfg.get("exit_minute_of_day", 955))
    cutoff_h, cutoff_m = divmod(cutoff_min, 60)
    cutoff_dt = now.replace(hour=cutoff_h, minute=cutoff_m, second=0, microsecond=0)

    # ---- 1. EOD flatten ----
    if now >= cutoff_dt:
        for pos in list(state.held):
            cur = float(sym_stack[pos.symbol].loc[latest_ts, "close"]) \
                  if pos.symbol in sym_stack else pos.entry_price
            _close_position(pos, "time_cutoff", cur, broker, state, dry_run, log)
        return

    # ---- 2. Update high_since_entry, then exit checks ----
    for pos in list(state.held):
        if pos.symbol not in sym_stack:
            continue
        df = sym_stack[pos.symbol]
        cur_high = float(df["high"].iloc[-1])
        cur_close = float(df["close"].iloc[-1])
        if cur_high > pos.high_since_entry:
            pos.high_since_entry = cur_high

        # Hard stop
        if cur_close < pos.entry_price * (1.0 - pos.stop_pct / 100.0):
            _close_position(pos, "hard_stop", cur_close, broker, state, dry_run, log)
            continue
        # Delayed give-back trail
        if pos.high_since_entry >= pos.entry_price * (1.0 + pos.trail_act_pct / 100.0):
            trail_level = (pos.entry_price + pos.high_since_entry) / 2.0
            if cur_close < trail_level:
                _close_position(pos, "give_back", cur_close, broker, state, dry_run, log)
                continue
        # MA cross-down
        if bool(df["cross_down_edge"].iloc[-1]):
            _close_position(pos, "cross_down", cur_close, broker, state, dry_run, log)
            continue

    # ---- 3. New entries (after warmup) ----
    if len(state.held) >= int(cfg["k_max"]):
        return
    candidates = []
    held_syms = {p.symbol for p in state.held}
    for sym, df in sym_stack.items():
        if sym in held_syms:
            continue
        last = df.iloc[-1]
        if not bool(last["fresh_edge"]):
            continue
        a = float(last["area_pct"]); ix = float(last["index_pct"])
        if not (np.isfinite(a) and np.isfinite(ix)):
            continue
        if a <= cfg["area_threshold"] or ix <= cfg["idx_threshold"]:
            continue
        candidates.append((sym, a, ix, float(last["close"]), float(last["atr_pct"])))
    if not candidates:
        return
    candidates.sort(key=lambda x: x[1], reverse=True)

    used_slots = {p.slot for p in state.held}
    free_slots = sorted(set(range(int(cfg["k_max"]))) - used_slots)
    n_picks = min(len(candidates), int(cfg["k_max"]) - len(state.held))

    for i in range(n_picks):
        sym, a, ix, px, atr = candidates[i]
        if cfg.get("allocation_mode", "cash_fraction") == "slot":
            if i >= len(free_slots):
                break
            slot = free_slots[i]
            weight = float(cfg["slot_weights"][slot])
        else:
            held_w = sum(p.weight for p in state.held)
            avail = max(0.0, 1.0 - held_w)
            if avail <= 1e-9:
                break
            weight = float(cfg.get("allocation_fraction", 0.5)) * avail
            slot = len(state.held)

        # Per-trade locked stop & trail
        if cfg.get("exit_sizing_mode", "fixed") == "atr":
            stop_pct = max(cfg["stop_pct_min"],
                           min(cfg["stop_pct_max"],
                               cfg["stop_atr_mult"] * atr))
            trail_act_pct = max(cfg["trail_activation_pct_min"],
                                min(cfg["trail_activation_pct_max"],
                                    cfg["trail_activation_atr_mult"] * atr))
        else:
            stop_pct = float(cfg["hard_stop_pct"])
            trail_act_pct = float(cfg["trail_activation_pct"])

        equity = broker.equity() if not dry_run else 100_000.0
        notional = equity * weight
        qty = round(notional / px, 4)   # fractional shares OK on Alpaca
        log.info(f"  ENTRY  {sym}  slot={slot}  weight={weight:.3f}  px={px:.4f}  "
                 f"qty={qty}  stop={stop_pct:.2f}%  trail_act={trail_act_pct:.2f}%  "
                 f"area={a:.3f}  idx={ix:.3f}  atr={atr:.4f}")
        if not dry_run:
            res = broker.submit_market(sym, qty, "buy")
            log.info(f"    submitted: {res}")
        state.held.append(HeldPosition(
            symbol=sym, slot=slot, weight=weight,
            entry_ts=now.isoformat(), entry_price=px, qty=qty,
            entry_index=ix, entry_area=a,
            high_since_entry=px,
            stop_pct=stop_pct, trail_act_pct=trail_act_pct,
            atr_pct_at_entry=atr,
        ))


def _close_position(pos: HeldPosition, reason: str, exit_px: float,
                     broker: AlpacaBroker, state: State, dry_run: bool,
                     log: logging.Logger) -> None:
    pnl_pct = (exit_px - pos.entry_price) / pos.entry_price * 100.0
    log.info(f"  EXIT   {pos.symbol}  reason={reason}  px={exit_px:.4f}  "
             f"pnl={pnl_pct:+.3f}%  hold_min~={(datetime.now(ET) - pd.Timestamp(pos.entry_ts).tz_convert(ET)).total_seconds()/60:.0f}")
    if not dry_run:
        try:
            res = broker.submit_market(pos.symbol, pos.qty, "sell")
            log.info(f"    submitted: {res}")
        except Exception as e:
            log.error(f"    sell failed: {e}")
    state.held = [p for p in state.held if p.symbol != pos.symbol]


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def in_rth(now: datetime, warmup_min: int) -> bool:
    o = now.replace(hour=RTH_OPEN[0], minute=RTH_OPEN[1] + warmup_min,
                     second=0, microsecond=0)
    c = now.replace(hour=RTH_CLOSE[0], minute=RTH_CLOSE[1],
                     second=0, microsecond=0)
    return o <= now <= c and now.weekday() < 5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true", default=False,
                   help="default; logs decisions, no orders submitted")
    p.add_argument("--submit-orders", dest="dry_run", action="store_false",
                   help="actually submit Alpaca paper orders")
    p.add_argument("--once", action="store_true",
                   help="evaluate one step and exit (skip the wait loop)")
    p.add_argument("--loop", action="store_true",
                   help="continuously poll until 16:00 ET")
    p.add_argument("--poll-seconds", type=int, default=30)
    return p.parse_args()


def flatten_cfg(cfg_raw: dict) -> dict:
    """Flatten the YAML into the keys the strategy step expects."""
    data = cfg_raw.get("data", {}) or {}
    sweep = cfg_raw.get("sweep", {}) or {}
    strat = cfg_raw.get("strategy", {}) or {}
    ma = (sweep.get("ma_pairs") or [[9, 21]])[0]
    return {
        "symbols": data.get("symbols", []),
        "ma_fast": int(ma[0]), "ma_slow": int(ma[1]),
        "idx_threshold":  (sweep.get("idx_thresholds")  or [0.20])[0],
        "area_threshold": (sweep.get("area_thresholds") or [2.0])[0],
        "warmup_minutes":  strat.get("warmup_minutes", 30),
        "exit_minute_of_day": strat.get("exit_minute_of_day", 955),
        "k_max": strat.get("k_max", 4),
        "allocation_mode": strat.get("allocation_mode", "cash_fraction"),
        "slot_weights":    strat.get("slot_weights", [0.50, 0.25, 0.25]),
        "allocation_fraction": strat.get("allocation_fraction", 0.5),
        "exit_sizing_mode": strat.get("exit_sizing_mode", "fixed"),
        "atr_window_bars":  strat.get("atr_window_bars", 30),
        "stop_atr_mult":    strat.get("stop_atr_mult", 8.5),
        "trail_activation_atr_mult": strat.get("trail_activation_atr_mult", 5.5),
        "stop_pct_min":     strat.get("stop_pct_min", 0.10),
        "stop_pct_max":     strat.get("stop_pct_max", 1.50),
        "trail_activation_pct_min": strat.get("trail_activation_pct_min", 0.10),
        "trail_activation_pct_max": strat.get("trail_activation_pct_max", 1.00),
        "hard_stop_pct":           strat.get("hard_stop_pct", 0.5),
        "trail_activation_pct":    strat.get("trail_activation_pct", 1.0),
    }


def main() -> int:
    args = parse_args()
    log = _setup_logger()
    cfg_raw = yaml.safe_load(Path(args.config).read_text())
    cfg = flatten_cfg(cfg_raw)
    if not cfg["symbols"]:
        log.error("config has no symbols listed under data.symbols")
        return 1

    state_path = STATE_DIR / "live_state.json"
    state = State.load(state_path)

    today = datetime.now(ET).date().isoformat()
    if state.trade_date != today:
        if state.held:
            log.warning(f"resetting stale state from {state.trade_date}; "
                        f"{len(state.held)} ghost positions discarded")
        state = State(trade_date=today, held=[])

    broker = AlpacaBroker(paper=True)
    log.info(f"=== xs_ma_area_paper start ===")
    log.info(f" mode={'DRY-RUN' if args.dry_run else 'SUBMIT-ORDERS'}  "
             f"once={args.once}  loop={args.loop}  poll={args.poll_seconds}s")
    log.info(f" universe={cfg['symbols']}")
    log.info(f" ma={cfg['ma_fast']}x{cfg['ma_slow']}  idx>{cfg['idx_threshold']}%  "
             f"area>{cfg['area_threshold']}%·bars  k_max={cfg['k_max']}  "
             f"alloc={cfg['allocation_mode']}")

    def run_one():
        now = datetime.now(ET)
        if not in_rth(now, cfg["warmup_minutes"]):
            log.info(f"outside RTH/warmup window ({now:%H:%M:%S} ET); idle")
            return
        try:
            step(state, broker, cfg, now, args.dry_run, log)
            state.save(state_path)
        except Exception as e:
            log.exception(f"step failed: {e}")

    if args.once:
        run_one()
        return 0

    if not args.loop:
        log.error("specify --once or --loop")
        return 2

    # Loop mode: poll until end of RTH
    while True:
        run_one()
        now = datetime.now(ET)
        end = now.replace(hour=RTH_CLOSE[0], minute=RTH_CLOSE[1],
                           second=0, microsecond=0)
        if now >= end:
            log.info("RTH closed; exiting loop.")
            return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())

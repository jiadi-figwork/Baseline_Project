"""run_xs_ma_area_v2.py — XS MA-cross area gating, exit fixes, dynamic alloc.

v2 corrects three structural issues that gutted v1's edge:

  (a) Hard floor stop, not a unified rule.
      v1 collapsed the "no-progress" stop into the give-back trail, so the
      first tick below entry exited the trade with 50%+ of trades cut at
      median hold = 1 minute.  v2 separates concerns:
        - HARD_STOP_PCT  = 0.5%   absolute floor below entry
        - give-back trail (50% of unrealized gain) only ever runs after
          the trade has cleared TRAIL_ACTIVATION_PCT (+0.3% from entry).

  (b) Bar HIGH tracks high_since_entry, not close.
      v1 used closes, so a winning intra-bar excursion never raised the
      trail level.  v2 uses bar HIGH, matching the user's "highest stock
      price" framing and giving asymmetric trail behaviour (trail only
      moves up).

  (c) Cash-fraction allocation, not fixed slots.
      v1 used (0.50, 0.25, 0.25) by slot, which meant two early entries
      consumed 75% of book regardless of how many later entries fired.
      v2 always allocates ALLOCATION_FRACTION (=0.5) of remaining cash
      per fresh signal, sequentially:
              entry #1 -> 0.500
              entry #2 -> 0.250
              entry #3 -> 0.125
      K_MAX = 3 still caps simultaneous trades.  When a position closes,
      its weight is freed and future entries reuse the larger pool.

ENTRY (per bar, across the universe):
  ema_fast / ema_slow      EMA(fast) / EMA(slow) on close
  index_pct = (ema_fast - ema_slow) / close * 100
  fresh_cross = ema_above & ~ema_above.shift(1)
  area_pct    = cumsum since fresh_cross of index_pct (when ema_above)
                zero when ema_above is False
  signal_active = ema_above & idx>idx_th & area>area_th
  fresh_edge    = signal_active & ~signal_active(t-1)

  Candidates with fresh_edge are ranked by AREA descending and granted
  fractional weight until K_MAX is reached.

EXITS (priority per bar):
  1. EOD flatten at 15:55 ET                       -> "time_cutoff"
  2. Hard stop: close < entry * (1 - HARD_STOP_PCT) -> "hard_stop"
  3. Delayed trail (only if high >= entry*(1+ACT)):
        trail_level = (entry + high)/2
        if close < trail_level                     -> "give_back"
  4. MA cross-down edge                            -> "cross_down"

PORTFOLIO P&L:
  daily_return_pct = sum_over_closed_today(weight * net_pnl_pct)
  No overnight holds.  Compounding across days.

CLI (sweep MA pairs in one call):
  python3 run_xs_ma_area_v2.py --years 2025 2026 \\
      --ma-pairs 5,20 9,21 10,30 \\
      --idx-thresholds 0.10 0.20 \\
      --area-thresholds 2.0 5.0 \\
      --out-dir results/results_xs_ma_area_v2

Or via a YAML config (CLI flags still override config values):

  python3 run_xs_ma_area_v2.py --config config_xs_ma_area_v2.yaml

Outputs (under --out-dir):
  trades_<label>.csv
  daily_<label>.csv
  summary.csv
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from run_dynamic_intraday import (  # noqa: E402
    DATA_DIRS,
    RTH_START,
    RTH_END,
    DEFAULT_COMMISSION_PCT,
    TRADING_DAYS_PER_YEAR,
    STOCKS_50_BY_ADV,
    _load_universe,
    _slice_rth,
)


# Defaults — overridable per-run via YAML config or CLI flag.
ALLOCATION_FRACTION = 0.5
K_MAX = 3
HARD_STOP_PCT = 0.5         # exit if close < entry * (1 - hard_stop_pct/100)
TRAIL_ACTIVATION_PCT = 0.3  # trail arms when high >= entry*(1+trail_activation_pct/100)


@dataclass
class XSAreaConfig:
    label: str
    idx_threshold: float          # min index_pct, % units
    area_threshold: float         # min area_pct, %·bars units
    ma_fast: int = 9
    ma_slow: int = 21
    exit_minute_of_day: int = 15 * 60 + 55
    warmup_minutes: int = 30
    # Per-run-tunable strategy params (defaults track module constants).
    allocation_fraction: float = ALLOCATION_FRACTION
    k_max: int = K_MAX
    # Allocation scheme:
    #   "cash_fraction": legacy; each new entry takes allocation_fraction
    #                    of the unused cash weight (e.g. 0.5 → 0.50/0.25/0.125)
    #   "slot":          fixed weights per ranking slot; the i-th held
    #                    position uses slot_weights[i] regardless of order
    #                    of arrival.  Length of slot_weights must == k_max.
    allocation_mode: str = "cash_fraction"
    slot_weights: tuple[float, ...] = (0.50, 0.25, 0.25)
    # Chop-suppression knobs (all default ON per worst-day analysis).
    # entry_confirmation_bars: require signal_active to be true for N
    #   consecutive bars before fresh_edge fires.  N=1 = legacy behaviour.
    #   N=2 inserts a 1-bar delay that filters single-bar noise crosses.
    entry_confirmation_bars: int = 2
    # symbol_cooldown_min: after a hard_stop on symbol X, block new entries
    #   on X for this many minutes.  0 disables.
    symbol_cooldown_min: int = 30
    # max_stops_per_symbol_per_day: cap hard_stop count per symbol per
    #   trading day; further entries are blocked once reached.  0 disables.
    max_stops_per_symbol_per_day: int = 2
    # Probability-lookup entry gate (optional).
    # proba_threshold: 0.0 disables.  >0 requires predicted_p > threshold
    #   in addition to area_pct / idx_pct conditions.
    # proba_table / proba_edges: runtime objects loaded from disk in main();
    #   leave as defaults — these are not user-editable in YAML.
    proba_threshold: float = 0.0
    proba_table: dict = field(default_factory=dict)   # bucket_key -> hit_rate
    proba_edges: dict = field(default_factory=dict)   # feature -> bin edges
    # Cross-sectional ranking score for picking K candidates per bar.
    #   "area"          (default, legacy) — rank by area_pct desc
    #   "proba"         — rank by predicted_p desc (proba-table required)
    #   "proba_x_area"  — rank by predicted_p × area_pct desc
    ranking_mode: str = "area"
    # Fixed-mode exit params (used when exit_sizing_mode == "fixed").
    hard_stop_pct: float = HARD_STOP_PCT
    trail_activation_pct: float = TRAIL_ACTIVATION_PCT
    # ATR-mode exit params (used when exit_sizing_mode == "atr").
    # On entry, hard_stop_pct = clamp(stop_atr_mult * atr_pct, min, max),
    # and similarly for trail_activation_pct.  Locked at entry — values
    # do not change mid-trade.
    exit_sizing_mode: str = "fixed"          # "fixed" or "atr"
    atr_window_bars: int = 30
    stop_atr_mult: float = 8.5
    trail_activation_atr_mult: float = 5.5
    stop_pct_min: float = 0.10
    stop_pct_max: float = 1.50
    trail_activation_pct_min: float = 0.10
    trail_activation_pct_max: float = 1.00


@dataclass
class XSAreaTrade:
    year: str
    date: str
    symbol: str
    label: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    entry_index: float
    entry_area: float
    high_since_entry: float
    weight: float
    exit_reason: str
    gross_pnl_pct: float
    net_pnl_pct: float
    # Locked-at-entry exit thresholds (always populated; equal cfg values
    # in fixed mode, derived from ATR in atr mode).
    stop_pct: float = 0.0
    trail_act_pct: float = 0.0
    atr_pct_at_entry: float = 0.0
    # Slot assignment (only meaningful when allocation_mode == "slot";
    # otherwise just the order of fill).
    slot: int = -1
    # Predicted probability at entry bar (1.0 if proba gate disabled).
    predicted_p: float = 0.0


# ---------------------------------------------------------------------------
# Per-symbol indicator stack
# ---------------------------------------------------------------------------
def _build_indicators(bars: pd.DataFrame, cfg: XSAreaConfig) -> pd.DataFrame:
    """Indicator columns indexed by bar timestamps:
        close, high, low, ema_fast, ema_slow, ema_above, index_pct, area_pct,
        atr_pct, signal_active, fresh_edge, cross_down_edge.
    """
    close = bars["Close"].astype(float)
    high = bars["High"].astype(float)
    low  = bars["Low"].astype(float)
    ema_fast = close.ewm(span=cfg.ma_fast, adjust=False).mean()
    ema_slow = close.ewm(span=cfg.ma_slow, adjust=False).mean()
    ema_above = ema_fast > ema_slow
    above_prev = ema_above.shift(1, fill_value=False)
    fresh_cross = ema_above & ~above_prev
    cross_down_edge = (~ema_above) & above_prev

    index_pct = (ema_fast - ema_slow) / close * 100.0

    group_key = fresh_cross.cumsum()
    masked_idx = index_pct.where(ema_above, 0.0)
    area_pct = masked_idx.groupby(group_key).cumsum()
    area_pct = area_pct.where(ema_above, 0.0)

    # ATR_W (Wilder-style; here simple rolling mean of true range, matches
    # most intraday usages and is what the regime analysis used).
    prev_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    W_atr = max(2, int(cfg.atr_window_bars))
    atr = true_range.rolling(W_atr, min_periods=W_atr).mean()
    atr_pct = (atr / close * 100.0).fillna(0.0)

    # Probability-lookup gate (optional).  Compute predicted_p for every bar
    # by bucketizing on the same features used at training time, then use it
    # as an additional filter on signal_active.
    if cfg.proba_threshold > 0 and cfg.proba_table and cfg.proba_edges:
        e = cfg.proba_edges
        idx_b  = pd.cut(index_pct, bins=e["idx_pct"],  labels=False,
                          include_lowest=True)
        area_b = pd.cut(area_pct,  bins=e["area_pct"], labels=False,
                          include_lowest=True)
        atr_b  = pd.cut(atr_pct,   bins=e["atr_pct"],  labels=False,
                          include_lowest=True)
        # Minutes after RTH open (matches training feature).
        rth_open = bars.index.normalize() + pd.Timedelta(hours=9, minutes=30)
        tod_min = ((bars.index - rth_open).total_seconds() / 60).astype(int)
        tod_b = pd.cut(tod_min, bins=e["tod_min_bins"],
                         labels=e["tod_min_labels"],
                         include_lowest=True, right=False)
        ema_b = ema_above.astype(int)
        bucket = (idx_b.astype(str)  + "|" +
                   area_b.astype(str) + "|" +
                   atr_b.astype(str)  + "|" +
                   tod_b.astype(str)  + "|" +
                   ema_b.astype(str))
        predicted_p = bucket.map(cfg.proba_table).fillna(0.0).astype(float)
    else:
        predicted_p = pd.Series(np.full(len(close), 1.0, dtype=float),
                                  index=close.index)

    signal_active = (
        ema_above
        & (index_pct > cfg.idx_threshold)
        & (area_pct  > cfg.area_threshold)
        & (predicted_p > cfg.proba_threshold)
    )
    # Entry confirmation: require signal_active to be true for N consecutive
    # bars (including the current one) AND the bar before the run was False.
    # N=1 reproduces the legacy "first bar of any active run" behaviour.
    N = max(1, int(cfg.entry_confirmation_bars))
    sig = signal_active
    window_all_true = sig.rolling(N).min().fillna(0).astype(bool)
    prior_false = ~sig.shift(N, fill_value=False)
    fresh_edge = sig & window_all_true & prior_false

    return pd.DataFrame({
        "close": close,
        "high": high,
        "low": low,
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "ema_above": ema_above,
        "index_pct": index_pct,
        "area_pct": area_pct,
        "atr_pct": atr_pct,
        "predicted_p": predicted_p,
        "signal_active": signal_active,
        "fresh_edge": fresh_edge,
        "cross_down_edge": cross_down_edge,
    })


# ---------------------------------------------------------------------------
# Per-day cross-sectional walker
# ---------------------------------------------------------------------------
def _run_one_day(day: pd.Timestamp,
                 universe: dict[str, pd.DataFrame],
                 cfg: XSAreaConfig,
                 commission_pct: float,
                 ) -> tuple[list[XSAreaTrade], dict[str, Any]]:
    sym_stack: dict[str, pd.DataFrame] = {}
    for sym, df in universe.items():
        rth = _slice_rth(df, day)
        if len(rth) < cfg.warmup_minutes + 5:
            continue
        sym_stack[sym] = _build_indicators(rth, cfg)
    if not sym_stack:
        return [], _empty_daily(day, cfg.label)

    all_times: set[pd.Timestamp] = set()
    for st in sym_stack.values():
        all_times.update(st.index.tolist())
    times = sorted(all_times)
    if not times:
        return [], _empty_daily(day, cfg.label)

    held: dict[str, dict[str, Any]] = {}
    closed_trades: list[XSAreaTrade] = []
    cutoff = day.normalize() + pd.Timedelta(minutes=cfg.exit_minute_of_day)

    # Chop-suppression state (resets per trading day).
    last_stop_ts: dict[str, pd.Timestamp] = {}
    hard_stops_today: dict[str, int] = {}
    cooldown_td = pd.Timedelta(minutes=int(cfg.symbol_cooldown_min)) \
        if cfg.symbol_cooldown_min and cfg.symbol_cooldown_min > 0 else None
    max_stops = int(cfg.max_stops_per_symbol_per_day or 0)

    def _close(sym: str, ts: pd.Timestamp, reason: str, exit_price: float) -> None:
        pos = held.pop(sym)
        if reason == "hard_stop":
            last_stop_ts[sym] = ts
            hard_stops_today[sym] = hard_stops_today.get(sym, 0) + 1
        gross = (exit_price - pos["entry_price"]) / pos["entry_price"] * 100.0
        net = gross - 2.0 * commission_pct * 100.0
        closed_trades.append(XSAreaTrade(
            year=str(day.year), date=day.date().isoformat(),
            symbol=sym, label=cfg.label,
            entry_time=pos["entry_ts"], exit_time=ts,
            entry_price=pos["entry_price"], exit_price=exit_price,
            entry_index=pos["entry_index"], entry_area=pos["entry_area"],
            high_since_entry=pos["high_since_entry"],
            weight=pos["weight"],
            exit_reason=reason,
            gross_pnl_pct=gross, net_pnl_pct=net,
            stop_pct=pos["stop_pct"],
            trail_act_pct=pos["trail_act_pct"],
            atr_pct_at_entry=pos["atr_pct_at_entry"],
            slot=pos["slot"],
            predicted_p=pos.get("predicted_p", 1.0),
        ))

    warmup_ts = day.normalize() + RTH_START + pd.Timedelta(minutes=cfg.warmup_minutes)

    for ts in times:
        # ---- 0. Update high_since_entry (uses bar HIGH) ----
        for sym in held:
            if sym in sym_stack and ts in sym_stack[sym].index:
                cur_high = float(sym_stack[sym].loc[ts, "high"])
                if cur_high > held[sym]["high_since_entry"]:
                    held[sym]["high_since_entry"] = cur_high

        # ---- 1. EOD flatten ----
        if ts >= cutoff:
            for sym in list(held):
                if sym in sym_stack and ts in sym_stack[sym].index:
                    cur_close = float(sym_stack[sym].loc[ts, "close"])
                    _close(sym, ts, "time_cutoff", cur_close)
            continue

        # ---- 2. Hard stop floor (per-trade locked at entry) ----
        for sym in list(held):
            if sym not in sym_stack or ts not in sym_stack[sym].index:
                continue
            cur_close = float(sym_stack[sym].loc[ts, "close"])
            entry_price = held[sym]["entry_price"]
            stop_mult = 1.0 - held[sym]["stop_pct"] / 100.0
            if cur_close < entry_price * stop_mult:
                _close(sym, ts, "hard_stop", cur_close)

        # ---- 3. Delayed give-back trail (per-trade locked at entry) ----
        for sym in list(held):
            if sym not in sym_stack or ts not in sym_stack[sym].index:
                continue
            cur_close = float(sym_stack[sym].loc[ts, "close"])
            entry_price = held[sym]["entry_price"]
            high = held[sym]["high_since_entry"]
            act_mult = 1.0 + held[sym]["trail_act_pct"] / 100.0
            # Trail only active after the trade has cleared the activation gain.
            if high < entry_price * act_mult:
                continue
            trail_level = (entry_price + high) / 2.0
            if cur_close < trail_level:
                _close(sym, ts, "give_back", cur_close)

        # ---- 4. MA cross-down ----
        for sym in list(held):
            if sym not in sym_stack or ts not in sym_stack[sym].index:
                continue
            row = sym_stack[sym].loc[ts]
            if bool(row["cross_down_edge"]):
                _close(sym, ts, "cross_down", float(row["close"]))

        # ---- 5. New entries (after warmup) ----
        if ts < warmup_ts:
            continue
        if len(held) >= cfg.k_max:
            continue
        candidates: list[tuple[str, float, float, float, float]] = []
        for sym, st in sym_stack.items():
            if sym in held:
                continue
            # Daily hard-stop budget: skip if symbol exceeded its quota today.
            if max_stops > 0 and hard_stops_today.get(sym, 0) >= max_stops:
                continue
            # Per-symbol cooldown: skip if recently hard-stopped.
            if cooldown_td is not None and sym in last_stop_ts:
                if (ts - last_stop_ts[sym]) < cooldown_td:
                    continue
            if ts not in st.index:
                continue
            row = st.loc[ts]
            if not bool(row["fresh_edge"]):
                continue
            area_val = float(row["area_pct"])
            idx_val = float(row["index_pct"])
            if not np.isfinite(area_val) or not np.isfinite(idx_val):
                continue
            if area_val <= cfg.area_threshold or idx_val <= cfg.idx_threshold:
                continue
            proba_val = float(row.get("predicted_p", 1.0))
            candidates.append((sym, area_val, idx_val, float(row["close"]),
                                proba_val))
        if not candidates:
            continue
        # Rank candidates per cfg.ranking_mode.
        if cfg.ranking_mode == "proba":
            candidates.sort(key=lambda x: x[4], reverse=True)
        elif cfg.ranking_mode == "proba_x_area":
            candidates.sort(key=lambda x: x[4] * x[1], reverse=True)
        else:  # "area" — legacy default
            candidates.sort(key=lambda x: x[1], reverse=True)

        free_capacity = cfg.k_max - len(held)
        n_picks = min(len(candidates), free_capacity)

        # Pre-compute the lowest-numbered free slot list (only used in slot mode)
        used_slots = {p["slot"] for p in held.values()}
        free_slots = sorted(set(range(cfg.k_max)) - used_slots)

        for i in range(n_picks):
            sym, area_val, idx_val, entry_close, _proba_val = candidates[i]

            if cfg.allocation_mode == "slot":
                if i >= len(free_slots):
                    break
                slot = free_slots[i]
                if slot >= len(cfg.slot_weights):
                    # config error guard — skip if slot_weights is too short
                    break
                weight = cfg.slot_weights[slot]
            else:
                # legacy cash_fraction mode
                held_weight = sum(p["weight"] for p in held.values())
                available = max(0.0, 1.0 - held_weight)
                if available <= 1e-9:
                    break
                weight = cfg.allocation_fraction * available
                slot = len(held)  # informational; not used for sizing

            # Lock per-trade exit thresholds at entry.
            atr_at_entry = float(sym_stack[sym].loc[ts, "atr_pct"])
            if cfg.exit_sizing_mode == "atr":
                stop_pct = max(cfg.stop_pct_min,
                               min(cfg.stop_pct_max,
                                   cfg.stop_atr_mult * atr_at_entry))
                trail_act_pct = max(cfg.trail_activation_pct_min,
                                    min(cfg.trail_activation_pct_max,
                                        cfg.trail_activation_atr_mult * atr_at_entry))
            else:
                stop_pct = cfg.hard_stop_pct
                trail_act_pct = cfg.trail_activation_pct

            # Capture predicted_p at entry bar (1.0 if proba gate disabled).
            try:
                predicted_p_at_entry = float(sym_stack[sym].loc[ts, "predicted_p"])
            except Exception:
                predicted_p_at_entry = 1.0

            held[sym] = {
                "entry_ts": ts,
                "entry_price": entry_close,
                "entry_index": idx_val,
                "entry_area": area_val,
                "high_since_entry": entry_close,
                "weight": weight,
                "slot": slot,
                "stop_pct": stop_pct,
                "trail_act_pct": trail_act_pct,
                "atr_pct_at_entry": atr_at_entry,
                "predicted_p": predicted_p_at_entry,
            }

    n_open_eod = len(held)
    if n_open_eod:
        last_ts = times[-1]
        for sym in list(held):
            if sym in sym_stack and last_ts in sym_stack[sym].index:
                _close(sym, last_ts, "session_end",
                       float(sym_stack[sym].loc[last_ts, "close"]))

    port_ret = sum(t.weight * t.net_pnl_pct for t in closed_trades)
    summary_row = {
        "year": str(day.year),
        "date": day.date().isoformat(),
        "label": cfg.label,
        "portfolio_return_pct": port_ret,
        "trades_today": len(closed_trades),
        "n_open_eod": n_open_eod,
    }
    return closed_trades, summary_row


def _empty_daily(day: pd.Timestamp, label: str) -> dict[str, Any]:
    return {
        "year": str(day.year), "date": day.date().isoformat(),
        "label": label, "portfolio_return_pct": 0.0,
        "trades_today": 0, "n_open_eod": 0,
    }


# ---------------------------------------------------------------------------
# Year runner / IO
# ---------------------------------------------------------------------------
def _run_one_year(year: str, symbols: list[str], cfg: XSAreaConfig,
                  commission_pct: float,
                  ) -> tuple[list[XSAreaTrade], list[dict[str, Any]]]:
    data_dir = REPO_ROOT / DATA_DIRS[year]
    if not data_dir.exists():
        print(f"  [{year}] missing data dir {data_dir}; skipping")
        return [], []
    universe = _load_universe(data_dir, symbols)
    if not universe:
        return [], []
    all_days: set[pd.Timestamp] = set()
    for df in universe.values():
        all_days.update(d.normalize() for d in df.index.normalize().unique())
    days = sorted(all_days)
    if not days:
        return [], []
    all_trades: list[XSAreaTrade] = []
    all_daily: list[dict[str, Any]] = []
    for d in days:
        trades, daily = _run_one_day(d, universe, cfg, commission_pct)
        all_trades.extend(trades)
        all_daily.append(daily)
    return all_trades, all_daily


def _write_trades(path: Path, trades: list[XSAreaTrade]) -> None:
    if not trades:
        path.write_text(
            "year,date,symbol,label,entry_time,entry_price,exit_time,exit_price,"
            "entry_index,entry_area,high_since_entry,weight,slot,exit_reason,"
            "gross_pnl_pct,net_pnl_pct,stop_pct,trail_act_pct,atr_pct_at_entry,"
            "predicted_p\n")
        return
    rows = [{
        "year": t.year, "date": t.date, "symbol": t.symbol, "label": t.label,
        "entry_time": t.entry_time.isoformat(), "entry_price": t.entry_price,
        "exit_time": t.exit_time.isoformat(), "exit_price": t.exit_price,
        "entry_index": t.entry_index, "entry_area": t.entry_area,
        "high_since_entry": t.high_since_entry,
        "weight": t.weight, "slot": t.slot, "exit_reason": t.exit_reason,
        "gross_pnl_pct": t.gross_pnl_pct, "net_pnl_pct": t.net_pnl_pct,
        "stop_pct": t.stop_pct, "trail_act_pct": t.trail_act_pct,
        "atr_pct_at_entry": t.atr_pct_at_entry,
        "predicted_p": t.predicted_p,
    } for t in trades]
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.5f")


def _write_daily(path: Path, daily: list[dict[str, Any]]) -> None:
    pd.DataFrame(daily).to_csv(path, index=False, float_format="%.5f")


def _summarize(label: str,
               trades_by_year: dict[str, list[XSAreaTrade]],
               daily_by_year: dict[str, list[dict[str, Any]]],
               cfg: XSAreaConfig,
               ) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    all_trades: list[XSAreaTrade] = []
    all_daily: list[dict[str, Any]] = []
    for y in sorted(trades_by_year):
        all_trades.extend(trades_by_year[y])
        all_daily.extend(daily_by_year[y])
        rows.append(_summary_row(y, label, trades_by_year[y], daily_by_year[y], cfg))
    rows.append(_summary_row("combined", label, all_trades, all_daily, cfg))
    return rows


def _summary_row(year: str, label: str,
                 trades: list[XSAreaTrade], daily: list[dict[str, Any]],
                 cfg: XSAreaConfig) -> dict[str, Any]:
    n_trades = len(trades)
    n_win = sum(1 for t in trades if t.net_pnl_pct > 0)
    if not daily:
        return {"year": year, "label": label, "days": 0, "trades": n_trades}
    rets = pd.Series([d["portfolio_return_pct"] for d in daily]) / 100.0
    cmp_pct = ((1 + rets).prod() - 1.0) * 100.0
    sharpe = (rets.mean() / rets.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
              if rets.std() > 0 else float("nan"))
    cum = (1.0 + rets).cumprod()
    peak = cum.cummax()
    max_dd = ((cum / peak) - 1.0).min() * 100.0
    return {
        "year": year, "label": label,
        "idx_threshold": cfg.idx_threshold,
        "area_threshold": cfg.area_threshold,
        "ma_fast": cfg.ma_fast, "ma_slow": cfg.ma_slow,
        "days": len(daily),
        "trade_count": n_trades, "win_trades": n_win,
        "loss_trades": n_trades - n_win,
        "win_rate_pct": (n_win / n_trades * 100.0) if n_trades else 0.0,
        "compound_pct": round(cmp_pct, 3),
        "sharpe": round(sharpe, 3) if pd.notna(sharpe) else float("nan"),
        "max_dd_pct": round(max_dd, 3),
        "avg_trade_pct": (sum(t.net_pnl_pct for t in trades) / n_trades
                          if n_trades else 0.0),
        "best_day_pct": rets.max() * 100.0 if len(rets) else 0.0,
        "worst_day_pct": rets.min() * 100.0 if len(rets) else 0.0,
        "win_days": int((rets > 0).sum()),
        "loss_days": int((rets < 0).sum()),
        "flat_days": int((rets == 0).sum()),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _make_label(idx_th: float, area_th: float,
                ma_fast: int, ma_slow: int) -> str:
    return (f"xs_ma{ma_fast}x{ma_slow}_idx{int(round(idx_th * 100))}_"
            f"area{int(round(area_th * 10))}")


def _parse_ma_pair(spec: str) -> tuple[int, int]:
    parts = spec.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"--ma-pairs entry must be 'fast,slow', got {spec!r}")
    try:
        fast, slow = int(parts[0]), int(parts[1])
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"--ma-pairs entry must be ints, got {spec!r}") from e
    if fast >= slow:
        raise argparse.ArgumentTypeError(
            f"--ma-pairs requires fast<slow, got {spec!r}")
    return fast, slow


def _load_config_file(path: str | None) -> dict:
    """Read YAML config; return {} if path is None or file empty."""
    if not path:
        return {}
    if yaml is None:
        raise RuntimeError("--config given but PyYAML is not installed; "
                            "`pip install pyyaml` or drop the flag.")
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _coerce_ma_pairs(pairs: list) -> list[tuple[int, int]]:
    """Accept either [[5,20],[9,21]] or ['5,20','9,21'] formats."""
    out: list[tuple[int, int]] = []
    for item in pairs:
        if isinstance(item, str):
            out.append(_parse_ma_pair(item))
        else:
            f, s = int(item[0]), int(item[1])
            if f >= s:
                raise ValueError(f"ma_pair requires fast<slow, got {item}")
            out.append((f, s))
    return out


def _parse_args() -> argparse.Namespace:
    # Two-stage parse: first peel off --config so its values become the
    # defaults for the second-stage parser.  CLI flags still win because
    # argparse only consumes a flag if the user passed it.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    pre_args, _ = pre.parse_known_args()
    raw_cfg = _load_config_file(pre_args.config)
    data_cfg = (raw_cfg.get("data") or {})
    sweep_cfg = (raw_cfg.get("sweep") or {})
    strat_cfg = (raw_cfg.get("strategy") or {})

    # Pull defaults from config (or fall back to built-in defaults).
    def_years = data_cfg.get("years", ["2025", "2026"])
    def_symbols = data_cfg.get("symbols", None)
    def_commission = data_cfg.get("commission_pct", DEFAULT_COMMISSION_PCT)
    def_outdir = data_cfg.get("out_dir", "results/results_xs_ma_area_v2")
    def_ma_pairs = _coerce_ma_pairs(sweep_cfg.get("ma_pairs",
                                                    [[5, 20], [9, 21], [10, 30]]))
    def_idx = list(sweep_cfg.get("idx_thresholds", [0.10, 0.20]))
    def_area = list(sweep_cfg.get("area_thresholds", [2.0, 5.0]))

    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=pre_args.config,
                   help="YAML config file; CLI flags override its values.")
    p.add_argument("--symbols", nargs="+", default=def_symbols)
    p.add_argument("--years", nargs="+", default=def_years,
                   choices=list(DATA_DIRS.keys()))
    p.add_argument("--idx-thresholds", nargs="+", type=float, default=def_idx,
                   help="Index thresholds in %% (default from config / 0.10 0.20)")
    p.add_argument("--area-thresholds", nargs="+", type=float, default=def_area,
                   help="Area thresholds in %%·bars (default from config / 2.0 5.0)")
    p.add_argument("--ma-pairs", nargs="+", type=_parse_ma_pair,
                   default=def_ma_pairs,
                   help="MA fast,slow pairs (default from config / 5,20 9,21 10,30)")
    p.add_argument("--commission-pct", type=float, default=def_commission)
    p.add_argument("--out-dir", default=def_outdir)
    # Strategy tunables (override module-level defaults via config).
    p.add_argument("--allocation-fraction", type=float,
                   default=strat_cfg.get("allocation_fraction", ALLOCATION_FRACTION))
    p.add_argument("--k-max", type=int,
                   default=strat_cfg.get("k_max", K_MAX))
    p.add_argument("--hard-stop-pct", type=float,
                   default=strat_cfg.get("hard_stop_pct", HARD_STOP_PCT))
    p.add_argument("--trail-activation-pct", type=float,
                   default=strat_cfg.get("trail_activation_pct", TRAIL_ACTIVATION_PCT))
    p.add_argument("--warmup-minutes", type=int,
                   default=strat_cfg.get("warmup_minutes", 30))
    p.add_argument("--exit-minute-of-day", type=int,
                   default=strat_cfg.get("exit_minute_of_day", 15 * 60 + 55))
    # ATR-based dynamic stop sizing.
    p.add_argument("--exit-sizing-mode",
                   default=strat_cfg.get("exit_sizing_mode", "fixed"),
                   choices=["fixed", "atr"])
    p.add_argument("--atr-window-bars", type=int,
                   default=strat_cfg.get("atr_window_bars", 30))
    p.add_argument("--stop-atr-mult", type=float,
                   default=strat_cfg.get("stop_atr_mult", 8.5))
    p.add_argument("--trail-activation-atr-mult", type=float,
                   default=strat_cfg.get("trail_activation_atr_mult", 5.5))
    p.add_argument("--stop-pct-min", type=float,
                   default=strat_cfg.get("stop_pct_min", 0.10))
    p.add_argument("--stop-pct-max", type=float,
                   default=strat_cfg.get("stop_pct_max", 1.50))
    p.add_argument("--trail-activation-pct-min", type=float,
                   default=strat_cfg.get("trail_activation_pct_min", 0.10))
    p.add_argument("--trail-activation-pct-max", type=float,
                   default=strat_cfg.get("trail_activation_pct_max", 1.00))
    # Allocation scheme.
    p.add_argument("--allocation-mode",
                   default=strat_cfg.get("allocation_mode", "cash_fraction"),
                   choices=["cash_fraction", "slot"])
    p.add_argument("--slot-weights", nargs="+", type=float,
                   default=list(strat_cfg.get("slot_weights",
                                                [0.50, 0.25, 0.25])),
                   help="Slot weights for slot mode; len must equal k_max.")
    # Chop suppression knobs.
    p.add_argument("--entry-confirmation-bars", type=int,
                   default=strat_cfg.get("entry_confirmation_bars", 2))
    p.add_argument("--symbol-cooldown-min", type=int,
                   default=strat_cfg.get("symbol_cooldown_min", 30))
    p.add_argument("--max-stops-per-symbol-per-day", type=int,
                   default=strat_cfg.get("max_stops_per_symbol_per_day", 2))
    # Probability-lookup entry gate.
    p.add_argument("--proba-threshold", type=float,
                   default=strat_cfg.get("proba_threshold", 0.0),
                   help="0.0 disables; e.g. 0.15 keeps only bars where the "
                         "trained probability table predicts > 15%% chance "
                         "of >1%% gain in next 60 bars.")
    p.add_argument("--proba-table-dir",
                   default=strat_cfg.get("proba_table_dir",
                                            "results/proba_lookup_50"),
                   help="Folder containing proba_table.csv + bin_edges.json.")
    p.add_argument("--ranking-mode",
                   default=strat_cfg.get("ranking_mode", "area"),
                   choices=["area", "proba", "proba_x_area"],
                   help='How to rank cross-sectional candidates per bar.')
    return p.parse_args()


def _load_proba_lookup(proba_table_dir: str) -> tuple[dict, dict]:
    """Load (bucket → hit_rate) table + bin_edges.json from disk.
    Returns ({}, {}) if the dir or files are missing."""
    import json
    pdir = REPO_ROOT / proba_table_dir
    tab_path = pdir / "proba_table.csv"
    edges_path = pdir / "bin_edges.json"
    if not tab_path.exists() or not edges_path.exists():
        return {}, {}
    table = pd.read_csv(tab_path)
    proba_dict = dict(zip(table["bucket"].astype(str),
                            table["hit_rate"].astype(float)))
    edges = json.loads(edges_path.read_text())
    # JSON loaded values may have +inf as null/None — ensure numeric.
    for col in ("idx_pct", "area_pct", "atr_pct"):
        edges[col] = [float(x) for x in edges[col]]
    return proba_dict, edges


def main() -> int:
    args = _parse_args()
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    symbols = args.symbols or STOCKS_50_BY_ADV

    # Load probability lookup once if the gate is enabled.
    proba_table, proba_edges = ({}, {})
    if args.proba_threshold and args.proba_threshold > 0:
        proba_table, proba_edges = _load_proba_lookup(args.proba_table_dir)
        if not proba_table:
            print(f"ERROR: --proba-threshold={args.proba_threshold} requires a "
                   f"proba lookup at {args.proba_table_dir} (proba_table.csv + "
                   f"bin_edges.json).  Run proba_lookup.py first.")
            return 1
        print(f"  loaded probability table: {len(proba_table):,} buckets from "
              f"{args.proba_table_dir}")

    # Validate slot weights when in slot mode.
    if args.allocation_mode == "slot" and len(args.slot_weights) != args.k_max:
        raise SystemExit(
            f"slot_weights has {len(args.slot_weights)} entries but k_max is "
            f"{args.k_max}; lengths must match in slot mode.")

    print("=" * 86)
    print(f" XS MA-area v2  N_universe={len(symbols)}  years={args.years}")
    if args.config:
        print(f" config={args.config}")
    print(f" ma_pairs={args.ma_pairs}")
    print(f" idx_thresholds={args.idx_thresholds}  area_thresholds={args.area_thresholds}")
    if args.allocation_mode == "slot":
        print(f" k_max={args.k_max}  alloc=SLOT  weights={args.slot_weights}  "
              f"warmup={args.warmup_minutes}min  eod={args.exit_minute_of_day}min")
    else:
        print(f" k_max={args.k_max}  alloc=CASH({args.allocation_fraction})  "
              f"warmup={args.warmup_minutes}min  eod={args.exit_minute_of_day}min")
    print(f" chop-suppress: confirm_bars={args.entry_confirmation_bars}  "
          f"cooldown={args.symbol_cooldown_min}min  "
          f"stop_budget={args.max_stops_per_symbol_per_day}/day/symbol")
    if args.proba_threshold and args.proba_threshold > 0:
        print(f" proba gate: ON  threshold={args.proba_threshold}  "
              f"table={args.proba_table_dir}")
    else:
        print(f" proba gate: OFF")
    print(f" ranking_mode: {args.ranking_mode}")
    if args.exit_sizing_mode == "atr":
        print(f" sizing=ATR  atr_window={args.atr_window_bars}bars  "
              f"stop_mult={args.stop_atr_mult} (clamp {args.stop_pct_min}–{args.stop_pct_max}%)  "
              f"trail_mult={args.trail_activation_atr_mult} "
              f"(clamp {args.trail_activation_pct_min}–{args.trail_activation_pct_max}%)")
    else:
        print(f" sizing=FIXED  hard_stop={args.hard_stop_pct}%  "
              f"trail_activation={args.trail_activation_pct}%")
    print("=" * 86)

    summary_rows: list[dict[str, Any]] = []
    for ma_fast, ma_slow in args.ma_pairs:
        for idx_th in args.idx_thresholds:
            for area_th in args.area_thresholds:
                cfg = XSAreaConfig(
                    label=_make_label(idx_th, area_th, ma_fast, ma_slow),
                    idx_threshold=idx_th,
                    area_threshold=area_th,
                    ma_fast=ma_fast, ma_slow=ma_slow,
                    exit_minute_of_day=args.exit_minute_of_day,
                    warmup_minutes=args.warmup_minutes,
                    allocation_fraction=args.allocation_fraction,
                    k_max=args.k_max,
                    hard_stop_pct=args.hard_stop_pct,
                    trail_activation_pct=args.trail_activation_pct,
                    exit_sizing_mode=args.exit_sizing_mode,
                    atr_window_bars=args.atr_window_bars,
                    stop_atr_mult=args.stop_atr_mult,
                    trail_activation_atr_mult=args.trail_activation_atr_mult,
                    stop_pct_min=args.stop_pct_min,
                    stop_pct_max=args.stop_pct_max,
                    trail_activation_pct_min=args.trail_activation_pct_min,
                    trail_activation_pct_max=args.trail_activation_pct_max,
                    allocation_mode=args.allocation_mode,
                    slot_weights=tuple(args.slot_weights),
                    entry_confirmation_bars=args.entry_confirmation_bars,
                    symbol_cooldown_min=args.symbol_cooldown_min,
                    max_stops_per_symbol_per_day=args.max_stops_per_symbol_per_day,
                    proba_threshold=args.proba_threshold,
                    proba_table=proba_table,
                    proba_edges=proba_edges,
                    ranking_mode=args.ranking_mode,
                )
                print(f"\n--- variant: {cfg.label}  "
                      f"ma={ma_fast}x{ma_slow}  idx>{idx_th}%  area>{area_th}%·bars ---")
                trades_by_year: dict[str, list[XSAreaTrade]] = {}
                daily_by_year: dict[str, list[dict[str, Any]]] = {}
                all_trades: list[XSAreaTrade] = []
                all_daily: list[dict[str, Any]] = []
                for y in args.years:
                    t, d = _run_one_year(y, symbols, cfg, args.commission_pct)
                    trades_by_year[y] = t
                    daily_by_year[y] = d
                    all_trades.extend(t)
                    all_daily.extend(d)
                    if d:
                        rets = pd.Series([r["portfolio_return_pct"] for r in d]) / 100.0
                        cmp_pct = ((1 + rets).prod() - 1) * 100
                        print(f"  {y}: days={len(d):4d}  trades={len(t):5d}  "
                              f"compound={cmp_pct:+.2f}%  best={rets.max()*100:+.2f}%  "
                              f"worst={rets.min()*100:+.2f}%")
                _write_trades(out_dir / f"trades_{cfg.label}.csv", all_trades)
                _write_daily(out_dir / f"daily_{cfg.label}.csv", all_daily)
                summary_rows.extend(_summarize(cfg.label, trades_by_year,
                                               daily_by_year, cfg))

    pd.DataFrame(summary_rows).to_csv(out_dir / "summary.csv", index=False,
                                       float_format="%.4f")
    print(f"\nOutputs: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

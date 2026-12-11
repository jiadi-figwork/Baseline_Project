"""run_xs_ma_area.py — XS MA-cross v2: index + area-since-cross thresholds.

Refinement of run_xs_ma_cross.py based on the v1 post-mortem.  The v1 design
suffered because (a) a single-snapshot index threshold can fire on noisy
crosses that immediately fade, and (b) signal-decay exits cut winners short.
v2 fixes both:

ENTRY (per bar, across all 50 names):
  ema_fast / ema_slow     EMA(9) / EMA(21) on close
  index_pct = (ema_fast - ema_slow) / close * 100        [%, snapshot strength]
  fresh_cross = ema_above & ~ema_above.shift(1)          [cross-up edge]

  area_pct = cumsum since each fresh_cross of:
                index_pct (when ema_above), 0 otherwise
            (zeroed out during ema_above==False)

  signal_active = ema_above
                  AND index_pct > idx_threshold
                  AND area_pct  > area_threshold
  fresh_edge    = signal_active AND NOT signal_active(t-1)

  At each bar, qualifying fresh_edge candidates are ranked by AREA descending.
  Allocation by slot, NOT by index proportion:
       slot 0 (first held): 50% weight
       slot 1 (second):     25%
       slot 2 (third):      25%
  k_max = 3 hard cap.  When a position closes its slot is freed; new
  entries take the lowest-numbered free slot.

EXITS (priority order per bar):
  1. EOD flatten at 15:55 ET                    -> "time_cutoff"
  2. Trail/stop unified rule:
        track high_since_entry (running max of close)
        trail_level = (entry_price + high_since_entry) / 2
        if cur_close < trail_level:
          if high_since_entry == entry_price (no progress) -> "stop_no_progress"
          else                                              -> "give_back"
  3. MA cross-down edge (ema_fast crosses below ema_slow)  -> "cross_down"

  Note: the unified trail/stop rule REPLACES the prior 0.5% hard stop and the
  prior index_decay_50pct exit.  When high_since_entry == entry_price the
  trail collapses to "exit if close < entry" (very tight stop on no-progress
  trades).  When high > entry, we exit when half the unrealized gain has been
  given back.

PORTFOLIO P&L (per day):
  portfolio_day_return = sum_over_closed_trades(weight * trade_net_pnl_pct)
  Trades closing on day t contribute weight * net_pnl% on day t.
  No overnight holds (EOD flatten).

CLI:
  python3 run_xs_ma_area.py --years 2025 2026 \\
      --idx-thresholds 0.05 0.10 --area-thresholds 1.0 2.0 \\
      --out-dir results/results_xs_ma_area

Outputs (under --out-dir):
  trades_<label>.csv   — one row per trade, with slot/weight/area/index
  daily_<label>.csv    — one row per (year, date), portfolio_return_pct
  summary.csv          — one row per (year, label) + combined
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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


SLOT_WEIGHTS = (0.50, 0.25, 0.25)
K_MAX = 3


@dataclass
class XSAreaConfig:
    label: str
    idx_threshold: float          # min index_pct, % units
    area_threshold: float         # min area_pct, %·bars units
    ma_fast: int = 9
    ma_slow: int = 21
    exit_minute_of_day: int = 15 * 60 + 55
    warmup_minutes: int = 30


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
    slot: int
    weight: float
    exit_reason: str
    gross_pnl_pct: float
    net_pnl_pct: float


# ---------------------------------------------------------------------------
# Per-symbol indicator stack
# ---------------------------------------------------------------------------
def _build_indicators(bars: pd.DataFrame, cfg: XSAreaConfig) -> pd.DataFrame:
    """Return DataFrame of indicator columns indexed by bar timestamps:
        close, ema_fast, ema_slow, ema_above, index_pct, area_pct,
        signal_active, fresh_edge, cross_down_edge.
    """
    close = bars["Close"].astype(float)
    ema_fast = close.ewm(span=cfg.ma_fast, adjust=False).mean()
    ema_slow = close.ewm(span=cfg.ma_slow, adjust=False).mean()
    ema_above = ema_fast > ema_slow
    above_prev = ema_above.shift(1, fill_value=False)
    fresh_cross = ema_above & ~above_prev               # cross-up edge
    cross_down_edge = (~ema_above) & above_prev         # cross-down edge

    index_pct = (ema_fast - ema_slow) / close * 100.0

    # area_pct: cumsum of index_pct since each fresh_cross, masked by ema_above.
    # group_key increments at each fresh_cross; cumsum within group restarts.
    group_key = fresh_cross.cumsum()
    masked_idx = index_pct.where(ema_above, 0.0)
    area_pct = masked_idx.groupby(group_key).cumsum()
    area_pct = area_pct.where(ema_above, 0.0)

    signal_active = ema_above & (index_pct > cfg.idx_threshold) & (
        area_pct > cfg.area_threshold)
    sig_prev = signal_active.shift(1, fill_value=False)
    fresh_edge = signal_active & ~sig_prev

    return pd.DataFrame({
        "close": close,
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "ema_above": ema_above,
        "index_pct": index_pct,
        "area_pct": area_pct,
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
        return [], {
            "year": str(day.year), "date": day.date().isoformat(),
            "label": cfg.label, "portfolio_return_pct": 0.0,
            "trades_today": 0, "n_open_eod": 0,
        }

    all_times: set[pd.Timestamp] = set()
    for st in sym_stack.values():
        all_times.update(st.index.tolist())
    times = sorted(all_times)
    if not times:
        return [], {
            "year": str(day.year), "date": day.date().isoformat(),
            "label": cfg.label, "portfolio_return_pct": 0.0,
            "trades_today": 0, "n_open_eod": 0,
        }

    held: dict[str, dict[str, Any]] = {}
    closed_trades: list[XSAreaTrade] = []
    cutoff = day.normalize() + pd.Timedelta(minutes=cfg.exit_minute_of_day)

    def _close(sym: str, ts: pd.Timestamp, reason: str, exit_price: float) -> None:
        pos = held.pop(sym)
        gross = (exit_price - pos["entry_price"]) / pos["entry_price"] * 100.0
        net = gross - 2.0 * commission_pct * 100.0
        closed_trades.append(XSAreaTrade(
            year=str(day.year), date=day.date().isoformat(),
            symbol=sym, label=cfg.label,
            entry_time=pos["entry_ts"], exit_time=ts,
            entry_price=pos["entry_price"], exit_price=exit_price,
            entry_index=pos["entry_index"], entry_area=pos["entry_area"],
            high_since_entry=pos["high_since_entry"],
            slot=pos["slot"], weight=pos["weight"],
            exit_reason=reason,
            gross_pnl_pct=gross, net_pnl_pct=net,
        ))

    warmup_ts = day.normalize() + RTH_START + pd.Timedelta(minutes=cfg.warmup_minutes)

    for ts in times:
        # ---- 0. Update high_since_entry for all held positions ----
        for sym in held:
            if sym in sym_stack and ts in sym_stack[sym].index:
                cur_close = float(sym_stack[sym].loc[ts, "close"])
                if cur_close > held[sym]["high_since_entry"]:
                    held[sym]["high_since_entry"] = cur_close

        # ---- 1. EOD flatten ----
        if ts >= cutoff:
            for sym in list(held):
                if sym in sym_stack and ts in sym_stack[sym].index:
                    cur_close = float(sym_stack[sym].loc[ts, "close"])
                    _close(sym, ts, "time_cutoff", cur_close)
            continue

        # ---- 2. Trail / stop (unified) ----
        for sym in list(held):
            if sym not in sym_stack or ts not in sym_stack[sym].index:
                continue
            cur_close = float(sym_stack[sym].loc[ts, "close"])
            entry_price = held[sym]["entry_price"]
            high = held[sym]["high_since_entry"]
            trail = (entry_price + high) / 2.0
            if cur_close < trail:
                # high == entry  =>  trail == entry  =>  cur_close < entry  =>  stop
                # high > entry   =>  give-back trail
                if high <= entry_price + 1e-9:
                    _close(sym, ts, "stop_no_progress", cur_close)
                else:
                    _close(sym, ts, "give_back", cur_close)

        # ---- 3. MA cross-down ----
        for sym in list(held):
            if sym not in sym_stack or ts not in sym_stack[sym].index:
                continue
            row = sym_stack[sym].loc[ts]
            if bool(row["cross_down_edge"]):
                _close(sym, ts, "cross_down", float(row["close"]))

        # ---- 4. New entries (after warmup) ----
        if ts < warmup_ts:
            continue
        if len(held) >= K_MAX:
            continue
        candidates: list[tuple[str, float, float, float]] = []
        # (sym, area, idx, close)
        for sym, st in sym_stack.items():
            if sym in held:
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
            candidates.append((sym, area_val, idx_val, float(row["close"])))
        if not candidates:
            continue
        # Rank by AREA desc
        candidates.sort(key=lambda x: x[1], reverse=True)
        # Find free slots
        used_slots = {p["slot"] for p in held.values()}
        free_slots = sorted(set(range(K_MAX)) - used_slots)
        n_picks = min(len(candidates), len(free_slots))
        picks = candidates[:n_picks]
        for i, (sym, area_val, idx_val, entry_close) in enumerate(picks):
            slot = free_slots[i]
            weight = SLOT_WEIGHTS[slot]
            held[sym] = {
                "entry_ts": ts,
                "entry_price": entry_close,
                "entry_index": idx_val,
                "entry_area": area_val,
                "high_since_entry": entry_close,
                "slot": slot,
                "weight": weight,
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
            "entry_index,entry_area,high_since_entry,slot,weight,exit_reason,"
            "gross_pnl_pct,net_pnl_pct\n")
        return
    rows = [{
        "year": t.year, "date": t.date, "symbol": t.symbol, "label": t.label,
        "entry_time": t.entry_time.isoformat(), "entry_price": t.entry_price,
        "exit_time": t.exit_time.isoformat(), "exit_price": t.exit_price,
        "entry_index": t.entry_index, "entry_area": t.entry_area,
        "high_since_entry": t.high_since_entry,
        "slot": t.slot, "weight": t.weight, "exit_reason": t.exit_reason,
        "gross_pnl_pct": t.gross_pnl_pct, "net_pnl_pct": t.net_pnl_pct,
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
    return (f"xs_ma{ma_fast}x{ma_slow}_k3_idx{int(round(idx_th * 100))}_"
            f"area{int(round(area_th * 10))}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=None)
    p.add_argument("--years", nargs="+", default=["2025", "2026"],
                   choices=list(DATA_DIRS.keys()))
    p.add_argument("--idx-thresholds", nargs="+", type=float,
                   default=[0.05, 0.10],
                   help="Index thresholds in %% (default: 0.05 0.10)")
    p.add_argument("--area-thresholds", nargs="+", type=float,
                   default=[1.0, 2.0],
                   help="Area thresholds in %%·bars (default: 1.0 2.0)")
    p.add_argument("--ma-fast", type=int, default=9)
    p.add_argument("--ma-slow", type=int, default=21)
    p.add_argument("--commission-pct", type=float, default=DEFAULT_COMMISSION_PCT)
    p.add_argument("--out-dir", default="results/results_xs_ma_area")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    symbols = args.symbols or STOCKS_50_BY_ADV

    print("=" * 86)
    print(f" XS MA-area  N_universe={len(symbols)}  years={args.years}")
    print(f" idx_thresholds={args.idx_thresholds}  area_thresholds={args.area_thresholds}")
    print(f" k_max={K_MAX}  slot_weights={SLOT_WEIGHTS}  ma={args.ma_fast}x{args.ma_slow}")
    print("=" * 86)

    summary_rows: list[dict[str, Any]] = []
    for idx_th in args.idx_thresholds:
        for area_th in args.area_thresholds:
            cfg = XSAreaConfig(
                label=_make_label(idx_th, area_th, args.ma_fast, args.ma_slow),
                idx_threshold=idx_th,
                area_threshold=area_th,
                ma_fast=args.ma_fast, ma_slow=args.ma_slow,
            )
            print(f"\n--- variant: {cfg.label}  idx>{idx_th}%  area>{area_th}%·bars ---")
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

"""run_momentum_continuation.py — strategy that trades the (N,X,M,Y) pattern
discovered by feature_sweep.py.

Entry rule (per minute bar, per symbol):
    if  close[t] / close[t-N] - 1  >= X  AND
        symbol not currently held AND
        len(held) < k_max AND
        not in any cooldown / stop-budget block
    THEN open long at close[t].

Exit rules — per held position, evaluated each new bar:
    1. EOD flatten at exit_minute_of_day (15:55 ET default)
    2. Target hit: close >= entry × (1 + Y)              → "target"
    3. Stop hit:  close <= entry × (1 - Z)               → "stop"
    4. Time exit: bars_held >= M                          → "time"

Cross-sectional ranking: when multiple symbols trigger on the same bar,
rank by lookback_ret_N descending (strongest movers first) and assign
to lowest-numbered free slot.  Slot weight schedule comes from config
(default 0.40/0.30/0.20/0.10 for K=4).

Outputs (under --out-dir):
  trades_<label>.csv    one row per trade
  daily_<label>.csv     one row per (year, date) with portfolio_return_pct
  summary.csv           per-(year, label) metrics

Quick start:
  python3 run_momentum_continuation.py --config config_xs_ma_area_v2.yaml \\
      --pattern 5,0.0075,120,0.005 --stop-pct 0.5 \\
      --out-dir results/momcont_v1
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
    import yaml
except ImportError:
    yaml = None

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from run_dynamic_intraday import (  # noqa: E402
    DATA_DIRS, RTH_START, DEFAULT_COMMISSION_PCT, TRADING_DAYS_PER_YEAR,
    STOCKS_50_BY_ADV, _load_universe, _slice_rth,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class MomCfg:
    label: str
    # Pattern
    N: int = 10                     # lookback bars
    X: float = 0.0075               # lookback move threshold (fraction)
    M: int = 120                    # forward time-exit window (bars)
    Y: float = 0.005                # target threshold (fraction)
    # Stop
    Z: float = 0.005                # stop threshold (fraction below entry)
    # Portfolio
    k_max: int = 4
    slot_weights: tuple[float, ...] = (0.40, 0.30, 0.20, 0.10)
    # Day boundaries
    warmup_minutes: int = 30        # skip first N minutes of session
    exit_minute_of_day: int = 15 * 60 + 55  # 15:55
    # Chop suppression
    symbol_cooldown_min: int = 30   # block re-entry on sym after a stop
    max_stops_per_symbol_per_day: int = 2
    # Context filters (defaults disable each)
    volume_min_ratio: float = 1.0      # require rolling-N volume >= ratio * daily_avg_N
    spy_lookback_min: float = -1.0     # require SPY N-bar lookback >= this (fraction)
    breadth_min: float = 0.0           # require universe breadth (frac with lookback>=0) >= this


@dataclass
class Trade:
    year: str
    date: str
    symbol: str
    label: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    lookback_ret: float
    weight: float
    slot: int
    exit_reason: str
    gross_pnl_pct: float
    net_pnl_pct: float
    bars_held: int


# ---------------------------------------------------------------------------
# Per-day walker
# ---------------------------------------------------------------------------
def _build_indicators(bars: pd.DataFrame, cfg: MomCfg) -> pd.DataFrame:
    """Return DataFrame indexed by bar timestamps with: close, lookback_ret."""
    close = bars["Close"].astype(float)
    shifted = close.shift(cfg.N)
    lookback_ret = close / shifted - 1.0
    return pd.DataFrame({"close": close, "lookback_ret": lookback_ret})


def _run_one_day(day: pd.Timestamp, universe: dict[str, pd.DataFrame],
                  cfg: MomCfg, commission_pct: float,
                  spy_bars: pd.DataFrame | None = None,
                  ) -> tuple[list[Trade], dict[str, Any]]:
    sym_stack: dict[str, pd.DataFrame] = {}
    sym_volume: dict[str, np.ndarray] = {}
    sym_vol_avg_n: dict[str, float] = {}
    for sym, df in universe.items():
        rth = _slice_rth(df, day)
        if rth.empty or len(rth) < cfg.N + cfg.warmup_minutes + 5:
            continue
        sym_stack[sym] = _build_indicators(rth, cfg)
        if "Volume" in rth.columns and cfg.volume_min_ratio > 1.0:
            volume = rth["Volume"].astype(float).values
            # Rolling N-bar sum
            roll = pd.Series(volume).rolling(cfg.N, min_periods=cfg.N).sum().values
            sym_volume[sym] = roll
            total = float(volume.sum())
            sym_vol_avg_n[sym] = total * (cfg.N / 390.0) if total > 0 else 1.0
    if not sym_stack:
        return [], {"year": str(day.year), "date": day.date().isoformat(),
                    "label": cfg.label, "portfolio_return_pct": 0.0,
                    "trades_today": 0, "n_open_eod": 0}

    all_times = sorted({ts for st in sym_stack.values() for ts in st.index})
    if not all_times:
        return [], {"year": str(day.year), "date": day.date().isoformat(),
                    "label": cfg.label, "portfolio_return_pct": 0.0,
                    "trades_today": 0, "n_open_eod": 0}

    held: dict[str, dict[str, Any]] = {}
    closed: list[Trade] = []
    cutoff = day.normalize() + pd.Timedelta(minutes=cfg.exit_minute_of_day)
    warmup_ts = day.normalize() + RTH_START + pd.Timedelta(minutes=cfg.warmup_minutes)

    last_stop_ts: dict[str, pd.Timestamp] = {}
    hard_stops_today: dict[str, int] = {}
    cooldown_td = (pd.Timedelta(minutes=int(cfg.symbol_cooldown_min))
                   if cfg.symbol_cooldown_min > 0 else None)
    max_stops = int(cfg.max_stops_per_symbol_per_day or 0)

    # --- SPY lookback per timestamp (for spy filter) ---
    spy_lookback_by_ts: dict[pd.Timestamp, float] = {}
    if spy_bars is not None and cfg.spy_lookback_min > -0.5:
        spy_day = _slice_rth(spy_bars, day)
        if not spy_day.empty:
            spy_close = spy_day["Close"].astype(float)
            spy_shift = spy_close.shift(cfg.N)
            spy_lb = spy_close / spy_shift - 1.0
            for ts, lr in zip(spy_day.index, spy_lb.values):
                if pd.notna(lr):
                    spy_lookback_by_ts[ts] = float(lr)

    # --- Universe breadth per timestamp (for breadth filter) ---
    breadth_by_ts: dict[pd.Timestamp, float] = {}
    if cfg.breadth_min > 0.0:
        pos_count: dict[pd.Timestamp, int] = {}
        tot_count: dict[pd.Timestamp, int] = {}
        for sym, st in sym_stack.items():
            for ts, lr in zip(st.index, st["lookback_ret"].values):
                if pd.isna(lr):
                    continue
                tot_count[ts] = tot_count.get(ts, 0) + 1
                if lr >= 0:
                    pos_count[ts] = pos_count.get(ts, 0) + 1
        for ts, t in tot_count.items():
            breadth_by_ts[ts] = pos_count.get(ts, 0) / t

    def _close(sym: str, ts: pd.Timestamp, reason: str, exit_price: float) -> None:
        pos = held.pop(sym)
        gross = (exit_price - pos["entry_price"]) / pos["entry_price"] * 100.0
        net = gross - 2.0 * commission_pct * 100.0
        if reason == "stop":
            last_stop_ts[sym] = ts
            hard_stops_today[sym] = hard_stops_today.get(sym, 0) + 1
        bars_held = max(0, sym_stack[sym].index.get_loc(ts) - sym_stack[sym].index.get_loc(pos["entry_ts"])) \
            if sym in sym_stack else 0
        closed.append(Trade(
            year=str(day.year), date=day.date().isoformat(),
            symbol=sym, label=cfg.label,
            entry_time=pos["entry_ts"], exit_time=ts,
            entry_price=pos["entry_price"], exit_price=exit_price,
            lookback_ret=pos["lookback_ret"],
            weight=pos["weight"], slot=pos["slot"],
            exit_reason=reason,
            gross_pnl_pct=gross, net_pnl_pct=net,
            bars_held=bars_held,
        ))

    for ts in all_times:
        # ---- 1. EOD flatten ----
        if ts >= cutoff:
            for sym in list(held):
                if sym in sym_stack and ts in sym_stack[sym].index:
                    cur = float(sym_stack[sym].loc[ts, "close"])
                    _close(sym, ts, "time_cutoff", cur)
            continue

        # ---- 2. Per-trade exit checks: target / stop / time ----
        for sym in list(held):
            if sym not in sym_stack or ts not in sym_stack[sym].index:
                continue
            cur = float(sym_stack[sym].loc[ts, "close"])
            entry = held[sym]["entry_price"]
            target_px = entry * (1.0 + cfg.Y)
            stop_px = entry * (1.0 - cfg.Z)
            if cur >= target_px:
                _close(sym, ts, "target", cur)
                continue
            if cur <= stop_px:
                _close(sym, ts, "stop", cur)
                continue
            # Time exit: bars-held >= M
            entry_loc = sym_stack[sym].index.get_loc(held[sym]["entry_ts"])
            cur_loc = sym_stack[sym].index.get_loc(ts)
            if cur_loc - entry_loc >= cfg.M:
                _close(sym, ts, "time", cur)
                continue

        # ---- 3. New entries ----
        if ts < warmup_ts:
            continue
        if len(held) >= cfg.k_max:
            continue

        # Context-level filters (computed once per timestamp)
        if cfg.spy_lookback_min > -0.5:
            spy_lr = spy_lookback_by_ts.get(ts)
            if spy_lr is None or spy_lr < cfg.spy_lookback_min:
                continue  # SPY filter rejects every symbol at this bar
        if cfg.breadth_min > 0.0:
            br = breadth_by_ts.get(ts, 0.0)
            if br < cfg.breadth_min:
                continue

        candidates: list[tuple[str, float, float]] = []  # (sym, lookback_ret, close)
        for sym, st in sym_stack.items():
            if sym in held:
                continue
            if max_stops > 0 and hard_stops_today.get(sym, 0) >= max_stops:
                continue
            if cooldown_td is not None and sym in last_stop_ts:
                if (ts - last_stop_ts[sym]) < cooldown_td:
                    continue
            if ts not in st.index:
                continue
            row = st.loc[ts]
            lr = row["lookback_ret"]
            if not np.isfinite(lr) or lr < cfg.X:
                continue
            # Volume-confirmation filter (per-symbol)
            if cfg.volume_min_ratio > 1.0 and sym in sym_volume:
                loc = sym_stack[sym].index.get_loc(ts)
                rolling_n_vol = sym_volume[sym][loc]
                avg_n = sym_vol_avg_n.get(sym, 1.0)
                if not np.isfinite(rolling_n_vol) or rolling_n_vol < cfg.volume_min_ratio * avg_n:
                    continue
            candidates.append((sym, float(lr), float(row["close"])))
        if not candidates:
            continue
        # Rank: strongest pop first (this is the natural "high-quality"
        # candidate ordering for a momentum-continuation strategy).
        candidates.sort(key=lambda x: x[1], reverse=True)
        used_slots = {p["slot"] for p in held.values()}
        free_slots = sorted(set(range(cfg.k_max)) - used_slots)
        n_picks = min(len(candidates), len(free_slots))
        for i in range(n_picks):
            sym, lr, px = candidates[i]
            slot = free_slots[i]
            if slot >= len(cfg.slot_weights):
                break
            weight = float(cfg.slot_weights[slot])
            held[sym] = {
                "entry_ts": ts, "entry_price": px,
                "lookback_ret": lr, "weight": weight, "slot": slot,
            }

    # End-of-day cleanup: any remaining held → mark to last close
    n_open_eod = len(held)
    if n_open_eod:
        last_ts = all_times[-1]
        for sym in list(held):
            if sym in sym_stack and last_ts in sym_stack[sym].index:
                _close(sym, last_ts, "session_end",
                        float(sym_stack[sym].loc[last_ts, "close"]))

    port_ret = sum(t.weight * t.net_pnl_pct for t in closed)
    summary = {
        "year": str(day.year),
        "date": day.date().isoformat(),
        "label": cfg.label,
        "portfolio_return_pct": port_ret,
        "trades_today": len(closed),
        "n_open_eod": n_open_eod,
    }
    return closed, summary


# ---------------------------------------------------------------------------
# Year runner / IO
# ---------------------------------------------------------------------------
def _load_spy_for_year(year: str) -> pd.DataFrame | None:
    ddir = REPO / DATA_DIRS[year]
    if not ddir.exists():
        return None
    try:
        from run_ytd_universe_scanner import _find_csv, _load_symbol_data
        path = _find_csv(ddir, "SPY")
        df = _load_symbol_data(path)
        return df
    except Exception:
        return None


def _run_one_year(year: str, symbols: list[str], cfg: MomCfg,
                   commission_pct: float
                   ) -> tuple[list[Trade], list[dict]]:
    ddir = REPO / DATA_DIRS[year]
    if not ddir.exists():
        print(f"  [{year}] missing data dir; skipping")
        return [], []
    universe = _load_universe(ddir, symbols)
    if not universe:
        return [], []
    spy_bars = _load_spy_for_year(year) if cfg.spy_lookback_min > -0.5 else None
    if cfg.spy_lookback_min > -0.5 and spy_bars is None:
        print(f"  [{year}] WARN: SPY not found; SPY filter disabled this year")
    days = sorted({d.normalize() for df in universe.values()
                   for d in df.index.normalize().unique()})
    if not days:
        return [], []
    all_trades, all_daily = [], []
    for d in days:
        trades, daily = _run_one_day(d, universe, cfg, commission_pct, spy_bars)
        all_trades.extend(trades)
        all_daily.append(daily)
    return all_trades, all_daily


def _write_trades(path: Path, trades: list[Trade]) -> None:
    if not trades:
        path.write_text("year,date,symbol,label,entry_time,entry_price,"
                         "exit_time,exit_price,lookback_ret,weight,slot,"
                         "exit_reason,gross_pnl_pct,net_pnl_pct,bars_held\n")
        return
    rows = [{
        "year": t.year, "date": t.date, "symbol": t.symbol, "label": t.label,
        "entry_time": t.entry_time.isoformat(), "entry_price": t.entry_price,
        "exit_time": t.exit_time.isoformat(), "exit_price": t.exit_price,
        "lookback_ret": t.lookback_ret, "weight": t.weight, "slot": t.slot,
        "exit_reason": t.exit_reason,
        "gross_pnl_pct": t.gross_pnl_pct, "net_pnl_pct": t.net_pnl_pct,
        "bars_held": t.bars_held,
    } for t in trades]
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.5f")


def _summarize(label: str, trades_by_year: dict, daily_by_year: dict,
                cfg: MomCfg) -> list[dict]:
    rows = []
    for y in sorted(trades_by_year):
        rows.append(_summary_row(y, label, trades_by_year[y],
                                  daily_by_year[y], cfg))
    all_t, all_d = [], []
    for y in sorted(trades_by_year):
        all_t.extend(trades_by_year[y])
        all_d.extend(daily_by_year[y])
    rows.append(_summary_row("combined", label, all_t, all_d, cfg))
    return rows


def _summary_row(year: str, label: str, trades: list[Trade],
                  daily: list[dict], cfg: MomCfg) -> dict:
    n = len(trades)
    n_win = sum(1 for t in trades if t.net_pnl_pct > 0)
    if not daily:
        return {"year": year, "label": label, "days": 0, "trades": n}
    rets = pd.Series([d["portfolio_return_pct"] for d in daily]) / 100.0
    cmp_pct = ((1 + rets).prod() - 1.0) * 100.0
    sharpe = (rets.mean() / rets.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
              if rets.std() > 0 else float("nan"))
    cum = (1.0 + rets).cumprod()
    peak = cum.cummax()
    max_dd = ((cum / peak) - 1.0).min() * 100.0
    return {
        "year": year, "label": label,
        "N": cfg.N, "X": cfg.X, "M": cfg.M, "Y": cfg.Y, "Z": cfg.Z,
        "days": len(daily),
        "trade_count": n, "win_trades": n_win,
        "loss_trades": n - n_win,
        "win_rate_pct": (n_win / n * 100.0) if n else 0.0,
        "compound_pct": round(cmp_pct, 3),
        "sharpe": round(sharpe, 3) if pd.notna(sharpe) else float("nan"),
        "max_dd_pct": round(max_dd, 3),
        "avg_trade_pct": (sum(t.net_pnl_pct for t in trades) / n) if n else 0.0,
        "best_day_pct": rets.max() * 100.0 if len(rets) else 0.0,
        "worst_day_pct": rets.min() * 100.0 if len(rets) else 0.0,
        "win_days": int((rets > 0).sum()),
        "loss_days": int((rets < 0).sum()),
        "flat_days": int((rets == 0).sum()),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_pattern(s: str) -> tuple[int, float, int, float]:
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"pattern must be N,X,M,Y; got {s!r}")
    return (int(parts[0]), float(parts[1]), int(parts[2]), float(parts[3]))


def _load_yaml(path: str | None) -> dict:
    if not path or yaml is None:
        return {}
    return yaml.safe_load(Path(path).read_text()) or {}


def _parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    pre_args, _ = pre.parse_known_args()
    raw = _load_yaml(pre_args.config)
    data_cfg = (raw.get("data") or {})
    sweep_cfg = (raw.get("sweep") or {})  # noqa
    strat_cfg = (raw.get("strategy") or {})

    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=pre_args.config)
    p.add_argument("--symbols", nargs="+", default=data_cfg.get("symbols"))
    p.add_argument("--all-stocks", action="store_true")
    p.add_argument("--years", nargs="+",
                   default=data_cfg.get("years", ["2023","2024","2025","2026"]),
                   choices=list(DATA_DIRS.keys()))
    p.add_argument("--commission-pct", type=float,
                   default=data_cfg.get("commission_pct", DEFAULT_COMMISSION_PCT))
    p.add_argument("--out-dir", default="results/momentum_continuation")
    # Pattern + stop
    p.add_argument("--pattern", type=_parse_pattern,
                   default=(10, 0.0075, 120, 0.005),
                   help="N,X,M,Y tuple (default: 10,0.0075,120,0.005)")
    p.add_argument("--stop-pct", type=float, default=0.5,
                   help="Stop loss in %% below entry (default 0.5).")
    # Portfolio
    p.add_argument("--k-max", type=int,
                   default=strat_cfg.get("k_max", 4))
    p.add_argument("--slot-weights", nargs="+", type=float,
                   default=list(strat_cfg.get("slot_weights",
                                                [0.40, 0.30, 0.20, 0.10])))
    p.add_argument("--warmup-minutes", type=int,
                   default=strat_cfg.get("warmup_minutes", 30))
    p.add_argument("--exit-minute-of-day", type=int,
                   default=strat_cfg.get("exit_minute_of_day", 15*60+55))
    # Chop suppression (carry over the standard knobs)
    p.add_argument("--symbol-cooldown-min", type=int,
                   default=strat_cfg.get("symbol_cooldown_min", 30))
    p.add_argument("--max-stops-per-symbol-per-day", type=int,
                   default=strat_cfg.get("max_stops_per_symbol_per_day", 2))
    # Context filters
    p.add_argument("--volume-min-ratio", type=float, default=1.0,
                   help="Require rolling-N volume >= ratio × daily-avg N-bar "
                         "volume.  1.0 = filter off (default).")
    p.add_argument("--spy-lookback-min", type=float, default=-1.0,
                   help="Require SPY's N-bar lookback return >= this fraction.  "
                         "-1.0 = filter off (default).  Use 0.001 to require "
                         "SPY also up by >=0.1%%.")
    p.add_argument("--breadth-min", type=float, default=0.0,
                   help="Require fraction of universe with positive N-bar "
                         "lookback return >= this.  0.0 = off.")
    return p.parse_args()


def _make_label(N, X, M, Y, Z) -> str:
    return f"momcont_N{N}_X{int(X*1000)}_M{M}_Y{int(Y*1000)}_Z{int(Z*1000)}"


def main() -> int:
    args = _parse_args()
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.all_stocks:
        symbols = list(STOCKS_50_BY_ADV)
    else:
        symbols = args.symbols or list(STOCKS_50_BY_ADV)

    if len(args.slot_weights) != args.k_max:
        raise SystemExit(f"slot_weights len {len(args.slot_weights)} != "
                          f"k_max {args.k_max}")

    N, X, M, Y = args.pattern
    Z = args.stop_pct / 100.0  # CLI gives %; internal is fraction
    label = _make_label(N, X, M, Y, Z)
    cfg = MomCfg(
        label=label, N=N, X=X, M=M, Y=Y, Z=Z,
        k_max=args.k_max,
        slot_weights=tuple(args.slot_weights),
        warmup_minutes=args.warmup_minutes,
        exit_minute_of_day=args.exit_minute_of_day,
        symbol_cooldown_min=args.symbol_cooldown_min,
        max_stops_per_symbol_per_day=args.max_stops_per_symbol_per_day,
        volume_min_ratio=args.volume_min_ratio,
        spy_lookback_min=args.spy_lookback_min,
        breadth_min=args.breadth_min,
    )

    print("=" * 86)
    print(f" Momentum-continuation strategy")
    print(f"  symbols = {len(symbols)}    years = {args.years}")
    print(f"  pattern: lookback {N}min ≥ {X*100:.3f}%  →  forward {M}min, "
          f"target {Y*100:.3f}%, stop {Z*100:.3f}%")
    print(f"  k_max={cfg.k_max}  slot_weights={cfg.slot_weights}")
    print(f"  filters: vol_ratio>={cfg.volume_min_ratio}  "
          f"spy_lookback_min={cfg.spy_lookback_min}  "
          f"breadth_min={cfg.breadth_min}")
    print(f"  cooldown={cfg.symbol_cooldown_min}min  "
          f"max_stops/sym/day={cfg.max_stops_per_symbol_per_day}")
    print(f"  out_dir={out_dir}")
    print("=" * 86)

    summary_rows: list[dict] = []
    trades_by_year: dict[str, list[Trade]] = {}
    daily_by_year:  dict[str, list[dict]]  = {}
    all_trades: list[Trade] = []
    all_daily:  list[dict]  = []
    for y in args.years:
        print(f"\n--- year {y} ---")
        t, d = _run_one_year(y, symbols, cfg, args.commission_pct)
        trades_by_year[y] = t
        daily_by_year[y]  = d
        all_trades.extend(t)
        all_daily.extend(d)
        if d:
            rets = pd.Series([r["portfolio_return_pct"] for r in d]) / 100.0
            cmp_pct = ((1 + rets).prod() - 1) * 100
            print(f"  {y}: days={len(d):4d}  trades={len(t):5d}  "
                  f"compound={cmp_pct:+.2f}%  best_day={rets.max()*100:+.2f}%  "
                  f"worst_day={rets.min()*100:+.2f}%")

    _write_trades(out_dir / f"trades_{cfg.label}.csv", all_trades)
    pd.DataFrame(all_daily).to_csv(out_dir / f"daily_{cfg.label}.csv",
                                     index=False, float_format="%.5f")
    summary_rows.extend(_summarize(cfg.label, trades_by_year,
                                     daily_by_year, cfg))
    pd.DataFrame(summary_rows).to_csv(out_dir / "summary.csv",
                                        index=False, float_format="%.4f")

    # Console summary
    print("\n" + "=" * 100)
    print(" Per-year summary")
    print("=" * 100)
    sdf = pd.DataFrame(summary_rows)
    print(sdf[["year","days","trade_count","win_rate_pct","compound_pct",
                "sharpe","max_dd_pct","avg_trade_pct","best_day_pct",
                "worst_day_pct"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Exit reason breakdown
    if all_trades:
        print("\n=== Exit-reason breakdown ===")
        exit_df = pd.DataFrame([
            {"reason": t.exit_reason, "pnl": t.net_pnl_pct,
              "weight": t.weight, "bars_held": t.bars_held}
            for t in all_trades
        ])
        g = exit_df.groupby("reason").agg(
            n=("reason","size"),
            win_pct=("pnl", lambda x: (x>0).mean()*100),
            avg_pnl=("pnl","mean"),
            med_held=("bars_held","median"),
        ).round(3)
        g["pct_trades"] = (g.n/g.n.sum()*100).round(1)
        g["contrib"] = exit_df.groupby("reason").apply(
            lambda d: (d.weight*d.pnl).sum(), include_groups=False).round(2)
        print(g.to_string())

    print(f"\nOutputs: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

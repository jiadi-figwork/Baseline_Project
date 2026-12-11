"""run_xs_donchian.py — Cross-sectional Donchian breakout momentum strategy.

The most decisive test of the XS framework: apply it to the only dynamic
strategy that was profitable in our 1/50 comparison (Donchian-60).  If
concentration into top-K by breakout strength improves it, the framework
is sound.  If it kills the edge, the framework itself is the problem.

ENTRY (per bar, across all 50 names):
  ch_high(t) = rolling N-min high of bars STRICTLY before t
  ch_low(t)  = rolling N-min low  of bars STRICTLY before t
  index_pct  = (close - ch_high) / ch_high * 100   [in %, breakout strength]

  signal_active(t) = (close > ch_high) AND (index_pct > threshold_pct)
  fresh_edge(t)    = signal_active(t) AND NOT signal_active(t-1)

  Among (fresh_edge AND not currently held) candidates this bar, pick the
  top (k_max - currently_held) by index value.  Allocate the AVAILABLE
  cash weight (1 - sum_held_weights) across the picks proportional to
  their index values.  Each open trade has a static weight assigned at
  entry (the share of $1 portfolio it represents).

EXIT MODES (per held position):
  lower_band:        close < channel_low (vanilla Donchian exit)
  index_below_entry: current index < index_at_entry
  index_decay_50pct: current index < 0.5 * index_at_entry

  Plus universal: 0.5% hard stop, EOD flatten at 15:55 ET.

PORTFOLIO P&L:
  portfolio_day_return = sum_over_closed_trades(weight * trade_net_pnl_pct)
  Trades that close on day t contribute weight * pnl% on day t.
  No overnight holds (EOD flatten).

CLI:
  python3 run_xs_donchian.py --years 2023 2024 2025 2026 \\
      --thresholds 0.0 0.10 --exit-modes lower_band index_below_entry \\
      --k-max 10 --donchian-window 60 --out-dir results/results_xs_donchian

Outputs (under --out-dir):
  trades_<label>.csv  — one row per trade, with allocated weight + index
  daily_<label>.csv   — one row per (year, date), portfolio_return_pct
  summary.csv         — one row per (year, label)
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


@dataclass
class XSDonchConfig:
    label: str
    threshold_pct: float
    exit_mode: str               # lower_band | index_below_entry | index_decay_50pct
    k_max: int = 10
    donchian_window: int = 60
    stop_pct: float = 0.5
    exit_minute_of_day: int = 15 * 60 + 55
    warmup_minutes: int = 60     # need full window of bars before first signal
    decay_floor: float = 0.5     # used by index_decay_50pct


@dataclass
class XSTrade:
    year: str
    date: str
    symbol: str
    label: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    entry_index: float
    weight: float
    exit_reason: str
    gross_pnl_pct: float
    net_pnl_pct: float


# ---------------------------------------------------------------------------
# Per-symbol indicator stack (Donchian)
# ---------------------------------------------------------------------------
def _build_indicators(bars: pd.DataFrame, cfg: XSDonchConfig) -> pd.DataFrame:
    """Return DataFrame indexed by bar timestamps with columns:
        close, ch_high, ch_low, above_ch, below_ch, index_pct,
        signal_active, fresh_edge.
    """
    close = bars["Close"].astype(float)
    high = bars["High"].astype(float)
    low = bars["Low"].astype(float)
    n = cfg.donchian_window
    # Lookback STRICTLY before current bar (no peek).
    ch_high = high.rolling(n, min_periods=n).max().shift(1)
    ch_low = low.rolling(n, min_periods=n).min().shift(1)
    above_ch = close > ch_high
    below_ch = close < ch_low
    index_pct = (close - ch_high) / ch_high * 100.0
    signal_active = above_ch & (index_pct > cfg.threshold_pct)
    sig_prev = signal_active.shift(1, fill_value=False)
    fresh_edge = signal_active & ~sig_prev
    return pd.DataFrame({
        "close": close,
        "ch_high": ch_high,
        "ch_low": ch_low,
        "above_ch": above_ch,
        "below_ch": below_ch,
        "index_pct": index_pct,
        "signal_active": signal_active,
        "fresh_edge": fresh_edge,
    })


# ---------------------------------------------------------------------------
# Per-day cross-sectional walker
# ---------------------------------------------------------------------------
def _run_one_day(day: pd.Timestamp,
                 universe: dict[str, pd.DataFrame],
                 cfg: XSDonchConfig,
                 commission_pct: float,
                 ) -> tuple[list[XSTrade], dict[str, Any]]:
    """Returns (trades closed on this day, daily summary row)."""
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
    closed_trades: list[XSTrade] = []
    cutoff = day.normalize() + pd.Timedelta(minutes=cfg.exit_minute_of_day)

    def _close(sym: str, ts: pd.Timestamp, reason: str, exit_price: float) -> None:
        pos = held.pop(sym)
        gross = (exit_price - pos["entry_price"]) / pos["entry_price"] * 100.0
        net = gross - 2.0 * commission_pct * 100.0
        closed_trades.append(XSTrade(
            year=str(day.year), date=day.date().isoformat(),
            symbol=sym, label=cfg.label,
            entry_time=pos["entry_ts"], exit_time=ts,
            entry_price=pos["entry_price"], exit_price=exit_price,
            entry_index=pos["entry_index"], weight=pos["weight"],
            exit_reason=reason,
            gross_pnl_pct=gross, net_pnl_pct=net,
        ))

    warmup_ts = day.normalize() + RTH_START + pd.Timedelta(minutes=cfg.warmup_minutes)

    for ts in times:
        # ---- exits: stop-loss first ----
        for sym in list(held):
            if sym not in sym_stack or ts not in sym_stack[sym].index:
                continue
            row = sym_stack[sym].loc[ts]
            cur_close = row["close"]
            if cur_close <= held[sym]["entry_price"] * (1.0 - cfg.stop_pct / 100.0):
                _close(sym, ts, "stop", cur_close)

        # ---- EOD flatten ----
        if ts >= cutoff:
            for sym in list(held):
                if sym in sym_stack and ts in sym_stack[sym].index:
                    cur_close = sym_stack[sym].loc[ts, "close"]
                    _close(sym, ts, "time_cutoff", cur_close)
            continue

        # ---- signal-based exits ----
        for sym in list(held):
            if sym not in sym_stack or ts not in sym_stack[sym].index:
                continue
            row = sym_stack[sym].loc[ts]
            cur_close = row["close"]
            cur_index = row["index_pct"]
            entry_index = held[sym]["entry_index"]
            if cfg.exit_mode == "lower_band":
                if bool(row["below_ch"]):
                    _close(sym, ts, "lower_band", cur_close)
            elif cfg.exit_mode == "index_below_entry":
                # index_pct can go NaN if ch_high is NaN — guard against it.
                if pd.notna(cur_index) and cur_index < entry_index:
                    _close(sym, ts, "index_below_entry", cur_close)
            elif cfg.exit_mode == "index_decay_50pct":
                if pd.notna(cur_index) and cur_index < cfg.decay_floor * entry_index:
                    _close(sym, ts, "index_decay", cur_close)
            else:
                raise ValueError(f"Unknown exit_mode: {cfg.exit_mode}")

        # ---- new entries (only after warmup) ----
        if ts < warmup_ts:
            continue
        if len(held) >= cfg.k_max:
            continue
        candidates: list[tuple[str, float, float]] = []
        for sym, st in sym_stack.items():
            if sym in held:
                continue
            if ts not in st.index:
                continue
            row = st.loc[ts]
            if not bool(row["fresh_edge"]):
                continue
            idx_val = float(row["index_pct"])
            if not np.isfinite(idx_val) or idx_val <= cfg.threshold_pct:
                continue
            candidates.append((sym, idx_val, float(row["close"])))
        if not candidates:
            continue
        candidates.sort(key=lambda x: x[1], reverse=True)
        slots = cfg.k_max - len(held)
        picks = candidates[:slots]
        held_weight = sum(p["weight"] for p in held.values())
        available_weight = max(0.0, 1.0 - held_weight)
        if available_weight <= 0:
            continue
        sum_idx = sum(c[1] for c in picks)
        if sum_idx <= 0:
            continue
        for sym, idx_val, entry_close in picks:
            w = available_weight * (idx_val / sum_idx)
            held[sym] = {
                "entry_ts": ts,
                "entry_price": entry_close,
                "entry_index": idx_val,
                "weight": w,
            }

    # Anything still open at end of day (e.g. last bar before cutoff)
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
# Year runner
# ---------------------------------------------------------------------------
def _run_one_year(year: str,
                  symbols: list[str],
                  cfg: XSDonchConfig,
                  commission_pct: float,
                  ) -> tuple[list[XSTrade], list[dict[str, Any]]]:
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

    all_trades: list[XSTrade] = []
    all_daily: list[dict[str, Any]] = []
    for d in days:
        trades, daily = _run_one_day(d, universe, cfg, commission_pct)
        all_trades.extend(trades)
        all_daily.append(daily)
    return all_trades, all_daily


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------
def _write_trades(path: Path, trades: list[XSTrade]) -> None:
    if not trades:
        path.write_text(
            "year,date,symbol,label,entry_time,entry_price,exit_time,exit_price,"
            "entry_index,weight,exit_reason,gross_pnl_pct,net_pnl_pct\n")
        return
    rows = [{
        "year": t.year, "date": t.date, "symbol": t.symbol, "label": t.label,
        "entry_time": t.entry_time.isoformat(), "entry_price": t.entry_price,
        "exit_time": t.exit_time.isoformat(), "exit_price": t.exit_price,
        "entry_index": t.entry_index, "weight": t.weight,
        "exit_reason": t.exit_reason,
        "gross_pnl_pct": t.gross_pnl_pct, "net_pnl_pct": t.net_pnl_pct,
    } for t in trades]
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.5f")


def _write_daily(path: Path, daily: list[dict[str, Any]]) -> None:
    pd.DataFrame(daily).to_csv(path, index=False, float_format="%.5f")


def _summarize(label: str,
               trades_by_year: dict[str, list[XSTrade]],
               daily_by_year: dict[str, list[dict[str, Any]]],
               cfg: XSDonchConfig,
               ) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    all_trades: list[XSTrade] = []
    all_daily: list[dict[str, Any]] = []
    for y in sorted(trades_by_year):
        all_trades.extend(trades_by_year[y])
        all_daily.extend(daily_by_year[y])
        rows.append(_summary_row(y, label, trades_by_year[y], daily_by_year[y], cfg))
    rows.append(_summary_row("combined", label, all_trades, all_daily, cfg))
    return rows


def _summary_row(year: str, label: str,
                 trades: list[XSTrade], daily: list[dict[str, Any]],
                 cfg: XSDonchConfig) -> dict[str, Any]:
    n_trades = len(trades)
    n_win = sum(1 for t in trades if t.net_pnl_pct > 0)
    n_loss = n_trades - n_win
    if not daily:
        return {"year": year, "label": label, "days": 0, "trades": n_trades}
    rets = pd.Series([d["portfolio_return_pct"] for d in daily]) / 100.0
    compound_pct = ((1 + rets).prod() - 1.0) * 100.0
    sharpe = (rets.mean() / rets.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
              if rets.std() > 0 else float("nan"))
    return {
        "year": year, "label": label,
        "k_max": cfg.k_max, "threshold_pct": cfg.threshold_pct,
        "exit_mode": cfg.exit_mode,
        "donchian_window": cfg.donchian_window,
        "days": len(daily),
        "trade_count": n_trades, "win_trades": n_win, "loss_trades": n_loss,
        "win_rate_pct": (n_win / n_trades * 100.0) if n_trades else 0.0,
        "compound_pct": round(compound_pct, 3),
        "sharpe": round(sharpe, 3) if pd.notna(sharpe) else float("nan"),
        "avg_trade_pct": (sum(t.net_pnl_pct for t in trades) / n_trades
                          if n_trades else 0.0),
        "avg_weight": (sum(t.weight for t in trades) / n_trades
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
EXIT_MODES = ["lower_band", "index_below_entry", "index_decay_50pct"]


def _make_label(threshold_pct: float, exit_mode: str, k_max: int,
                donchian_window: int) -> str:
    th_str = f"t{int(round(threshold_pct * 100))}"  # 0.0 -> t0, 0.10 -> t10
    em_str = {"lower_band": "lb",
              "index_below_entry": "ix",
              "index_decay_50pct": "ix50"}[exit_mode]
    return f"xs_donch{donchian_window}_k{k_max}_{th_str}_{em_str}"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=None,
                   help="Override universe; default = stocks50 (50 names)")
    p.add_argument("--years", nargs="+", default=["2023", "2024", "2025", "2026"],
                   choices=list(DATA_DIRS.keys()))
    p.add_argument("--thresholds", nargs="+", type=float,
                   default=[0.0, 0.10],
                   help="Index thresholds in %% to sweep (default: 0.0 0.10)")
    p.add_argument("--exit-modes", nargs="+",
                   default=["lower_band", "index_below_entry", "index_decay_50pct"],
                   choices=EXIT_MODES)
    p.add_argument("--k-max", type=int, default=10,
                   help="Max concurrent open positions (default 10)")
    p.add_argument("--donchian-window", type=int, default=60)
    p.add_argument("--commission-pct", type=float, default=DEFAULT_COMMISSION_PCT)
    p.add_argument("--out-dir", default="results/results_xs_donchian")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    symbols = args.symbols or STOCKS_50_BY_ADV

    print("=" * 86)
    print(f" XS Donchian-{args.donchian_window}  N_universe={len(symbols)}  "
          f"years={args.years}  k_max={args.k_max}")
    print(f" thresholds={args.thresholds}  exit_modes={args.exit_modes}")
    print("=" * 86)

    summary_rows: list[dict[str, Any]] = []
    for th in args.thresholds:
        for em in args.exit_modes:
            cfg = XSDonchConfig(
                label=_make_label(th, em, args.k_max, args.donchian_window),
                threshold_pct=th,
                exit_mode=em,
                k_max=args.k_max,
                donchian_window=args.donchian_window,
            )
            print(f"\n--- variant: {cfg.label}  th={cfg.threshold_pct}%  "
                  f"exit={cfg.exit_mode} ---")
            trades_by_year: dict[str, list[XSTrade]] = {}
            daily_by_year: dict[str, list[dict[str, Any]]] = {}
            all_trades: list[XSTrade] = []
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
                    n_open = sum(r.get("n_open_eod", 0) for r in d)
                    print(f"  {y}: days={len(d):4d}  trades={len(t):6d}  "
                          f"compound={cmp_pct:+.2f}%  best={rets.max()*100:+.2f}%  "
                          f"worst={rets.min()*100:+.2f}%  open_eod_total={n_open}")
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

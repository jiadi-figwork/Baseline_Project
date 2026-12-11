"""run_ytd_universe_scanner.py — YTD 2026 cross-sectional scanner.

Default universe (10 sector/asset ETFs):
    XLK (tech)           XLF (financials)  XLE (energy)
    XLV (healthcare)     XLY (cons. disc)  XLP (cons. staples)
    XLI (industrials)    XLU (utilities)
    GLD (gold)           TLT (long-duration Treasuries)

These move on largely independent drivers, so the cross-sectional ranking
actually has different signals to compare — unlike the original
long+inverse universe where each pair (QQQ/SQQQ, SPY/SH, IWM/RWM)
collapsed into a single market-direction bet.

Same strategy as run_ytd_universe_backtest.py (cumsum MA crossover from
config.yaml), but instead of running every symbol independently, at every
scan interval it ranks the full universe by ma_gap_cumsum and trades the
single best-momentum name.  Exactly the mechanic implemented in
run_scanner_backtest.py — this driver just loops the scanner over every
trading day in the YTD window and rolls the daily results up.

Per-day output mirrors results_scanner/<date>/ (scanner_summary.json,
scanner_trades.csv, scanner_equity.png, scanner_score_heatmap.png, plus a
sub-folder per symbol actually traded).  YTD output adds a rollup of every
day's return, a compounded equity curve, and a per-symbol contribution
breakdown (how many days each ETF was selected / traded and their PnL).

Usage
-----
    # full YTD with defaults pulled from config.yaml
    python3 run_ytd_universe_scanner.py --config config.yaml

    # date range + override scan cadence
    python3 run_ytd_universe_scanner.py --config config.yaml \
        --start 2026-03-01 --end 2026-04-18 --scan-interval 10

    # subset the universe (any subset is valid)
    python3 run_ytd_universe_scanner.py --config config.yaml \
        --symbols XLK XLF XLE XLV

    # YTD rollup only (skip per-day per-symbol artifacts — fast param sweeps)
    python3 run_ytd_universe_scanner.py --config config.yaml --skip-per-day

Output layout
-------------
    <output-dir>/
      ytd_scanner_summary.csv / .json    one row per trading day
      ytd_symbol_contribution.csv        per-symbol times selected / PnL
      ytd_scanner_equity.png             compounded equity curve
      ytd_scanner_returns.png            daily return bar chart
      <YYYY-MM-DD>/
        scanner_summary.json
        scanner_trades.csv
        scanner_equity_curve.csv
        scanner_equity.png
        scanner_score_heatmap.png
        scanner_rankings.csv
        <SYMBOL>/                        one folder per symbol actually traded
          backtest_summary.json, trades.csv, equity_curve.csv/png,
          market_data_with_trades.png, signal_data.csv, market_data.csv
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.quantbot.config import load_config
from src.quantbot.strategy import prepare_signals

# Reuse the scanner's core simulation + reporting helpers rather than
# re-implementing them.  This keeps per-day output byte-identical to the
# single-day scanner driver.
from run_scanner_backtest import (
    _run_scanner_sim,
    _compute_summary,
    _plot_scanner_results,
    _plot_score_heatmap,
    _save_per_symbol_reports,
)


# Full sector-ETF pool.  This is the candidate universe — every symbol we
# have YTD 1-min CSV for.  Sweep scripts iterate over this list; the
# production CLI default uses RECOMMENDED_UNIVERSE below instead.
DEFAULT_SYMBOLS = [
    "XLK", "XLF", "XLE", "XLV",       # tech, fin, energy, health
    "XLY", "XLP", "XLI", "XLU",       # cons-disc, staples, industrials, utilities
    "GLD", "TLT",                     # gold, long-duration Treasuries
]

# Production universe — 5-sym core + XLY (6 symbols).
# Tier-1 sweep established that XLF is a structural loser under the raw
# ma_gap_cumsum ranker (-$174 across 44 trades).  Universe-expansion sweep
# AFTER enabling the Kaufman-Efficiency chop detector (see config.yaml)
# produced a strong dominance order for single additions:
#   +XLY  -> +12.640% YTD  (vs 5-sym +9.588%, +3.05% uplift)
#   +XLI  -> +9.141%       (marginal)
#   +XLU  -> +8.960%       (marginal)
#   +XLP  -> +6.709%       (net drag)
#   +XLF  -> +5.118%       (big drag — tier-1 still holds)
#   all 10 -> +6.291%      (noise dilutes)
# Stacking XLY with XLI/XLU HURTS (ranker gets distracted):
#   XLY alone       = +12.640%  (H1 +4.78%, H2 +7.50%, worst -0.46%)
#   XLY + XLI       = +11.429%
#   XLY + XLI + XLU = +10.369%
# XLY is a uniquely clean consumer-discretionary signal — not correlated
# with XLK on 1-min timescales enough to duplicate, but uncorrelated
# with GLD/TLT too, so it fills a genuine diversification gap.
# The 6-sym universe lifts BOTH halves (H1 +0.79%, H2 +2.12%) and
# SHRINKS the worst day -0.83% -> -0.46%.  Adopted as CLI default.
RECOMMENDED_UNIVERSE = [
    "XLK", "XLE", "XLV",              # tech, energy, health
    "XLY",                            # consumer discretionary (chop-detector winner)
    "GLD", "TLT",                     # gold, long-duration Treasuries
]
DEFAULT_DATA_DIR = "data/market_data_2026_ytd"
EXCHANGE_TZ = "America/New_York"
RTH_START = pd.Timedelta(hours=9, minutes=30)
RTH_END = pd.Timedelta(hours=16)


# ---------------------------------------------------------------------------
# CSV loading (same as run_ytd_universe_backtest.py)
# ---------------------------------------------------------------------------

def _find_csv(data_dir: Path, symbol: str) -> Path:
    matches = sorted(data_dir.glob(f"{symbol}_*.csv"))
    if not matches:
        raise FileNotFoundError(
            f"No CSV found for {symbol} in {data_dir}. "
            f"Run pull_ytd_minute_bars.py first or pass --data-dir."
        )
    return matches[-1]


def _load_symbol_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "timestamp" not in df.columns:
        raise ValueError(f"{path} is missing a 'timestamp' column")
    ts = pd.to_datetime(df["timestamp"], utc=True)
    ts = ts.dt.tz_convert(EXCHANGE_TZ).dt.tz_localize(None)
    df = df.set_index(ts).drop(columns=["timestamp"])
    df = df[["Open", "High", "Low", "Close", "Volume"]].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def _slice_day(data: pd.DataFrame, trade_date: pd.Timestamp) -> pd.DataFrame:
    day = pd.Timestamp(trade_date).normalize()
    next_day = day + pd.Timedelta(days=1)
    return data.loc[(data.index >= day) & (data.index < next_day)]


# ---------------------------------------------------------------------------
# Per-day scanner runner
# ---------------------------------------------------------------------------

@dataclass
class DayScannerResult:
    date: str
    summary: dict[str, Any]
    equity_curve: pd.DataFrame     # columns: date, equity, active_symbol, ...
    trades: pd.DataFrame           # scanner trade log (with symbol column)


def _run_one_day(
    trade_date: pd.Timestamp,
    symbol_data: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
    scan_interval: int,
    min_score: float,
    open_buffer_bars: int,
    min_hold_bars: int,
    allow_mid_position_switch: bool,
    entry_cutoff_bars: int,
    profit_giveback_pct: float,
    giveback_min_hold_bars: int = 0,
    daily_stop_pct: float = 0.0,
    max_consecutive_losses: int = 0,
    max_per_symbol_losses: int = 0,
    score_column: str | None = None,
    atr_stop_mult: float = 0.0,
    out_dir: Path | None = None,
) -> DayScannerResult | None:
    """Prepare signals per symbol for this day, run the scanner sim, save outputs.

    score_column=None -> read from cfg.strategy.score_column (default
    ma_gap_cumsum).  Pass explicitly to override for sweeps.
    """
    bt = cfg["backtest"]
    strat = cfg["strategy"]
    if score_column is None:
        score_column = str(strat.get("score_column", "ma_gap_cumsum"))
    date_label = trade_date.strftime("%Y-%m-%d")

    rth_start = trade_date + RTH_START
    rth_end = trade_date + RTH_END

    universe_signals: dict[str, pd.DataFrame] = {}
    universe_market: dict[str, pd.DataFrame] = {}
    for symbol, full_df in symbol_data.items():
        day_df = _slice_day(full_df, trade_date)
        if day_df.empty:
            continue
        # Pre-market bars present in the CSV serve as MA warmup, same as
        # the single-day scanner driver's compute_history_start behaviour.
        sig = prepare_signals(day_df, strat)
        exec_sig = sig.loc[(sig.index >= rth_start) & (sig.index <= rth_end)].copy()
        exec_mkt = day_df.loc[(day_df.index >= rth_start) & (day_df.index <= rth_end)].copy()
        if exec_sig.empty or exec_mkt.empty:
            continue
        universe_signals[symbol] = exec_sig
        universe_market[symbol] = exec_mkt

    if not universe_signals:
        return None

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
        giveback_min_hold_bars=giveback_min_hold_bars,
        daily_stop_pct=daily_stop_pct,
        max_consecutive_losses=max_consecutive_losses,
        max_per_symbol_losses=max_per_symbol_losses,
        score_column=score_column,
        atr_stop_mult=atr_stop_mult,
    )

    num_switches = sum(1 for t in trades if t.get("reason") == "scanner_switch")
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
        "profit_giveback_pct":       profit_giveback_pct,
        "giveback_min_hold_bars":    giveback_min_hold_bars,
        "score_column":              score_column,
        "source":                    "csv",
        "strategy":                  strat,
    }

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_rows)
    ranking_df = pd.DataFrame(ranking_rows)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "scanner_summary.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8"
        )
        trades_df.to_csv(out_dir / "scanner_trades.csv", index=False)
        equity_df.to_csv(out_dir / "scanner_equity_curve.csv", index=False)
        if not ranking_df.empty:
            ranking_df.to_csv(out_dir / "scanner_rankings.csv", index=False)

        _plot_scanner_results(equity_rows, trades, date_label, out_dir / "scanner_equity.png")
        _plot_score_heatmap(ranking_rows, date_label, out_dir / "scanner_score_heatmap.png")

        _save_per_symbol_reports(
            symbols_traded=summary.get("symbols_traded", []),
            universe_signals=universe_signals,
            universe_market_data=universe_market,
            scanner_trades=trades,
            initial_cash=float(bt["initial_cash"]),
            bt_cfg=bt,
            strat_cfg=strat,
            out_dir=out_dir,
            date_label=date_label,
        )

    return DayScannerResult(
        date=date_label,
        summary=summary,
        equity_curve=equity_df,
        trades=trades_df,
    )


# ---------------------------------------------------------------------------
# YTD rollup
# ---------------------------------------------------------------------------

def _compound(returns_pct: list[float]) -> float:
    eq = 1.0
    for r in returns_pct:
        eq *= 1.0 + float(r) / 100.0
    return (eq - 1.0) * 100.0


def _write_ytd_summary_csv(out_dir: Path, day_rows: list[dict[str, Any]]) -> None:
    if not day_rows:
        return
    fieldnames: list[str] = []
    seen = set()
    for r in day_rows:
        for k in r.keys():
            if k not in seen:
                fieldnames.append(k)
                seen.add(k)
    with (out_dir / "ytd_scanner_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(day_rows)
    with (out_dir / "ytd_scanner_summary.json").open("w", encoding="utf-8") as f:
        json.dump(day_rows, f, indent=2, default=str)


def _compute_symbol_contribution(
    daily_results: list[DayScannerResult],
) -> list[dict[str, Any]]:
    """Per-symbol breakdown: days selected, days traded, total PnL, avg hold."""
    stats: dict[str, dict[str, Any]] = {}

    for day in daily_results:
        symbols_active = set()
        if not day.equity_curve.empty and "active_symbol" in day.equity_curve.columns:
            symbols_active = {
                str(s) for s in day.equity_curve["active_symbol"].dropna().unique() if s
            }
        for sym in symbols_active:
            stats.setdefault(sym, {"symbol": sym, "days_selected": 0,
                                    "days_traded": 0, "round_trips": 0,
                                    "gross_pnl": 0.0, "winning_days": 0,
                                    "losing_days": 0})
            stats[sym]["days_selected"] += 1

        # From the trade log, compute realised PnL per symbol and count days traded
        if day.trades.empty:
            continue
        t = day.trades.copy()
        if "symbol" not in t.columns:
            continue
        t = t.sort_values("date")
        for sym, sym_trades in t.groupby("symbol"):
            buys = sym_trades[sym_trades["side"] == "BUY"].reset_index(drop=True)
            sells = sym_trades[sym_trades["side"] == "SELL"].reset_index(drop=True)
            trips = min(len(buys), len(sells))
            if trips == 0:
                continue
            pnl = 0.0
            wins = 0
            for i in range(trips):
                br, sr = buys.iloc[i], sells.iloc[i]
                leg = (float(sr["price"]) - float(br["price"])) * float(br["shares"]) \
                      - float(br.get("fee", 0.0)) - float(sr.get("fee", 0.0))
                pnl += leg
                if leg > 0:
                    wins += 1

            stats.setdefault(sym, {"symbol": sym, "days_selected": 0,
                                    "days_traded": 0, "round_trips": 0,
                                    "gross_pnl": 0.0, "winning_days": 0,
                                    "losing_days": 0})
            s = stats[sym]
            s["days_traded"] += 1
            s["round_trips"] += int(trips)
            s["gross_pnl"] += float(pnl)
            if pnl > 0:
                s["winning_days"] += 1
            elif pnl < 0:
                s["losing_days"] += 1

    rows = []
    for sym, s in sorted(stats.items(), key=lambda kv: kv[1]["gross_pnl"], reverse=True):
        rows.append({
            "symbol":        sym,
            "days_selected": s["days_selected"],
            "days_traded":   s["days_traded"],
            "round_trips":   s["round_trips"],
            "gross_pnl":     round(s["gross_pnl"], 2),
            "winning_days":  s["winning_days"],
            "losing_days":   s["losing_days"],
        })
    return rows


def _plot_ytd_equity(
    daily_results: list[DayScannerResult],
    initial_cash: float,
    out_path: Path,
) -> None:
    """Stitch daily equity curves into one compounded curve (each day resets
    cash to initial_cash, so we rescale by the running compound factor)."""
    if not daily_results:
        return

    series_parts: list[pd.Series] = []
    running_scale = 1.0
    for day in daily_results:
        eq = day.equity_curve
        if eq.empty:
            continue
        series = eq.set_index("date")["equity"].astype(float)
        start_val = float(series.iloc[0])
        if start_val == 0:
            continue
        scaled = (series / start_val) * running_scale
        series_parts.append(scaled)
        running_scale = float(scaled.iloc[-1])

    if not series_parts:
        return

    full = pd.concat(series_parts).sort_index()

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(full.index, full.values * initial_cash, linewidth=1.1, color="#2c3e50")
    ax.axhline(initial_cash, color="grey", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_ylabel("Equity ($, compounded across days)")
    ax.set_xlabel("Date")
    ax.set_title("YTD 2026 Scanner — Compounded Equity")
    ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_ytd_returns(day_rows: list[dict[str, Any]], out_path: Path) -> None:
    if not day_rows:
        return
    dates = [pd.Timestamp(r["date"]) for r in day_rows]
    returns = [float(r.get("total_return_pct", 0.0)) for r in day_rows]
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in returns]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(dates, returns, color=colors, width=0.8, edgecolor="white", linewidth=0.3)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Daily Return (%)")
    ax.set_xlabel("Date")
    ax.set_title("YTD 2026 Scanner — Daily Returns")
    ax.grid(True, alpha=0.25, axis="y")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True, help="Path to YAML config file")
    p.add_argument("--symbols", nargs="+", default=RECOMMENDED_UNIVERSE,
                   help="Universe of symbols (default: XLK XLE XLV XLY GLD TLT — "
                        "6-sym production winner; pass full 10-sym for sweeps)")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                   help=f"Directory with per-symbol CSVs (default: {DEFAULT_DATA_DIR})")
    p.add_argument("--output-dir", default="results_ytd_scanner",
                   help="Root output directory (default: results_ytd_scanner)")
    p.add_argument("--start", help="Inclusive start date YYYY-MM-DD")
    p.add_argument("--end", help="Inclusive end date YYYY-MM-DD")
    p.add_argument("--scan-interval", type=int, default=None,
                   help="Override scan_interval_bars from config")
    p.add_argument("--min-score", type=float, default=None,
                   help="Override min_score_threshold from config")
    p.add_argument("--profit-giveback", type=float, default=None,
                   help="Override profit_giveback_pct from config (e.g. 0.25 for 25%%)")
    p.add_argument("--skip-per-day", action="store_true",
                   help="Skip per-day per-symbol artifact files (YTD rollup only)")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    base_cfg = load_config(args.config)
    strat = base_cfg["strategy"]
    bt = base_cfg["backtest"]

    data_dir = Path(args.data_dir)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    initial_cash = float(bt["initial_cash"])

    scan_interval = int(args.scan_interval if args.scan_interval is not None
                        else strat.get("scan_interval_bars", 5))
    min_score = float(args.min_score if args.min_score is not None
                      else strat.get("min_score_threshold", 0.0))
    open_buffer_bars = int(strat.get("open_buffer_bars", 15))
    min_hold_bars = int(strat.get("min_hold_bars", 10))
    allow_mid_position_switch = bool(strat.get("allow_mid_position_switch", False))
    entry_cutoff_bars = int(strat.get("entry_cutoff_bars", 0))
    profit_giveback_pct = float(args.profit_giveback if args.profit_giveback is not None
                                else strat.get("profit_giveback_pct", 0.0))
    giveback_min_hold_bars = int(strat.get("giveback_min_hold_bars", 0))
    score_column = str(strat.get("score_column", "ma_gap_cumsum"))
    atr_stop_mult = float(strat.get("atr_stop_mult", 0.0))

    # ------------------------------------------------------------------
    # Load all CSVs once
    # ------------------------------------------------------------------
    symbol_data: dict[str, pd.DataFrame] = {}
    print("Loading CSVs …")
    for symbol in args.symbols:
        path = _find_csv(data_dir, symbol)
        df = _load_symbol_data(path)
        symbol_data[symbol] = df
        print(f"  loaded {symbol:<5s}  {len(df):>6d} bars  "
              f"{df.index.min()}  ->  {df.index.max()}  ({path.name})")

    all_dates = sorted({d for df in symbol_data.values() for d in df.index.normalize().unique()})
    start = pd.Timestamp(args.start).normalize() if args.start else all_dates[0]
    end = pd.Timestamp(args.end).normalize() if args.end else all_dates[-1]
    trade_dates = [d for d in all_dates if start <= d <= end]

    if not trade_dates:
        print(f"ERROR: no trading dates between {start} and {end}")
        return 2

    print()
    print("=" * 76)
    print(f" YTD six-symbol scanner  {start.date()} -> {end.date()}  "
          f"({len(trade_dates)} days)")
    print(f" universe       : {args.symbols}")
    print(f" scan interval  : every {scan_interval} bars")
    print(f" min score      : {min_score}")
    print(f" open buffer    : {open_buffer_bars} bars")
    print(f" min hold       : {min_hold_bars} bars")
    print(f" entry cutoff   : {entry_cutoff_bars or 'disabled'}")
    print(f" giveback       : {profit_giveback_pct * 100:.1f}% of peak gain"
          if profit_giveback_pct > 0 else " giveback       : disabled")
    print(f" giveback delay : {giveback_min_hold_bars} bars"
          if giveback_min_hold_bars > 0 else " giveback delay : none (fires on any bar)")
    chop_w = int(strat.get("chop_window_bars", 0))
    chop_a = float(strat.get("chop_weight_alpha", 1.0))
    if score_column == "ma_gap_cumsum_chop" and chop_w > 0:
        print(f" ranking score  : {score_column} (KER W={chop_w}, alpha={chop_a})")
    else:
        print(f" ranking score  : {score_column}")
    print(f" mid-pos switch : {'ON' if allow_mid_position_switch else 'OFF (hold until signal/stop)'}")
    print(f" output         : {out_root.resolve()}")
    print("=" * 76)

    daily_results: list[DayScannerResult] = []
    day_rows: list[dict[str, Any]] = []

    for trade_date in trade_dates:
        date_label = trade_date.strftime("%Y-%m-%d")
        date_dir = None if args.skip_per_day else out_root / date_label

        cfg = copy.deepcopy(base_cfg)
        cfg["backtest"]["start"] = f"{date_label}T09:30:00"
        cfg["backtest"]["end"] = f"{date_label}T16:00:00"

        try:
            res = _run_one_day(
                trade_date=trade_date,
                symbol_data=symbol_data,
                cfg=cfg,
                scan_interval=scan_interval,
                min_score=min_score,
                open_buffer_bars=open_buffer_bars,
                min_hold_bars=min_hold_bars,
                allow_mid_position_switch=allow_mid_position_switch,
                entry_cutoff_bars=entry_cutoff_bars,
                profit_giveback_pct=profit_giveback_pct,
                giveback_min_hold_bars=giveback_min_hold_bars,
                score_column=score_column,
                atr_stop_mult=atr_stop_mult,
                out_dir=date_dir,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  [{date_label}]  ERROR: {exc}")
            day_rows.append({"date": date_label, "status": "error", "error": str(exc)})
            continue

        if res is None:
            continue

        daily_results.append(res)
        row = {"date": date_label}
        # Flatten the scanner summary into the row (skip nested metadata)
        for k, v in res.summary.items():
            if k == "run_metadata":
                continue
            if isinstance(v, (list, dict)):
                row[k] = json.dumps(v)
            else:
                row[k] = v
        day_rows.append(row)

        s = res.summary
        print(f"  [{date_label}]  ret={float(s.get('total_return_pct', 0)):+6.2f}%  "
              f"trips={s.get('round_trips', 0):>2d}  "
              f"win={float(s.get('win_rate_pct', 0)):>5.1f}%  "
              f"symbols={s.get('symbols_traded', [])}")

    # ------------------------------------------------------------------
    # YTD rollup
    # ------------------------------------------------------------------
    print()
    print("Writing YTD rollup …")
    _write_ytd_summary_csv(out_root, day_rows)

    contrib_rows = _compute_symbol_contribution(daily_results)
    if contrib_rows:
        contrib_fields = list(contrib_rows[0].keys())
        with (out_root / "ytd_symbol_contribution.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=contrib_fields)
            writer.writeheader()
            writer.writerows(contrib_rows)

    _plot_ytd_equity(daily_results, initial_cash, out_root / "ytd_scanner_equity.png")
    _plot_ytd_returns(day_rows, out_root / "ytd_scanner_returns.png")

    # ------------------------------------------------------------------
    # Console summary
    # ------------------------------------------------------------------
    ok_rows = [r for r in day_rows if r.get("status") != "error" and "total_return_pct" in r]
    returns = [float(r["total_return_pct"]) for r in ok_rows]
    compound = _compound(returns) if returns else 0.0
    win_days = sum(1 for r in returns if r > 0)
    loss_days = sum(1 for r in returns if r < 0)
    final_equity = initial_cash * (1 + compound / 100.0)

    print()
    print("═" * 76)
    print(f"  Days traded        : {len(ok_rows)}")
    print(f"  Winning / losing   : {win_days} / {loss_days}")
    print(f"  Avg daily return   : {sum(returns) / len(returns):+.3f}%" if returns else "  Avg daily return   : n/a")
    print(f"  Best day           : {max(returns):+.2f}%" if returns else "")
    print(f"  Worst day          : {min(returns):+.2f}%" if returns else "")
    print(f"  Compound return    : {compound:+.2f}%")
    print(f"  Final equity est.  : ${final_equity:,.2f}  (from ${initial_cash:,.2f})")
    if contrib_rows:
        print()
        print("  Per-symbol contribution (gross PnL, days traded):")
        for r in contrib_rows:
            print(f"    {r['symbol']:<5s}  "
                  f"selected={r['days_selected']:>3d}d  "
                  f"traded={r['days_traded']:>3d}d  "
                  f"trips={r['round_trips']:>3d}  "
                  f"pnl=${r['gross_pnl']:+,.2f}  "
                  f"(win={r['winning_days']} lose={r['losing_days']})")
    print(f"\n  Outputs saved to   : {out_root.resolve()}")
    print("═" * 76)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

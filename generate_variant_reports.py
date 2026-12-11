"""Scanner-parity reporting for every backtest sleeve.

Reads the already-produced `trades_<variant>.csv` and `daily_<variant>.csv`
files plus the minute-bar cache under `data/market_data_*`, then writes a
directory tree that mirrors the structure you see in `results_2025_scanner/`:

    results_report_<variant>/
        ytd_<variant>_equity.png           # cumulative equity curve
        ytd_<variant>_returns.png          # daily-return histogram
        ytd_symbol_contribution.png        # per-symbol P&L bar chart
        ytd_<variant>_summary.csv          # per-year + combined summary
        ytd_<variant>_summary.json
        ytd_symbol_contribution.csv
        2025-01-02/
            trades.csv
            equity_curve.csv
            equity_curve.png
            day_summary.json
            XLK/
                market_data.csv
                trades.csv
                equity_curve.csv
                equity_curve.png
                market_data_with_trades.png
                backtest_summary.json
            XLE/ ...

Run examples:
    python3 generate_variant_reports.py                        # every sleeve
    python3 generate_variant_reports.py --variants orb_vanilla15
    python3 generate_variant_reports.py --variants orb_vanilla15 vwap_z15
    python3 generate_variant_reports.py --max-days 10         # quick smoke

Defaults to low-DPI PNGs so the 48k-plot job finishes in a reasonable time.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_2025 = HERE / "data" / "market_data_2025"
DATA_2026 = HERE / "data" / "market_data_2026_ytd"

UNIVERSE = ["XLK", "XLE", "XLV", "XLY", "GLD", "TLT"]  # default; per-variant override below


def _universe_for_variant(daily_df: pd.DataFrame, trades_df: pd.DataFrame) -> list[str]:
    """Derive the symbol set actually used by this variant.

    Prefers the daily CSV's per-symbol return columns (e.g. `XLK_ret_pct`)
    since they reflect the equal-weight portfolio construction.  Falls back
    to unique symbols seen in the trade log, then to the legacy default.
    """
    cols = [c for c in daily_df.columns if c.endswith("_ret_pct") and c not in {"scanner_ret_pct", "portfolio_return_pct"}]
    if cols:
        return [c[: -len("_ret_pct")] for c in cols]
    if trades_df is not None and not trades_df.empty and "symbol" in trades_df.columns:
        return sorted(trades_df["symbol"].unique().tolist())
    return list(UNIVERSE)
TRADING_DAYS_PER_YEAR = 252
INITIAL_CASH = 10_000.0
COMMISSION_PCT = 0.0001
RTH_START = pd.Timedelta(hours=9, minutes=30)
RTH_END = pd.Timedelta(hours=16)


# ---------------------------------------------------------------------------
# Variant catalog
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VariantSource:
    label: str
    daily_csv: Path
    trades_csv: Path
    return_col: str = "portfolio_return_pct"


VARIANTS: dict[str, VariantSource] = {
    "scanner_cutoff90":  VariantSource("scanner_cutoff90",  HERE / "results_correlation" / "scanner_daily_returns.csv",
                                        HERE / "results_correlation" / "scanner_trades.csv",  # synthesized below
                                        return_col="scanner_ret_pct"),
    "orb_vanilla15":     VariantSource("orb_vanilla15",     HERE / "results_orb"        / "daily_vanilla15.csv",
                                        HERE / "results_orb" / "trades_vanilla15.csv"),
    "orb_v15_7sym": VariantSource("orb_v15_7sym", HERE / "results_orb_7sym"   / "daily_vanilla15.csv",
                                        HERE / "results_orb_7sym" / "trades_vanilla15.csv"),
    "orb_vanilla30":     VariantSource("orb_vanilla30",     HERE / "results_orb"        / "daily_vanilla30.csv",
                                        HERE / "results_orb" / "trades_vanilla30.csv"),
    "orb_volconfirm15":  VariantSource("orb_volconfirm15",  HERE / "results_orb"        / "daily_volconfirm15.csv",
                                        HERE / "results_orb" / "trades_volconfirm15.csv"),
    "vwap_z15":          VariantSource("vwap_z15",          HERE / "results_candidates" / "daily_vwap_z15.csv",
                                        HERE / "results_candidates" / "trades_vwap_z15.csv"),
    "vwap_z20":          VariantSource("vwap_z20",          HERE / "results_candidates" / "daily_vwap_z20.csv",
                                        HERE / "results_candidates" / "trades_vwap_z20.csv"),
    "vwap_z15_w60":      VariantSource("vwap_z15_w60",      HERE / "results_candidates" / "daily_vwap_z15_w60.csv",
                                        HERE / "results_candidates" / "trades_vwap_z15_w60.csv"),
    "gap_cont_040":      VariantSource("gap_cont_040",      HERE / "results_candidates" / "daily_gap_cont_040.csv",
                                        HERE / "results_candidates" / "trades_gap_cont_040.csv"),
    "gap_cont_060":      VariantSource("gap_cont_060",      HERE / "results_candidates" / "daily_gap_cont_060.csv",
                                        HERE / "results_candidates" / "trades_gap_cont_060.csv"),
    "gap_fade_040":      VariantSource("gap_fade_040",      HERE / "results_candidates" / "daily_gap_fade_040.csv",
                                        HERE / "results_candidates" / "trades_gap_fade_040.csv"),
    "gap_fade_060":      VariantSource("gap_fade_060",      HERE / "results_candidates" / "daily_gap_fade_060.csv",
                                        HERE / "results_candidates" / "trades_gap_fade_060.csv"),
    "nr4":               VariantSource("nr4",               HERE / "results_candidates" / "daily_nr4.csv",
                                        HERE / "results_candidates" / "trades_nr4.csv"),
    "nr7":               VariantSource("nr7",               HERE / "results_candidates" / "daily_nr7.csv",
                                        HERE / "results_candidates" / "trades_nr7.csv"),
    "xsm_top2_lb20":     VariantSource("xsm_top2_lb20",     HERE / "results_xsm" / "daily_xsm_top2_lb20.csv",
                                        HERE / "results_xsm" / "trades_xsm_top2_lb20.csv"),
    "xsm_top2_lb40":     VariantSource("xsm_top2_lb40",     HERE / "results_xsm" / "daily_xsm_top2_lb40.csv",
                                        HERE / "results_xsm" / "trades_xsm_top2_lb40.csv"),
}


# ---------------------------------------------------------------------------
# Minute-bar loading (cached in process memory)
# ---------------------------------------------------------------------------
_BAR_CACHE: dict[str, pd.DataFrame] = {}


def _load_symbol_bars(symbol: str) -> pd.DataFrame:
    """Merge 2025 + 2026 minute bars for a single symbol, RTH only, tz-naive ET."""
    if symbol in _BAR_CACHE:
        return _BAR_CACHE[symbol]

    frames: list[pd.DataFrame] = []
    for folder in (DATA_2025, DATA_2026):
        matches = list(folder.glob(f"{symbol}_1Min_*.csv"))
        if not matches:
            continue
        df = pd.read_csv(matches[0])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["timestamp"] = df["timestamp"].dt.tz_convert("America/New_York").dt.tz_localize(None)
        df = df.set_index("timestamp").sort_index()
        # RTH filter
        tod = df.index.time
        rth_mask = (tod >= pd.Timestamp("09:30").time()) & (tod < pd.Timestamp("16:00").time())
        df = df.loc[rth_mask, ["Open", "High", "Low", "Close", "Volume"]]
        frames.append(df)

    bars = pd.concat(frames).sort_index() if frames else pd.DataFrame()
    _BAR_CACHE[symbol] = bars
    return bars


def _bars_for_day(symbol: str, trade_date: pd.Timestamp) -> pd.DataFrame:
    all_bars = _load_symbol_bars(symbol)
    if all_bars.empty:
        return all_bars
    day = trade_date.normalize()
    return all_bars.loc[(all_bars.index >= day) & (all_bars.index < day + pd.Timedelta(days=1))].copy()


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------
def _series_stats(rets_pct: pd.Series) -> dict:
    ret = pd.to_numeric(rets_pct, errors="coerce").dropna() / 100.0
    if ret.empty:
        return dict(total_return_pct=0.0, ann_vol_pct=0.0, ann_sharpe=0.0, hit_rate_pct=0.0,
                     trading_days=0, best_day_pct=0.0, worst_day_pct=0.0)
    total = (1.0 + ret).prod() - 1.0
    mu, sd = ret.mean(), ret.std(ddof=1)
    sharpe = (mu / sd) * np.sqrt(TRADING_DAYS_PER_YEAR) if sd > 0 else 0.0
    nz = ret[ret != 0]
    return dict(
        total_return_pct=round(total * 100, 3),
        ann_vol_pct=round(float(sd) * np.sqrt(TRADING_DAYS_PER_YEAR) * 100, 3),
        ann_sharpe=round(float(sharpe), 3),
        hit_rate_pct=round(float((nz > 0).mean() * 100), 2) if len(nz) else 0.0,
        trading_days=int((ret != 0).sum()),
        best_day_pct=round(float(ret.max()) * 100, 3),
        worst_day_pct=round(float(ret.min()) * 100, 3),
    )


# ---------------------------------------------------------------------------
# Per-symbol intraday reconstruction
# ---------------------------------------------------------------------------
def _reconstruct_intraday_equity(
    bars: pd.DataFrame,
    trades: pd.DataFrame,
    initial_cash: float = INITIAL_CASH,
) -> tuple[pd.DataFrame, dict]:
    """Given intraday bars and symbol-specific trades, rebuild equity curve.

    `trades` must have entry_time/exit_time/entry_price/exit_price columns.
    Returns (equity_df, summary_dict).
    """
    if bars.empty:
        return pd.DataFrame(), dict(final_equity=initial_cash, total_return_pct=0.0,
                                     num_trade_records=0, round_trips=0, win_rate_pct=0.0,
                                     avg_round_trip_pnl=0.0, max_drawdown_pct=0.0,
                                     annualized_sharpe=0.0)

    cash = initial_cash
    shares = 0
    entry_price = 0.0
    peak_equity = initial_cash

    # Map timestamps to trade events
    entries = {
        pd.Timestamp(t).floor("min"): row
        for t, row in zip(trades.get("entry_time", []), trades.to_dict(orient="records"))
    } if not trades.empty else {}
    exits = {
        pd.Timestamp(t).floor("min"): row
        for t, row in zip(trades.get("exit_time", []), trades.to_dict(orient="records"))
    } if not trades.empty else {}

    rows = []
    trade_log = []
    drawdowns = []
    for ts, bar in bars.iterrows():
        close = float(bar["Close"])
        ts_min = ts.floor("min")

        if ts_min in entries and shares == 0:
            row = entries[ts_min]
            entry_price = float(row["entry_price"])
            shares = max(1, int(cash // entry_price))
            gross = shares * entry_price
            fee = gross * COMMISSION_PCT
            cash -= gross + fee
            trade_log.append(dict(date=ts, symbol=row.get("symbol"), side="BUY",
                                   price=entry_price, shares=shares, gross_value=gross,
                                   fee=fee, reason="signal_entry"))

        if ts_min in exits and shares > 0:
            row = exits[ts_min]
            exit_price = float(row["exit_price"])
            gross = shares * exit_price
            fee = gross * COMMISSION_PCT
            cash += gross - fee
            trade_log.append(dict(date=ts, symbol=row.get("symbol"), side="SELL",
                                   price=exit_price, shares=shares, gross_value=gross,
                                   fee=fee, reason=row.get("exit_reason", "exit")))
            shares = 0
            entry_price = 0.0

        equity = cash + shares * close
        peak_equity = max(peak_equity, equity)
        dd = (equity / peak_equity - 1) * 100
        drawdowns.append(dd)
        rows.append(dict(date=ts, close=close, cash=round(cash, 2), shares=shares,
                         equity=round(equity, 2)))

    # Close any lingering position at the last bar (shouldn't happen given variants' forced exits)
    if shares > 0 and rows:
        last_row = rows[-1]
        last_close = last_row["close"]
        gross = shares * last_close
        fee = gross * COMMISSION_PCT
        cash += gross - fee
        trade_log.append(dict(date=bars.index[-1], side="SELL", price=last_close,
                               shares=shares, gross_value=gross, fee=fee, reason="forced_end"))
        shares = 0

    equity_df = pd.DataFrame(rows)
    final = float(equity_df["equity"].iloc[-1]) if not equity_df.empty else initial_cash
    trades_df = pd.DataFrame(trade_log)
    round_trips = int(len(trades_df[trades_df["side"] == "SELL"])) if not trades_df.empty else 0
    wins = 0
    pnl_sum = 0.0
    buys = trades_df[trades_df["side"] == "BUY"].reset_index(drop=True) if not trades_df.empty else pd.DataFrame()
    sells = trades_df[trades_df["side"] == "SELL"].reset_index(drop=True) if not trades_df.empty else pd.DataFrame()
    rt = min(len(buys), len(sells))
    for i in range(rt):
        pnl = (sells.loc[i, "price"] - buys.loc[i, "price"]) * buys.loc[i, "shares"] - buys.loc[i, "fee"] - sells.loc[i, "fee"]
        pnl_sum += pnl
        if pnl > 0:
            wins += 1
    win_rate = wins / rt * 100 if rt else 0.0
    max_dd = float(min(drawdowns)) if drawdowns else 0.0
    rets = equity_df["equity"].pct_change().dropna() if not equity_df.empty else pd.Series(dtype=float)
    sharpe = float((rets.mean() / rets.std()) * np.sqrt(252 * 390)) if not rets.empty and rets.std() > 0 else 0.0

    summary = dict(
        initial_cash=initial_cash,
        final_equity=round(final, 3),
        total_return_pct=round((final / initial_cash - 1) * 100, 3),
        max_drawdown_pct=round(max_dd, 3),
        annualized_sharpe=round(sharpe, 3),
        num_trade_records=int(len(trades_df)),
        round_trips=int(rt),
        win_rate_pct=round(win_rate, 2),
        avg_round_trip_pnl=round(pnl_sum / rt, 3) if rt else 0.0,
    )
    return equity_df, summary


def _render_price_with_trades(
    bars: pd.DataFrame,
    trades: pd.DataFrame,
    symbol: str,
    trade_date: pd.Timestamp,
    out_path: Path,
) -> None:
    if bars.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=90)
    ax.plot(bars.index, bars["Close"], color="#1f77b4", linewidth=0.9, label="Close")
    if not trades.empty:
        for _, t in trades.iterrows():
            et = pd.Timestamp(t["entry_time"])
            xt = pd.Timestamp(t["exit_time"])
            ep = float(t["entry_price"])
            xp = float(t["exit_price"])
            color = "#2ca02c" if float(t.get("net_pnl_pct", 0)) >= 0 else "#d62728"
            ax.scatter([et], [ep], marker="^", s=55, color="#2ca02c", zorder=5, edgecolor="black", linewidth=0.3)
            ax.scatter([xt], [xp], marker="v", s=55, color=color, zorder=5, edgecolor="black", linewidth=0.3)
            ax.plot([et, xt], [ep, xp], color=color, alpha=0.35, linewidth=1.0)
    ax.set_title(f"{symbol} {trade_date.date()}  —  {len(trades)} trade(s)", fontsize=10)
    ax.set_ylabel("Price")
    ax.grid(alpha=0.25)
    ax.tick_params(axis="x", labelsize=7, rotation=30)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _render_equity_curve(
    equity_df: pd.DataFrame,
    title: str,
    out_path: Path,
) -> None:
    if equity_df.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 2.8), dpi=90)
    ax.plot(equity_df["date"], equity_df["equity"], color="#333", linewidth=0.8)
    ax.axhline(INITIAL_CASH, color="#888", linestyle="--", linewidth=0.5)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("Equity ($)")
    ax.grid(alpha=0.25)
    ax.tick_params(axis="x", labelsize=7, rotation=30)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-day emitter
# ---------------------------------------------------------------------------
def emit_day(
    variant: str,
    trade_date: pd.Timestamp,
    day_trades: pd.DataFrame,
    day_ret_pct: float,
    out_root: Path,
    render_symbol_pngs: bool = True,
    universe: list[str] | None = None,
) -> None:
    universe = universe if universe is not None else list(UNIVERSE)
    day_dir = out_root / trade_date.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)

    # Day-level trades CSV
    if not day_trades.empty:
        day_trades.to_csv(day_dir / "trades.csv", index=False)
    else:
        pd.DataFrame(columns=["symbol", "entry_time", "entry_price", "exit_time",
                               "exit_price", "exit_reason", "net_pnl_pct"]).to_csv(
            day_dir / "trades.csv", index=False)

    # Per-symbol emission
    per_sym_final_equity = {}
    all_equity_frames: list[pd.DataFrame] = []
    for symbol in universe:
        sym_dir = day_dir / symbol
        sym_dir.mkdir(parents=True, exist_ok=True)
        bars = _bars_for_day(symbol, trade_date)
        if bars.empty:
            continue
        bars.reset_index().rename(columns={"timestamp": "timestamp"}).to_csv(sym_dir / "market_data.csv", index=False)

        sym_trades = day_trades[day_trades["symbol"] == symbol].copy() if not day_trades.empty else pd.DataFrame()

        # signal_data.csv — bars + trade annotations (in_position / entry_here /
        # exit_here / running_pnl_pct). Not as rich as the scanner's prepare_signals
        # output, but mirrors the filename + gives a useful minute-level trade view.
        sig = bars.reset_index().rename(columns={"timestamp": "timestamp"})
        sig["in_position"] = 0
        sig["entry_here"] = 0
        sig["exit_here"] = 0
        sig["running_pnl_pct"] = 0.0
        if not sym_trades.empty:
            for _, t in sym_trades.iterrows():
                et = pd.Timestamp(t["entry_time"])
                xt = pd.Timestamp(t["exit_time"])
                ep = float(t["entry_price"])
                mask = (sig["timestamp"] >= et) & (sig["timestamp"] <= xt)
                sig.loc[mask, "in_position"] = 1
                sig.loc[mask, "running_pnl_pct"] = (sig.loc[mask, "Close"] / ep - 1) * 100
                sig.loc[sig["timestamp"] == et, "entry_here"] = 1
                sig.loc[sig["timestamp"] == xt, "exit_here"] = 1
        sig.to_csv(sym_dir / "signal_data.csv", index=False)

        if not sym_trades.empty:
            sym_trades.to_csv(sym_dir / "trades.csv", index=False)
        else:
            pd.DataFrame(columns=day_trades.columns if not day_trades.empty else ["symbol"]).to_csv(
                sym_dir / "trades.csv", index=False)

        equity_df, summary = _reconstruct_intraday_equity(bars, sym_trades)
        if not equity_df.empty:
            equity_df.to_csv(sym_dir / "equity_curve.csv", index=False)
            all_equity_frames.append(equity_df[["date", "equity"]].rename(columns={"equity": symbol}))
            per_sym_final_equity[symbol] = float(equity_df["equity"].iloc[-1])
        summary["run_metadata"] = dict(
            symbol=symbol, date=trade_date.strftime("%Y-%m-%d"), variant=variant,
            source="reconstructed_from_trade_log",
        )
        (sym_dir / "backtest_summary.json").write_text(json.dumps(summary, indent=2))

        if render_symbol_pngs:
            _render_price_with_trades(bars, sym_trades, symbol, trade_date,
                                        sym_dir / "market_data_with_trades.png")
            _render_equity_curve(equity_df, f"{symbol} {trade_date.date()} equity",
                                   sym_dir / "equity_curve.png")

    # Day-level equity curve (average of per-symbol equity by timestamp, equal-weight portfolio)
    if all_equity_frames:
        merged = all_equity_frames[0]
        for f in all_equity_frames[1:]:
            merged = merged.merge(f, on="date", how="outer")
        merged = merged.sort_values("date").ffill()
        sym_cols = [c for c in merged.columns if c != "date"]
        merged["equity"] = merged[sym_cols].mean(axis=1)
        day_equity = merged[["date", "equity"]]
        day_equity.to_csv(day_dir / "equity_curve.csv", index=False)
        _render_equity_curve(day_equity, f"{variant} {trade_date.date()} portfolio equity",
                               day_dir / "equity_curve.png")

    (day_dir / "day_summary.json").write_text(json.dumps(dict(
        variant=variant,
        date=trade_date.strftime("%Y-%m-%d"),
        portfolio_return_pct=round(float(day_ret_pct), 4),
        num_trades=int(len(day_trades)),
        symbols_traded=sorted(day_trades["symbol"].unique().tolist()) if not day_trades.empty else [],
    ), indent=2))


# ---------------------------------------------------------------------------
# Year-level emitter
# ---------------------------------------------------------------------------
def emit_year_overview(
    variant: str,
    daily_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    out_root: Path,
    universe: list[str] | None = None,
) -> None:
    universe = universe if universe is not None else list(UNIVERSE)
    ret_col = "portfolio_return_pct" if "portfolio_return_pct" in daily_df.columns else "scanner_ret_pct"
    daily_df = daily_df.copy()
    daily_df["date"] = pd.to_datetime(daily_df["date"])
    daily_df = daily_df.sort_values("date").reset_index(drop=True)
    daily_df["cum_return_pct"] = ((1 + daily_df[ret_col] / 100).cumprod() - 1) * 100
    daily_df["equity"] = INITIAL_CASH * (1 + daily_df["cum_return_pct"] / 100)

    # Equity curve
    fig, ax = plt.subplots(figsize=(9, 3.3), dpi=100)
    ax.plot(daily_df["date"], daily_df["equity"], color="#1f77b4", linewidth=1.2)
    ax.axhline(INITIAL_CASH, color="#888", linestyle="--", linewidth=0.5)
    final_eq = float(daily_df["equity"].iloc[-1])
    total_ret = final_eq / INITIAL_CASH - 1
    ax.set_title(f"{variant} — equity curve  (total {total_ret * 100:+.2f}%)", fontsize=11)
    ax.set_ylabel("Equity ($)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_root / f"ytd_{variant}_equity.png")
    plt.close(fig)

    # Returns histogram + daily bar
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), dpi=100)
    ax = axes[0]
    colors = ["#d62728" if r < 0 else "#2ca02c" for r in daily_df[ret_col]]
    ax.bar(daily_df["date"], daily_df[ret_col], color=colors, width=1.0, alpha=0.85)
    ax.axhline(0, color="#555", linewidth=0.5)
    ax.set_title(f"{variant} — daily returns", fontsize=11)
    ax.set_ylabel("%")
    ax.grid(alpha=0.3)
    ax = axes[1]
    rets = daily_df[ret_col].astype(float).values
    if len(rets) > 0:
        ax.hist(rets, bins=40, color="#4682b4", alpha=0.8)
    ax.axvline(0, color="#555", linewidth=0.5)
    ax.set_title("Distribution", fontsize=11)
    ax.set_xlabel("Daily return (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_root / f"ytd_{variant}_returns.png")
    plt.close(fig)

    # Symbol contribution (from trade log)
    contrib = pd.Series(dtype=float)
    if not trades_df.empty and "symbol" in trades_df.columns and "net_pnl_pct" in trades_df.columns:
        contrib = trades_df.groupby("symbol")["net_pnl_pct"].sum().sort_values()
    else:
        contrib = pd.Series({s: 0.0 for s in universe})
    contrib.to_csv(out_root / "ytd_symbol_contribution.csv", header=["sum_net_pnl_pct"])

    fig, ax = plt.subplots(figsize=(7, 3.3), dpi=100)
    colors = ["#d62728" if v < 0 else "#2ca02c" for v in contrib.values]
    ax.barh(contrib.index, contrib.values, color=colors, alpha=0.85)
    ax.axvline(0, color="#555", linewidth=0.5)
    ax.set_title(f"{variant} — cumulative net P&L % by symbol", fontsize=11)
    ax.set_xlabel("Sum of per-trade net P&L %")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(out_root / "ytd_symbol_contribution.png")
    plt.close(fig)

    # Per-year + combined summary
    rows = []
    for scope, grp in ([("combined", daily_df)] +
                       [(str(y), daily_df[daily_df["date"].dt.year == y])
                        for y in sorted(daily_df["date"].dt.year.unique())]):
        stats = _series_stats(grp[ret_col])
        stats["scope"] = scope
        stats["num_trades"] = int(len(trades_df[pd.to_datetime(trades_df["date"]).dt.year == int(scope)])) \
            if scope != "combined" else int(len(trades_df))
        rows.append(stats)
    summary_df = pd.DataFrame(rows)[
        ["scope", "trading_days", "total_return_pct", "ann_vol_pct", "ann_sharpe",
         "hit_rate_pct", "best_day_pct", "worst_day_pct", "num_trades"]
    ]
    summary_df.to_csv(out_root / f"ytd_{variant}_summary.csv", index=False)
    (out_root / f"ytd_{variant}_summary.json").write_text(
        json.dumps({r["scope"]: {k: v for k, v in r.items() if k != "scope"} for r in rows}, indent=2)
    )


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------
def run_variant(label: str, src: VariantSource, *, render_symbol_pngs: bool = True,
                 max_days: int | None = None, skip_existing: bool = False) -> None:
    out_root = HERE / f"results_report_{label}"
    out_root.mkdir(parents=True, exist_ok=True)

    if not src.daily_csv.exists():
        print(f"  [skip] {label} — no daily CSV at {src.daily_csv}")
        return

    daily_df = pd.read_csv(src.daily_csv)
    if "portfolio_return_pct" not in daily_df.columns and src.return_col in daily_df.columns:
        daily_df = daily_df.rename(columns={src.return_col: "portfolio_return_pct"})

    if src.trades_csv.exists():
        trades_df = pd.read_csv(src.trades_csv)
    else:
        trades_df = pd.DataFrame(columns=["symbol", "date", "entry_time", "entry_price",
                                            "exit_time", "exit_price", "exit_reason", "net_pnl_pct"])

    if not trades_df.empty and "date" in trades_df.columns:
        trades_df["date"] = pd.to_datetime(trades_df["date"])

    universe = _universe_for_variant(daily_df, trades_df)
    print(f"\n[{label}] daily rows={len(daily_df)}  trades={len(trades_df)}  "
          f"universe={universe}  out={out_root.name}")

    emit_year_overview(label, daily_df, trades_df, out_root, universe=universe)

    dates = sorted(pd.to_datetime(daily_df["date"]).unique())
    if max_days:
        dates = dates[:max_days]
    total = len(dates)
    skipped = 0
    for i, d in enumerate(dates, start=1):
        trade_date = pd.Timestamp(d)
        # If this day folder already has day_summary.json, treat it as complete
        # and skip re-rendering — saves ~30k matplotlib calls when resuming.
        if skip_existing and (out_root / trade_date.strftime("%Y-%m-%d") / "day_summary.json").exists():
            skipped += 1
            continue
        day_trades = trades_df[pd.to_datetime(trades_df["date"]).dt.normalize() == trade_date.normalize()] \
            if not trades_df.empty else pd.DataFrame()
        row = daily_df[pd.to_datetime(daily_df["date"]).dt.normalize() == trade_date.normalize()]
        day_ret = float(row["portfolio_return_pct"].iloc[0]) if not row.empty else 0.0
        emit_day(label, trade_date, day_trades, day_ret, out_root,
                  render_symbol_pngs=render_symbol_pngs, universe=universe)
        if i % 25 == 0 or i == total:
            print(f"  [{label}] {i}/{total} days rendered (skipped {skipped})", flush=True)


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate scanner-parity reports for each variant.")
    parser.add_argument("--variants", nargs="*", default=None,
                        help="Subset of variant labels to render (default: all)")
    parser.add_argument("--max-days", type=int, default=None,
                        help="Stop after N days (smoke-test mode)")
    parser.add_argument("--no-symbol-pngs", action="store_true",
                        help="Skip per-symbol PNGs (faster; keeps CSVs).")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip days whose day_summary.json already exists (resume mode).")
    args = parser.parse_args(list(argv) if argv is not None else None)

    selected = args.variants or list(VARIANTS.keys())
    missing = [v for v in selected if v not in VARIANTS]
    if missing:
        sys.exit(f"unknown variant(s): {missing}. known: {list(VARIANTS)}")

    render_pngs = not args.no_symbol_pngs
    print(f"Rendering variants: {selected}")
    print(f"  symbol PNGs: {'yes' if render_pngs else 'no'}")
    if args.max_days:
        print(f"  max days: {args.max_days}")

    for label in selected:
        run_variant(label, VARIANTS[label], render_symbol_pngs=render_pngs,
                     max_days=args.max_days, skip_existing=args.skip_existing)

    print("\nDone.")


if __name__ == "__main__":
    main()

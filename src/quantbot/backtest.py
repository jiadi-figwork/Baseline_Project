from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math

import pandas as pd


@dataclass
class BacktestResult:
    summary: dict[str, Any]
    trades: pd.DataFrame
    equity_curve: pd.DataFrame


def _max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = (equity / running_max) - 1.0
    return float(drawdown.min()) if not drawdown.empty else 0.0


def _annualization_factor(index: pd.Index) -> float:
    if len(index) < 2:
        return 252 ** 0.5
    times = pd.to_datetime(index)
    deltas = pd.Series(times[1:] - times[:-1]).dt.total_seconds().dropna()
    if deltas.empty:
        return 252 ** 0.5
    median_seconds = float(deltas.median())
    if median_seconds <= 90:
        periods_per_year = 252 * 390
    elif median_seconds <= 5 * 60 + 60:
        periods_per_year = 252 * 78
    elif median_seconds <= 15 * 60 + 60:
        periods_per_year = 252 * 26
    elif median_seconds <= 30 * 60 + 60:
        periods_per_year = 252 * 13
    elif median_seconds <= 60 * 60 + 120:
        periods_per_year = 252 * 7
    else:
        periods_per_year = 252
    return periods_per_year ** 0.5


def run_backtest(
    data: pd.DataFrame,
    initial_cash: float,
    position_size_pct: float,
    commission_pct: float,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> BacktestResult:
    """Bar-by-bar backtest supporting five exit mechanisms:

    1. Hard stop-loss      — fixed % below entry price (stop_loss_pct).
    2. Take-profit         — fixed % above entry price (take_profit_pct).
    3. Profit giveback     — once the trade has traded above entry at some
                             point, sell when the current close has given
                             back more than `profit_giveback_pct` of the
                             unrealised gain from that peak, i.e.
                             (peak - close) / (peak - entry) >= threshold.
                             Requires peak > entry (never fires if the
                             trade never went green).  Read per-bar from
                             the `profit_giveback_pct` column written by
                             prepare_signals(); set to 0.0 or omit the
                             column to disable.
    4. Drawdown from peak  — price falls more than `drawdown_from_peak_pct`
                             below the highest close seen since entry.
                             The threshold is read from the `drawdown_from_peak_pct`
                             column written by prepare_signals().  Set to 0.0
                             or omit the column to disable.
    5. Signal exit         — sell_signal column is True.

    ATR dynamic stop: when `atr_stop_price` column is present it overrides
    stop_loss_pct for that bar.
    """
    cash = float(initial_cash)
    shares = 0
    entry_price: float | None = None
    peak_since_entry: float | None = None      # highest close since entry
    dynamic_stop_price: float | None = None
    uses_dynamic_stop = "atr_stop_price" in data.columns
    uses_peak_drawdown = "drawdown_from_peak_pct" in data.columns
    uses_profit_giveback = "profit_giveback_pct" in data.columns

    trades: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = []

    for dt, row in data.iterrows():
        close = float(row["Close"])
        buy_signal  = bool(row["buy_signal"])
        sell_signal = bool(row["sell_signal"])

        # Update running peak for any open position
        if shares > 0 and peak_since_entry is not None:
            if close > peak_since_entry:
                peak_since_entry = close

        # ------------------------------------------------------------------
        # Determine exit reason
        # ------------------------------------------------------------------
        exit_reason: str | None = None
        if shares > 0 and entry_price is not None:

            # Hard stop (disabled when stop_loss_pct <= 0)
            stop_hit = False
            if uses_dynamic_stop and dynamic_stop_price is not None:
                stop_hit = close <= dynamic_stop_price
            elif stop_loss_pct > 0:
                stop_hit = close <= entry_price * (1 - stop_loss_pct)

            if stop_hit:
                exit_reason = "stop_loss"

            # Take-profit (disabled when take_profit_pct <= 0)
            elif take_profit_pct > 0 and close >= entry_price * (1 + take_profit_pct):
                exit_reason = "take_profit"

            else:
                # Sell condition 1: profit giveback from post-entry peak.
                # Only fires once peak > entry (i.e. the trade went green at
                # some point); protects trades that round-trip back to losers
                # before the MA crossover signals an exit.
                #   giveback = (peak - close) / (peak - entry)
                #   sell when giveback >= profit_giveback_pct
                if uses_profit_giveback and peak_since_entry is not None and peak_since_entry > entry_price:
                    giveback_threshold = float(row["profit_giveback_pct"])
                    if giveback_threshold > 0.0:
                        unrealised_gain = peak_since_entry - entry_price
                        giveback = (peak_since_entry - close) / unrealised_gain
                        if giveback >= giveback_threshold:
                            exit_reason = "profit_giveback"

                # Sell condition 2: drawdown from session peak (only when threshold > 0)
                if exit_reason is None and uses_peak_drawdown and peak_since_entry is not None:
                    dd_threshold = float(row["drawdown_from_peak_pct"])
                    if dd_threshold > 0.0 and close < peak_since_entry * (1 - dd_threshold):
                        exit_reason = "peak_drawdown"

                # Signal exits (crossover, slope flat, deceleration)
                # Checked independently so a disabled peak-drawdown doesn't block it
                if exit_reason is None and sell_signal:
                    exit_reason = "signal_exit"

        # ------------------------------------------------------------------
        # Execute exit
        # ------------------------------------------------------------------
        if shares > 0 and exit_reason is not None:
            gross = shares * close
            fee   = gross * commission_pct
            cash += gross - fee
            trades.append({
                "date": dt, "side": "SELL", "price": close,
                "shares": shares, "gross_value": gross, "fee": fee,
                "reason": exit_reason,
            })
            shares = 0
            entry_price = None
            peak_since_entry = None
            dynamic_stop_price = None

        # ------------------------------------------------------------------
        # Execute entry
        # ------------------------------------------------------------------
        if shares == 0 and buy_signal:
            budget = cash * position_size_pct
            candidate_shares = math.floor(budget / (close * (1 + commission_pct)))
            if candidate_shares > 0:
                gross = candidate_shares * close
                fee   = gross * commission_pct
                cash -= gross + fee
                shares = candidate_shares
                entry_price = close
                peak_since_entry = close

                if uses_dynamic_stop and not pd.isna(row.get("atr_stop_price", float("nan"))):
                    dynamic_stop_price = float(row["atr_stop_price"])
                else:
                    dynamic_stop_price = None

                trades.append({
                    "date": dt, "side": "BUY", "price": close,
                    "shares": shares, "gross_value": gross, "fee": fee,
                    "reason": "signal_entry",
                })

        equity_rows.append({
            "date": dt, "close": close, "cash": cash,
            "shares": shares, "equity": cash + shares * close,
            "peak_since_entry": peak_since_entry if shares > 0 else None,
        })

    # ------------------------------------------------------------------
    # Force-close any open position at end of session
    # ------------------------------------------------------------------
    if shares > 0:
        last_dt    = data.index[-1]
        last_close = float(data.iloc[-1]["Close"])
        gross = shares * last_close
        fee   = gross * commission_pct
        cash += gross - fee
        trades.append({
            "date": last_dt, "side": "SELL", "price": last_close,
            "shares": shares, "gross_value": gross, "fee": fee,
            "reason": "forced_end",
        })
        equity_rows[-1].update({"cash": cash, "shares": 0,
                                 "equity": cash, "peak_since_entry": None})

    trades_df = pd.DataFrame(
        trades, columns=["date", "side", "price", "shares",
                         "gross_value", "fee", "reason"]
    )
    equity_df = pd.DataFrame(equity_rows)

    final_equity  = float(equity_df["equity"].iloc[-1]) if not equity_df.empty else initial_cash
    total_return  = (final_equity / initial_cash) - 1.0

    returns = equity_df["equity"].pct_change().dropna() if not equity_df.empty else pd.Series(dtype=float)
    sharpe  = 0.0
    if not returns.empty and returns.std() > 0:
        sharpe = float((returns.mean() / returns.std()) * _annualization_factor(equity_df["date"]))

    if trades_df.empty:
        buy_trades  = pd.DataFrame(columns=trades_df.columns)
        sell_trades = pd.DataFrame(columns=trades_df.columns)
        completed_round_trips = 0
    else:
        buy_trades  = trades_df[trades_df["side"] == "BUY"].reset_index(drop=True)
        sell_trades = trades_df[trades_df["side"] == "SELL"].reset_index(drop=True)
        completed_round_trips = min(len(buy_trades), len(sell_trades))

    wins = 0
    pnl_values: list[float] = []
    for i in range(completed_round_trips):
        br, sr = buy_trades.iloc[i], sell_trades.iloc[i]
        pnl = (sr["price"] - br["price"]) * br["shares"] - br["fee"] - sr["fee"]
        pnl_values.append(float(pnl))
        if pnl > 0:
            wins += 1

    # Exit reason breakdown
    exit_counts: dict[str, int] = {}
    for reason in ["stop_loss", "take_profit", "profit_giveback", "peak_drawdown", "signal_exit", "forced_end"]:
        exit_counts[f"exits_{reason}"] = int(
            (trades_df["reason"] == reason).sum() if not trades_df.empty else 0
        )

    summary: dict[str, Any] = {
        "initial_cash":        round(initial_cash, 2),
        "final_equity":        round(final_equity, 2),
        "total_return_pct":    round(total_return * 100, 2),
        "max_drawdown_pct":    round(_max_drawdown(equity_df["equity"]) * 100, 2) if not equity_df.empty else 0.0,
        "annualized_sharpe":   round(sharpe, 3),
        "num_trade_records":   int(len(trades_df)),
        "round_trips":         int(completed_round_trips),
        "win_rate_pct":        round((wins / completed_round_trips) * 100, 2) if completed_round_trips else 0.0,
        "avg_round_trip_pnl":  round(sum(pnl_values) / len(pnl_values), 2) if pnl_values else 0.0,
        **exit_counts,
    }

    return BacktestResult(summary=summary, trades=trades_df, equity_curve=equity_df)
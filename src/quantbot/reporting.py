from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd

from .backtest import BacktestResult


def _json_default(obj):
    if is_dataclass(obj):
        return asdict(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return str(obj)


def _to_ny_naive_index(index_like) -> pd.DatetimeIndex:
    idx = pd.to_datetime(index_like)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    return idx


def _to_ny_naive_series(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series)
    if getattr(values.dt, "tz", None) is not None:
        values = values.dt.tz_convert("America/New_York").dt.tz_localize(None)
    return values


def _plot_market_data_with_trades(
    market_data: pd.DataFrame,
    signals: pd.DataFrame,
    trades: pd.DataFrame,
    out_path: Path,
    symbol: str | None = None,
) -> None:
    if market_data.empty:
        return

    chart_df = market_data.copy().sort_index()
    chart_df.index = _to_ny_naive_index(chart_df.index)

    signal_df = signals.copy().sort_index() if signals is not None else pd.DataFrame()
    if not signal_df.empty:
        signal_df.index = _to_ny_naive_index(signal_df.index)

    buy_trades = pd.DataFrame(columns=["date", "price"])
    sell_trades = pd.DataFrame(columns=["date", "price"])
    if not trades.empty:
        plotted_trades = trades.copy()
        plotted_trades["date"] = _to_ny_naive_series(plotted_trades["date"])
        buy_trades = plotted_trades[plotted_trades["side"] == "BUY"]
        sell_trades = plotted_trades[plotted_trades["side"] == "SELL"]

    fig, (ax_price, ax_slope) = plt.subplots(
        2,
        1,
        figsize=(14, 9),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    ax_price.plot(chart_df.index, chart_df["Close"], label="Close")

    if not signal_df.empty and "sma_short" in signal_df.columns:
        ax_price.plot(signal_df.index, signal_df["sma_short"], label="Short MA")
    if not signal_df.empty and "sma_long" in signal_df.columns:
        ax_price.plot(signal_df.index, signal_df["sma_long"], label="Long MA")

    buy_signal_df = pd.DataFrame()
    sell_signal_df = pd.DataFrame()

    if not buy_trades.empty:
        ax_price.scatter(
            buy_trades["date"],
            buy_trades["price"],
            marker="^",
            s=130,
            label="EXEC BUY",
        )

    if not sell_trades.empty:
        ax_price.scatter(
            sell_trades["date"],
            sell_trades["price"],
            marker="v",
            s=130,
            label="EXEC SELL",
        )

    if not signal_df.empty and "short_ma_slope" in signal_df.columns:
        ax_slope.plot(signal_df.index, signal_df["short_ma_slope"], label="Short MA Slope")
    if not signal_df.empty and "long_ma_slope" in signal_df.columns:
        ax_slope.plot(signal_df.index, signal_df["long_ma_slope"], label="Long MA Slope")
    ax_slope.axhline(0.0, linewidth=1)

    def _annotate_exec_buys(ax, event_df: pd.DataFrame) -> None:
        if event_df.empty or signal_df.empty:
            return
        for _, trade in event_df.iterrows():
            ts = trade["date"]
            if ts not in signal_df.index:
                continue
            row = signal_df.loc[ts]
            label = (
                f"BUY\n"
                f"shortMA={row.get('sma_short', float('nan')):.2f}\n"
                f"longMA={row.get('sma_long', float('nan')):.2f}\n"
                f"shortSlope={row.get('short_ma_slope', float('nan')):.5f}\n"
                f"longSlope={row.get('long_ma_slope', float('nan')):.5f}"
            )
            ax.annotate(
                label,
                xy=(ts, row["Close"]),
                xytext=(0, 16),
                textcoords="offset points",
                fontsize=7,
                ha="center",
                va="bottom",
                bbox={"boxstyle": "round,pad=0.2", "alpha": 0.25},
                arrowprops={"arrowstyle": "-", "alpha": 0.25},
            )

    _annotate_exec_buys(ax_price, buy_trades)

    title = "Market Data with Buy/Sell Actions"
    if symbol:
        title = f"{symbol} Market Data with Buy/Sell Actions"
    ax_price.set_title(title)
    ax_price.set_ylabel("Price / MA")
    ax_price.legend(loc="upper left")
    ax_slope.set_ylabel("MA Slopes")
    ax_slope.set_xlabel("Date")
    ax_slope.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_backtest_outputs(
    result: BacktestResult,
    out_dir: Path,
    market_data: pd.DataFrame | None = None,
    signal_data: pd.DataFrame | None = None,
    symbol: str | None = None,
    run_metadata: dict | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "backtest_summary.json"
    trades_path = out_dir / "trades.csv"
    equity_csv_path = out_dir / "equity_curve.csv"
    equity_png_path = out_dir / "equity_curve.png"
    market_png_path = out_dir / "market_data_with_trades.png"

    payload = dict(result.summary)
    if run_metadata:
        payload["run_metadata"] = run_metadata

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_default)

    result.trades.to_csv(trades_path, index=False)
    result.equity_curve.to_csv(equity_csv_path, index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(result.equity_curve["date"], result.equity_curve["equity"])
    plt.xlabel("Date")
    plt.ylabel("Equity")
    plt.title("Backtest Equity Curve")
    plt.tight_layout()
    plt.savefig(equity_png_path, dpi=150)
    plt.close()

    if market_data is not None:
        raw_to_save = market_data.copy()
        raw_to_save.index = _to_ny_naive_index(raw_to_save.index)
        raw_to_save.to_csv(out_dir / "market_data.csv")

    if signal_data is not None:
        signal_to_save = signal_data.copy()
        signal_to_save.index = _to_ny_naive_index(signal_to_save.index)
        signal_to_save.to_csv(out_dir / "signal_data.csv")

    if market_data is not None:
        _plot_market_data_with_trades(
            market_data=market_data,
            signals=signal_data if signal_data is not None else pd.DataFrame(),
            trades=result.trades,
            out_path=market_png_path,
            symbol=symbol,
        )

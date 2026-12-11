from __future__ import annotations

import os
import time
from typing import Any

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

from .date_utils import compute_history_start, resolve_trade_date
from .strategy import prepare_signals


TIMEFRAME_MAP = {
    '1Min': TimeFrame(1, TimeFrameUnit.Minute),
    '5Min': TimeFrame(5, TimeFrameUnit.Minute),
    '15Min': TimeFrame(15, TimeFrameUnit.Minute),
    '30Min': TimeFrame(30, TimeFrameUnit.Minute),
    '1Hour': TimeFrame(1, TimeFrameUnit.Hour),
    '1Day': TimeFrame(1, TimeFrameUnit.Day),
}


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f'Missing environment variable: {name}')
    return value


def _get_latest_signal(symbol: str, lookback_days: int, strategy_cfg: dict[str, Any], timeframe: str, as_of_date: pd.Timestamp | None = None, feed: str = 'iex') -> pd.DataFrame:
    api_key = _require_env('ALPACA_API_KEY')
    secret_key = _require_env('ALPACA_SECRET_KEY')

    data_client = StockHistoricalDataClient(api_key, secret_key)
    resolved_as_of = resolve_trade_date(as_of_date.strftime('%Y-%m-%d') if as_of_date is not None else None)
    if timeframe == '1Day':
        history_end = resolved_as_of + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    else:
        history_end = resolved_as_of.normalize() + pd.Timedelta(hours=16)
    strategy_history_start = compute_history_start(history_end, strategy_cfg, interval=timeframe)
    manual_history_start = history_end - pd.Timedelta(days=int(lookback_days))
    history_start = min(strategy_history_start, manual_history_start)

    tf = TIMEFRAME_MAP.get(timeframe)
    if tf is None:
        raise ValueError(f'Unsupported timeframe: {timeframe}. Supported: {sorted(TIMEFRAME_MAP)}')

    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=tf,
        start=history_start.to_pydatetime(),
        end=history_end.to_pydatetime(),
        feed=feed,
    )
    bars = data_client.get_stock_bars(request).df
    if bars.empty:
        raise RuntimeError(f'No Alpaca bars returned for {symbol} through {history_end}')

    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.xs(symbol)

    bars = bars.rename(columns={'open':'Open','high':'High','low':'Low','close':'Close','volume':'Volume'})
    bars = bars[['Open','High','Low','Close','Volume']].copy()
    bars.index = pd.to_datetime(bars.index).tz_localize(None)

    signals = prepare_signals(bars, strategy_cfg)
    signals = signals.loc[signals.index <= history_end].copy()
    if signals.empty:
        raise RuntimeError(
            f'No signal-ready bars available for {symbol} on or before {history_end}. Increase lookback_days or choose a later date.'
        )
    return signals


def run_paper_trade_once(cfg: dict[str, Any], as_of_date: str | None = None, submit_order: bool = False) -> None:
    pt_cfg = cfg['paper_trading']
    strat_cfg = cfg['strategy']

    if not bool(pt_cfg.get('enabled', False)):
        raise RuntimeError('paper_trading.enabled is false in config')

    symbol = str(pt_cfg['symbol'])
    timeframe = str(pt_cfg.get('timeframe', '1Day'))
    lookback_days = int(pt_cfg.get('lookback_days', 30))
    qty = int(pt_cfg.get('qty', 1))
    trade_date = resolve_trade_date(as_of_date, pt_cfg.get('trade_date'))
    feed = str(pt_cfg.get('data_feed', 'iex'))

    api_key = _require_env('ALPACA_API_KEY')
    secret_key = _require_env('ALPACA_SECRET_KEY')

    trading_client = TradingClient(api_key, secret_key, paper=True)
    latest = _get_latest_signal(symbol, lookback_days, strat_cfg, timeframe, as_of_date=trade_date, feed=feed)
    last_row = latest.iloc[-1]
    last_bar_time = pd.Timestamp(latest.index[-1])

    position_qty = 0
    try:
        pos = trading_client.get_open_position(symbol)
        position_qty = int(float(pos.qty))
    except Exception:
        position_qty = 0

    print(f'Signal evaluation date: {trade_date.date()}')
    print(f'Latest available bar time: {last_bar_time}')
    print(f"Close={last_row['Close']:.2f}, buy_signal={bool(last_row['buy_signal'])}, sell_signal={bool(last_row['sell_signal'])}")
    print(f'Current position qty: {position_qty}')

    if not submit_order:
        print('Preview mode only. No order submitted. Re-run with --submit-order to place the order in Alpaca paper trading.')
        return

    if trade_date.normalize() != pd.Timestamp.utcnow().tz_localize(None).normalize():
        raise RuntimeError('Historical-date order submission is disabled. Use --date only for signal preview, or omit it to trade today.')

    if bool(last_row['buy_signal']) and position_qty == 0:
        order = MarketOrderRequest(symbol=symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY)
        submitted = trading_client.submit_order(order_data=order)
        print(f'Submitted BUY order: {submitted.id}')
    elif bool(last_row['sell_signal']) and position_qty > 0:
        order = MarketOrderRequest(symbol=symbol, qty=position_qty, side=OrderSide.SELL, time_in_force=TimeInForce.DAY)
        submitted = trading_client.submit_order(order_data=order)
        print(f'Submitted SELL order: {submitted.id}')
    else:
        print('No order submitted.')


def run_paper_trade_loop(cfg: dict[str, Any], poll_seconds: int = 15) -> None:
    pt_cfg = cfg['paper_trading']
    timeframe = str(pt_cfg.get('timeframe', '1Min'))
    last_processed_bar = None
    while True:
        try:
            latest = _get_latest_signal(
                symbol=str(pt_cfg['symbol']),
                lookback_days=int(pt_cfg.get('lookback_days', 30)),
                strategy_cfg=cfg['strategy'],
                timeframe=timeframe,
                feed=str(pt_cfg.get('data_feed', 'iex')),
            )
            latest_bar = pd.Timestamp(latest.index[-1])
            if last_processed_bar is None or latest_bar > last_processed_bar:
                print(f'New completed bar detected at {latest_bar}. Evaluating trade.')
                run_paper_trade_once(cfg, submit_order=True)
                last_processed_bar = latest_bar
        except Exception as exc:
            print(f'Loop iteration failed: {exc}')
        time.sleep(max(1, int(poll_seconds)))

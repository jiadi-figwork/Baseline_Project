from pathlib import Path
import argparse
import json

from src.quantbot.config import load_config
from src.quantbot.data import download_ohlcv
from src.quantbot.strategy import prepare_signals
from src.quantbot.backtest import run_backtest
from src.quantbot.reporting import save_backtest_outputs
from src.quantbot.date_utils import compute_history_start, filter_execution_window, resolve_backtest_dates


def main() -> None:
    parser = argparse.ArgumentParser(description='Run stock strategy backtest')
    parser.add_argument('--config', required=True, help='Path to YAML config file')
    parser.add_argument('--start-date', help='Override backtest start date (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)')
    parser.add_argument('--end-date', help='Override backtest end date (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)')
    parser.add_argument('--date', help='Run the backtest only for a single execution date (YYYY-MM-DD)')
    args = parser.parse_args()

    cfg = load_config(args.config)
    bt = cfg['backtest']
    strat = cfg['strategy']
    interval = str(bt.get('interval', '1Day'))
    provider = str(bt.get('provider', 'yfinance'))

    execution_start, execution_end = resolve_backtest_dates(
        bt,
        cli_start=args.start_date,
        cli_end=args.end_date,
        cli_date=args.date,
    )
    history_start = compute_history_start(execution_start, strat, interval=interval)

    data = download_ohlcv(
        bt['symbol'],
        history_start.isoformat(),
        execution_end.isoformat(),
        interval=interval,
        provider=provider,
        provider_kwargs=bt,
    )
    execution_market_data = filter_execution_window(data, execution_start, execution_end)
    if execution_market_data.empty:
        raise ValueError(
            f'No market bars found for execution window {execution_start} to {execution_end}. '
            'Make sure the market was open during that period and the provider returned intraday data.'
        )

    signals = prepare_signals(data, strat)
    execution_signals = filter_execution_window(signals, execution_start, execution_end)
    if execution_signals.empty:
        raise ValueError(
            f'No signal-ready bars found for execution window {execution_start} to {execution_end}. '
            'Try an earlier start date, a longer lookback, or make sure the market was open during that period.'
        )

    result = run_backtest(
        data=execution_signals,
        initial_cash=float(bt['initial_cash']),
        position_size_pct=float(bt['position_size_pct']),
        commission_pct=float(bt['commission_pct']),
        stop_loss_pct=float(strat['stop_loss_pct']),
        take_profit_pct=float(strat['take_profit_pct']),
    )

    out_dir = Path('results')
    out_dir.mkdir(parents=True, exist_ok=True)
    save_backtest_outputs(
        result,
        out_dir,
        market_data=execution_market_data,
        signal_data=execution_signals,
        symbol=bt['symbol'],
        run_metadata={
            'symbol': bt['symbol'],
            'provider': provider,
            'interval': interval,
            'execution_start': execution_start.isoformat(),
            'execution_end': execution_end.isoformat(),
            'history_start': history_start.isoformat(),
        },
    )

    print()
    print('Backtest complete. Summary:')
    print()
    print(json.dumps(result.summary, indent=2, default=str))
    print()
    print(f'Execution window: {execution_start} -> {execution_end}')
    print(f'History preload start: {history_start}')
    print()
    print(f'Saved outputs to: {out_dir.resolve()}')
    print(f"Saved market/trade chart to: {(out_dir / 'market_data_with_trades.png').resolve()}")


if __name__ == '__main__':
    main()

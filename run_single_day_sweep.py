from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
from typing import Any

from src.quantbot.backtest import run_backtest
from src.quantbot.config import load_config
from src.quantbot.data import download_ohlcv
from src.quantbot.date_utils import compute_history_start, filter_execution_window, resolve_backtest_dates
from src.quantbot.reporting import save_backtest_outputs
from src.quantbot.strategy import prepare_signals


PRESET_STRATEGIES: dict[str, dict[str, Any]] = {
    # Sensitive — fires quickly on any crossover with modest gap confirmation.
    # Good for fast-moving stocks; higher trade frequency.
    'sensitive': {
        'short_window': 5,
        'long_window': 15,
        'use_ema': True,
        'buy_cumsum_threshold': 0.001,
        'max_drawdown_from_peak_pct': 0.005,
        'stop_loss_pct': 0.01,
        'take_profit_pct': 0.03,
    },
    # Balanced — default setting; requires a meaningful gap over ~10–20 bars.
    'balanced': {
        'short_window': 5,
        'long_window': 20,
        'use_ema': True,
        'buy_cumsum_threshold': 0.002,
        'max_drawdown_from_peak_pct': 0.005,
        'stop_loss_pct': 0.01,
        'take_profit_pct': 0.03,
    },
    # Patient — demands a wider or longer gap before entering.
    # Fewer trades, but each entry has stronger trend confirmation.
    'patient': {
        'short_window': 6,
        'long_window': 25,
        'use_ema': True,
        'buy_cumsum_threshold': 0.004,
        'max_drawdown_from_peak_pct': 0.005,
        'stop_loss_pct': 0.01,
        'take_profit_pct': 0.03,
    },
}


def _merge_strategy(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    merged.update(override)
    return merged


def _run_one(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    bt = cfg['backtest']
    strat = cfg['strategy']
    interval = str(bt.get('interval', '1Day'))
    provider = str(bt.get('provider', 'yfinance'))

    execution_start, execution_end = resolve_backtest_dates(bt)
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
        raise ValueError(f"No market bars for {bt['symbol']} in execution window")

    signals_full = prepare_signals(data, strat)
    signals = filter_execution_window(signals_full, execution_start, execution_end)
    if signals.empty:
        raise ValueError(f"No signal-ready bars found for {bt['symbol']} in execution window")

    result = run_backtest(
        data=signals,
        initial_cash=float(bt['initial_cash']),
        position_size_pct=float(bt['position_size_pct']),
        commission_pct=float(bt['commission_pct']),
        stop_loss_pct=float(strat['stop_loss_pct']),
        take_profit_pct=float(strat['take_profit_pct']),
    )

    save_backtest_outputs(
        result,
        out_dir,
        market_data=execution_market_data,
        signal_data=signals,
        symbol=str(bt['symbol']),
        run_metadata={
            'execution_start': execution_start,
            'execution_end': execution_end,
            'history_start': history_start,
            'strategy': strat,
        },
    )

    summary = dict(result.summary)
    summary['symbol'] = str(bt['symbol'])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description='Run same-day multi-symbol sweep for the simplified MA trend strategy')
    parser.add_argument('--config', required=True, help='Path to YAML config file')
    parser.add_argument('--date', required=True, help='Trading day in YYYY-MM-DD')
    parser.add_argument('--symbols', nargs='*', default=['NVDA', 'AAPL', 'MSFT', 'AMZN', 'META'], help='Symbols to test')
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    base_cfg['backtest']['start'] = f"{args.date}T09:30:00"
    base_cfg['backtest']['end'] = f"{args.date}T16:00:00"

    out_root = Path('results_sweep') / args.date
    out_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for symbol in args.symbols:
        for preset_name, preset in PRESET_STRATEGIES.items():
            cfg = copy.deepcopy(base_cfg)
            cfg['backtest']['symbol'] = symbol
            cfg['strategy'] = _merge_strategy(cfg['strategy'], preset)
            run_dir = out_root / symbol / preset_name
            run_dir.mkdir(parents=True, exist_ok=True)
            try:
                summary = _run_one(cfg, run_dir)
                summary['preset'] = preset_name
                rows.append(summary)
                print(f"OK  {symbol:<6} {preset_name:<16} return={summary['total_return_pct']:.2f}% trades={summary['num_trade_records']}")
            except Exception as exc:
                rows.append({'symbol': symbol, 'preset': preset_name, 'error': str(exc)})
                print(f"ERR {symbol:<6} {preset_name:<16} {exc}")

    fieldnames = sorted({k for row in rows for k in row.keys()})
    summary_csv = out_root / 'sweep_summary.csv'
    with summary_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    positive_rows = [r for r in rows if 'total_return_pct' in r and float(r['total_return_pct']) > 0]
    positive_csv = out_root / 'positive_results.csv'
    with positive_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(positive_rows)

    best_rows = sorted(
        [r for r in rows if 'total_return_pct' in r],
        key=lambda r: float(r['total_return_pct']),
        reverse=True,
    )
    best_payload = best_rows[0] if best_rows else {'error': 'No successful runs'}
    with (out_root / 'best_result.json').open('w', encoding='utf-8') as f:
        json.dump(best_payload, f, indent=2, default=str)

    print(f"\nSaved sweep results to: {out_root.resolve()}")


if __name__ == '__main__':
    main()

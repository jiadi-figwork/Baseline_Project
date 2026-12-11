# QT_029 MA Crossover Accumulation Strategy

This version keeps your existing backtest outputs and changes the strategy to match the new entry rule.

## Strategy

Buy when:
- the short MA crosses above the long MA,
- from that crossover, accumulate `(short_ma - long_ma) / close`,
- only over the next few bars (`buy_accumulation_window_bars`),
- and trigger exactly one buy when the accumulated value reaches `buy_cumsum_threshold`.

Sell when:
- the short MA becomes lower than the long MA.

Optional stop-loss, take-profit, and peak-drawdown exits are still supported by the backtester, but are disabled by default in `config.yaml` to match the simpler rule set.

## Main commands

### Backtest one symbol
```bash
python3 run_backtest.py --config config.yaml --date 2026-04-10
```

### Paper-trade preview / live loop
```bash
python3 run_paper_trader.py --config config.yaml
python3 run_paper_trader.py --config config.yaml --loop --poll-seconds 60
```

### Multi-symbol same-day sweep
```bash
python3 run_single_day_sweep.py --config config.yaml --date 2026-04-10
```

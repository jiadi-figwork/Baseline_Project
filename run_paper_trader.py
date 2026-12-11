import argparse

from src.quantbot.config import load_config
from src.quantbot.paper_trade_alpaca import run_paper_trade_loop, run_paper_trade_once


def main() -> None:
    parser = argparse.ArgumentParser(description='Run Alpaca paper trading')
    parser.add_argument('--config', required=True, help='Path to YAML config file')
    parser.add_argument('--date', help='Evaluate the trading signal as of a specific date (YYYY-MM-DD)')
    parser.add_argument('--submit-order', action='store_true', help='Actually submit the Alpaca order. Without this flag the script runs in preview mode.')
    parser.add_argument('--loop', action='store_true', help='Continuously monitor completed intraday bars and trade when a new bar closes.')
    parser.add_argument('--poll-seconds', type=int, default=15, help='Polling cadence for --loop mode.')
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.loop:
        run_paper_trade_loop(cfg, poll_seconds=args.poll_seconds)
    else:
        run_paper_trade_once(cfg, as_of_date=args.date, submit_order=args.submit_order)


if __name__ == '__main__':
    main()

"""
Pull full-year 2025 1-minute bars for the same cross-sectionally
diverse basket of sector ETFs we use in 2026 YTD work, so we can run
the scanner / backtest on a full 12-month out-of-sample window.

Default universe (10 ETFs):
    XLK (tech)            XLF (financials)     XLE (energy)
    XLV (healthcare)      XLY (cons. disc)     XLP (cons. staples)
    XLI (industrials)     XLU (utilities)
    GLD (gold)            TLT (long-dated Treasuries)

This is a near-copy of pull_ytd_minute_bars.py with the defaults
pointed at 2025-01-01 → 2026-01-01 and a separate output directory
so we don't clobber the 2026 YTD cache.  Alpaca's free IEX feed
*does* go back to 2025 on the 1-minute bar endpoint as long as the
account key is valid; we chunk month-by-month to keep each request
bounded and partial failures cheap to retry.

Usage
-----
    # one-time
    pip install -r requirements.txt

    # required for the Alpaca path
    export ALPACA_API_KEY=...
    export ALPACA_SECRET_KEY=...

    # default: Alpaca IEX feed, full year 2025, CSV + Parquet per symbol
    python3 pull_2025_minute_bars.py

    # examples
    python3 pull_2025_minute_bars.py --provider yfinance
    python3 pull_2025_minute_bars.py --feed sip
    python3 pull_2025_minute_bars.py --symbols XLK XLF
    python3 pull_2025_minute_bars.py --start 2025-06-01 --end 2025-09-01
    python3 pull_2025_minute_bars.py --out-dir data/market_data_2025_alt

Notes
-----
    * yfinance 1-minute history is typically limited to the most recent
      30 days regardless of the start/end you pass.  If you need 2025
      data, use the Alpaca provider.
    * Alpaca IEX-feed 1-minute bars cover *only* IEX trades, so volume
      will be lower than consolidated tape.  For strategy prices
      (OHLC) this is generally fine; for liquidity-sensitive studies
      you may want --feed sip (requires a paid subscription).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

# Reuse the project's download helpers so we stay consistent with the
# rest of the codebase (same column names, same timezone handling).
REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from quantbot.data import download_ohlcv  # noqa: E402


DEFAULT_SYMBOLS = [
    "XLK", "XLF", "XLE", "XLV",
    "XLY", "XLP", "XLI", "XLU",
    "GLD", "TLT",
]
DEFAULT_START = "2025-01-01"
# End is exclusive for Alpaca; full calendar year 2025.
DEFAULT_END = "2026-01-01"


@dataclass
class PullConfig:
    symbols: list[str]
    start: str
    end: str
    interval: str
    provider: str
    alpaca_feed: str
    out_dir: Path
    parquet: bool
    csv: bool
    sleep_between_requests: float


def _month_chunks(start: str, end: str) -> list[tuple[str, str]]:
    """Yield [start, end) chunks split on month boundaries.

    Keeps individual requests small so partial failures are cheap to retry
    and cached files are easy to browse.
    """
    s = pd.Timestamp(start).normalize()
    e = pd.Timestamp(end).normalize()
    chunks: list[tuple[str, str]] = []
    cursor = s
    while cursor < e:
        next_month = (cursor + pd.offsets.MonthBegin(1)).normalize()
        chunk_end = min(next_month, e)
        chunks.append((cursor.isoformat(), chunk_end.isoformat()))
        cursor = chunk_end
    return chunks


def _pull_one_symbol(symbol: str, cfg: PullConfig) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for chunk_start, chunk_end in _month_chunks(cfg.start, cfg.end):
        print(f"[{symbol}] {chunk_start} -> {chunk_end} via {cfg.provider}")
        try:
            df = download_ohlcv(
                symbol=symbol,
                start=chunk_start,
                end=chunk_end,
                interval=cfg.interval,
                provider=cfg.provider,
                provider_kwargs={"alpaca_feed": cfg.alpaca_feed},
            )
        except Exception as exc:  # noqa: BLE001 - we want to continue on per-chunk errors
            print(f"  ! {symbol} {chunk_start}..{chunk_end} failed: {exc}")
            continue
        df["Symbol"] = symbol
        frames.append(df)
        if cfg.sleep_between_requests > 0:
            time.sleep(cfg.sleep_between_requests)

    if not frames:
        raise RuntimeError(f"No data pulled for {symbol}")

    out = pd.concat(frames).sort_index()
    # De-dupe in case of overlap at month boundaries.
    out = out[~out.index.duplicated(keep="last")]
    return out


def _write_outputs(symbol: str, df: pd.DataFrame, cfg: PullConfig) -> list[Path]:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    stem = f"{symbol}_{cfg.interval}_{cfg.start}_{cfg.end}"
    if cfg.csv:
        csv_path = cfg.out_dir / f"{stem}.csv"
        df.to_csv(csv_path, index_label="timestamp")
        written.append(csv_path)
    if cfg.parquet:
        pq_path = cfg.out_dir / f"{stem}.parquet"
        try:
            df.to_parquet(pq_path)
            written.append(pq_path)
        except Exception as exc:  # noqa: BLE001
            print(f"  ! parquet write failed for {symbol} ({exc}); CSV still written")
    return written


def _parse_args(argv: list[str] | None = None) -> PullConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS, help="Tickers to pull")
    p.add_argument("--start", default=DEFAULT_START, help="Inclusive start (YYYY-MM-DD or ISO)")
    p.add_argument("--end", default=DEFAULT_END, help="Exclusive end (YYYY-MM-DD or ISO)")
    p.add_argument("--interval", default="1Min", help="Bar size: 1Min, 5Min, 15Min, ...")
    p.add_argument("--provider", choices=["alpaca", "yfinance"], default="alpaca")
    p.add_argument("--feed", dest="alpaca_feed", default="iex", help="Alpaca feed: iex or sip")
    p.add_argument("--out-dir", default="data/market_data_2025",
                   help="Output directory (default: data/market_data_2025 — "
                        "kept separate from the 2026 YTD cache)")
    p.add_argument("--no-parquet", action="store_true")
    p.add_argument("--no-csv", action="store_true")
    p.add_argument("--sleep", type=float, default=0.3, help="Seconds between chunk requests")
    args = p.parse_args(argv)

    return PullConfig(
        symbols=[s.upper() for s in args.symbols],
        start=args.start,
        end=args.end,
        interval=args.interval,
        provider=args.provider,
        alpaca_feed=args.alpaca_feed,
        out_dir=(REPO_ROOT / args.out_dir).resolve(),
        parquet=not args.no_parquet,
        csv=not args.no_csv,
        sleep_between_requests=args.sleep,
    )


def main(argv: list[str] | None = None) -> int:
    cfg = _parse_args(argv)

    if cfg.provider == "alpaca":
        for env in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY"):
            if not os.getenv(env):
                print(
                    f"ERROR: {env} not set. Either export Alpaca creds or rerun with "
                    f"--provider yfinance.",
                    file=sys.stderr,
                )
                return 2

    print("=" * 72)
    print(f" 2025 pull  provider={cfg.provider}  feed={cfg.alpaca_feed}  interval={cfg.interval}")
    print(f" window     {cfg.start} -> {cfg.end}")
    print(f" symbols    {cfg.symbols}")
    print(f" out-dir    {cfg.out_dir}")
    print("=" * 72)

    started = datetime.now()
    summary: list[dict] = []
    failures: list[str] = []

    for symbol in cfg.symbols:
        try:
            df = _pull_one_symbol(symbol, cfg)
        except Exception as exc:  # noqa: BLE001
            print(f"!! {symbol} failed entirely: {exc}")
            failures.append(symbol)
            continue

        written = _write_outputs(symbol, df, cfg)
        summary.append(
            {
                "symbol": symbol,
                "rows": len(df),
                "first": df.index.min(),
                "last": df.index.max(),
                "files": [str(p.relative_to(REPO_ROOT)) for p in written],
            }
        )

    elapsed = (datetime.now() - started).total_seconds()
    print("\n=== Summary ===")
    for row in summary:
        print(
            f"{row['symbol']:6s} rows={row['rows']:>7d}  "
            f"{row['first']}  ->  {row['last']}"
        )
        for f in row["files"]:
            print(f"   wrote: {f}")
    if failures:
        print(f"\nFailed symbols: {failures}")
    print(f"\nDone in {elapsed:.1f}s")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

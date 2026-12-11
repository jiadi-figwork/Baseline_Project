"""
Pull 1-minute bars for the 14-symbol cross-sectional universe across
2020 → 2026 YTD.

Universe (14 ETFs):
    Sector SPDRs (11):
        XLK (tech)        XLE (energy)        XLV (healthcare)
        XLY (cons. disc)  XLF (financials)    XLI (industrials)
        XLB (materials)   XLU (utilities)     XLP (cons. staples)
        XLRE (real est.)  XLC (comm. svcs.)
    Broad indices (2):
        SPY  QQQ
    Defensive (1):
        GLD

Each calendar year writes to its own subfolder under data/:
    data/market_data_2020/
    data/market_data_2021/
    data/market_data_2022/
    data/market_data_2023/
    data/market_data_2024/
    data/market_data_2025/
    data/market_data_2026_ytd/    (partial: Jan 1 - today)

This is a thin wrapper around pull_2025_minute_bars.py that loops over
years and points the existing single-year machinery at each year's
folder.  All Alpaca rate-limiting / chunking / retry behavior is reused
unchanged.

Usage
-----
    # one-time
    pip install -r requirements.txt
    source .env                                 # exports ALPACA_* keys

    # default: pull every year 2020..2026 for the full universe
    python3 pull_history_minute_bars.py

    # restrict the years
    python3 pull_history_minute_bars.py --years 2022 2023 2024

    # restrict the symbols
    python3 pull_history_minute_bars.py --symbols XLK QQQ

    # use SIP feed (paid Alpaca subscription required)
    python3 pull_history_minute_bars.py --feed sip

Notes
-----
    * Alpaca's IEX feed serves 1-min history back to ~2016 with a free
      account, so 2020+ should work cleanly.  The script chunks
      month-by-month so partial failures are cheap to resume.
    * 2026 is pulled YTD (Jan 1 → today); the rest are full calendar
      years.
    * The 2025 and 2026 caches you already have on disk will be
      *overwritten* if you re-pull those years.  Pass `--years 2020 2021
      2022 2023 2024` if you want to keep the existing 2025/2026 caches
      untouched.
    * 14 symbols × 7 years × ~98k bars ≈ 9M rows total.  At 0.3 s
      between requests the full pull takes roughly 30-45 minutes
      depending on Alpaca's rate-limit window.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SINGLE_YEAR_SCRIPT = REPO_ROOT / "pull_2025_minute_bars.py"

# 14-symbol ETF universe  ---------------------------------------------------
SECTOR_SPDRS = [
    "XLK", "XLE", "XLV", "XLY",
    "XLF", "XLI", "XLB", "XLU",
    "XLP", "XLRE", "XLC",
]
BROAD = ["SPY", "QQQ"]
DEFENSIVE = ["GLD"]
ETFS_14 = SECTOR_SPDRS + BROAD + DEFENSIVE   # 14

# Top 50 single-name US equities by approximate average daily dollar
# volume.  Curated for ORB-style intraday work — needs tight spreads,
# real intraday range, and consistent volume across the 4-year window.
# Mix of mega-cap tech (Mag-7+), semis, financials, healthcare, consumer,
# energy, industrials, and a few high-velocity momentum names.
STOCKS_50_BY_ADV = [
    # Mega-cap tech / Mag-7+ (10)
    "NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "AVGO", "AMD", "NFLX",
    # Other tech / semis (8)
    "TSM", "INTC", "MU", "QCOM", "ADBE", "CRM", "ORCL", "CSCO",
    # High-velocity / momentum (2)
    "PLTR", "COIN",
    # Financials (8)
    "JPM", "BAC", "WFC", "C", "GS", "MS", "V", "BLK",
    # Healthcare (6)
    "LLY", "UNH", "JNJ", "PFE", "MRK", "ABBV",
    # Consumer / retail (7)
    "WMT", "COST", "HD", "MCD", "NKE", "SBUX", "DIS",
    # Energy (3)
    "XOM", "CVX", "COP",
    # Industrials / telecom (6)
    "BA", "CAT", "UBER", "F", "T", "VZ",
]

# `etfs` = the 14-ETF universe.
# `stocks50` = top-50 single names by ADV.
# `all` = both, for users who want one combined pull.
UNIVERSE_PRESETS: dict[str, list[str]] = {
    "etfs":      ETFS_14,
    "stocks50":  STOCKS_50_BY_ADV,
    "all":       ETFS_14 + STOCKS_50_BY_ADV,
}
DEFAULT_SYMBOLS = ETFS_14   # back-compat with existing callers

DEFAULT_YEARS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]


def _year_window(year: int) -> tuple[str, str, str]:
    """Return (start_iso, end_iso, out_subdir_name) for a given year.

    For 2026 we pull YTD (Jan 1 → today) and tag the folder with _ytd.
    """
    today = datetime.now().strftime("%Y-%m-%d")
    if year == datetime.now().year:
        return f"{year}-01-01", today, f"market_data_{year}_ytd"
    # Alpaca's `end` is exclusive, so use Jan 1 of next year.
    return f"{year}-01-01", f"{year + 1}-01-01", f"market_data_{year}"


def _pull_one_year(year: int, symbols: list[str], feed: str, sleep: float) -> int:
    start, end, subdir = _year_window(year)
    out_dir = REPO_ROOT / "data" / subdir
    print("\n" + "=" * 78)
    print(f" pulling year {year}    {start} → {end}")
    print(f" out_dir            data/{subdir}")
    print(f" symbols            {' '.join(symbols)}")
    print("=" * 78)

    cmd = [
        sys.executable,
        str(SINGLE_YEAR_SCRIPT),
        "--start", start,
        "--end", end,
        "--symbols", *symbols,
        "--feed", feed,
        "--sleep", str(sleep),
        "--out-dir", f"data/{subdir}",
    ]
    return subprocess.call(cmd)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=DEFAULT_YEARS,
        help="Calendar years to pull (default: 2020..2026)",
    )
    p.add_argument(
        "--universe",
        default=None,
        choices=sorted(UNIVERSE_PRESETS.keys()),
        help=("Convenience flag — picks a preset symbol list. Choices: "
              + ", ".join(sorted(UNIVERSE_PRESETS.keys()))
              + ".  Mutually exclusive with --symbols."),
    )
    p.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help=f"Tickers to pull (overrides --universe). Default if neither "
             f"is given: 14 ETFs ({' '.join(DEFAULT_SYMBOLS)})",
    )
    p.add_argument(
        "--feed",
        default="iex",
        choices=["iex", "sip"],
        help="Alpaca feed (default iex; sip requires paid subscription)",
    )
    p.add_argument(
        "--sleep",
        type=float,
        default=0.3,
        help="Seconds between Alpaca chunk requests (default 0.3)",
    )
    args = p.parse_args(argv)

    # Resolve symbols: --symbols beats --universe; if neither given, default.
    if args.symbols is not None:
        symbols = list(args.symbols)
    elif args.universe is not None:
        symbols = list(UNIVERSE_PRESETS[args.universe])
    else:
        symbols = list(DEFAULT_SYMBOLS)
    args.symbols = symbols  # downstream code reads args.symbols

    if not SINGLE_YEAR_SCRIPT.exists():
        print(f"ERROR: missing {SINGLE_YEAR_SCRIPT}", file=sys.stderr)
        return 2
    for env in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY"):
        if not os.getenv(env):
            print(
                f"ERROR: {env} not set. `source .env` (or export the keys) and retry.",
                file=sys.stderr,
            )
            return 2

    print("=" * 78)
    print(" Multi-year pull")
    print(f"  years    {args.years}")
    print(f"  symbols  ({len(args.symbols)}) {' '.join(args.symbols)}")
    print(f"  feed     {args.feed}")
    print("=" * 78)

    failed_years: list[int] = []
    for year in args.years:
        rc = _pull_one_year(year, args.symbols, args.feed, args.sleep)
        if rc != 0:
            print(f"!! year {year} pull exited with rc={rc}")
            failed_years.append(year)

    print("\n" + "=" * 78)
    if failed_years:
        print(f" Multi-year pull finished with failures: {failed_years}")
        return 1
    print(" Multi-year pull finished cleanly.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

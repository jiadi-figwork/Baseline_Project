"""scanner.py — Cross-sectional momentum scanner.

Given pre-computed signal DataFrames for a universe of symbols, ranks them
by the accumulated MA-gap score (ma_gap_cumsum) at a given timestamp and
returns the best candidate for trading.

The score is exactly the same metric the entry strategy uses to trigger a
BUY — so the symbol that would fire a BUY signal most convincingly wins.
"""

from __future__ import annotations

import pandas as pd


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

DEFAULT_SCORE_COLUMN = "ma_gap_cumsum"


def score_at(
    signals_df: pd.DataFrame,
    timestamp: pd.Timestamp,
    score_column: str = DEFAULT_SCORE_COLUMN,
) -> float:
    """Return the ranking score for one symbol at `timestamp`.

    `score_column` selects which prepared-signal column to read.  Defaults
    to the legacy raw MA-gap cumsum; pass 'ma_gap_cumsum_chop' to use the
    Kaufman-Efficiency-weighted score.  Returns -inf when the symbol has
    no valid bar at that time or the column is missing.
    """
    if signals_df.empty or timestamp not in signals_df.index:
        return float("-inf")
    if score_column not in signals_df.columns:
        return float("-inf")
    val = signals_df.loc[timestamp, score_column]
    return float(val) if not pd.isna(val) else float("-inf")


def rank_universe(
    universe_signals: dict[str, pd.DataFrame],
    timestamp: pd.Timestamp,
    score_column: str = DEFAULT_SCORE_COLUMN,
) -> list[tuple[str, float]]:
    """Rank all symbols by `score_column` at `timestamp`, highest first.

    Symbols with no valid bar at that timestamp are excluded entirely.
    """
    ranked = [
        (symbol, score_at(df, timestamp, score_column))
        for symbol, df in universe_signals.items()
    ]
    valid = [(sym, sc) for sym, sc in ranked if sc > float("-inf")]
    return sorted(valid, key=lambda x: x[1], reverse=True)


def select_symbol(
    universe_signals: dict[str, pd.DataFrame],
    timestamp: pd.Timestamp,
    min_score: float = 0.0,
    score_column: str = DEFAULT_SCORE_COLUMN,
) -> tuple[str | None, float]:
    """Return (best_symbol, score) or (None, 0.0) if nothing qualifies.

    A symbol only qualifies when its score >= min_score, which for the
    default column means the short MA has been meaningfully above the long MA.

    Args:
        universe_signals: {symbol: prepared signal DataFrame}
        timestamp:        current bar time
        min_score:        minimum score to trade (default 0)
        score_column:     which signal column to rank on
    """
    ranked = rank_universe(universe_signals, timestamp, score_column)
    if not ranked:
        return None, 0.0
    top_symbol, top_score = ranked[0]
    if top_score < min_score:
        return None, 0.0
    return top_symbol, top_score


# ---------------------------------------------------------------------------
# Score snapshot — full ranking at a single point in time
# ---------------------------------------------------------------------------

def snapshot(
    universe_signals: dict[str, pd.DataFrame],
    timestamp: pd.Timestamp,
    score_column: str = DEFAULT_SCORE_COLUMN,
) -> pd.DataFrame:
    """Return a tidy DataFrame with columns [symbol, score] sorted by score desc.

    Useful for logging or debugging what the scanner saw at each scan point.
    """
    ranked = rank_universe(universe_signals, timestamp, score_column)
    return pd.DataFrame(ranked, columns=["symbol", "score"])

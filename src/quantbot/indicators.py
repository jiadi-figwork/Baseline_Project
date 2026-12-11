from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Basic moving averages
# ---------------------------------------------------------------------------

def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, window: int) -> pd.Series:
    """Exponential moving average — less lag than SMA."""
    return series.ewm(span=window, adjust=False).mean()


# ---------------------------------------------------------------------------
# RSI
# ---------------------------------------------------------------------------

def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    return (100 - (100 / (1 + rs))).fillna(50)


# ---------------------------------------------------------------------------
# First derivative — normalised linear-regression slope
# ---------------------------------------------------------------------------

def slope_per_bar(series: pd.Series, window: int) -> pd.Series:
    """Rolling linear-regression slope normalised by the current price level.

    Returns the fractional price-change-per-bar implied by a linear fit
    over the last `window` values.  E.g. 0.001 ≈ +0.1 % per bar.

    Normalising by price makes values comparable across price levels and
    between the short and long MA on the same instrument.
    """
    if window < 2:
        raise ValueError("slope window must be at least 2")

    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    x_denom = ((x - x_mean) ** 2).sum()

    def _calc(values: np.ndarray) -> float:
        y = np.asarray(values, dtype=float)
        if np.isnan(y).any():
            return np.nan
        slope = ((x - x_mean) * (y - y.mean())).sum() / x_denom
        last = y[-1]
        return (slope / last) if last != 0 else 0.0

    return series.rolling(window=window, min_periods=window).apply(_calc, raw=True)


# ---------------------------------------------------------------------------
# Second derivative — rate-of-change of slope (slope-of-slope)
# ---------------------------------------------------------------------------

def slope_of_slope(series: pd.Series, slope_window: int, deriv_window: int) -> pd.Series:
    """Second derivative: how fast the slope itself is changing.

    Computed as slope_per_bar applied to the first-derivative series.
    A negative value means upward momentum is decelerating (the MA is still
    rising but losing steam).  Used as a sell trigger when this falls below
    a negative threshold.

    Args:
        series: The MA series to differentiate (sma_short or sma_long).
        slope_window: Window for computing the first derivative.
        deriv_window: Window over which to measure the slope of that slope.
    """
    first_deriv = slope_per_bar(series, slope_window)
    return slope_per_bar(first_deriv, deriv_window)


# ---------------------------------------------------------------------------
# Persistence filter — condition sustained for N consecutive bars
# ---------------------------------------------------------------------------

def consecutive_true(condition: pd.Series, n: int) -> pd.Series:
    """True only where `condition` has been True for at least `n` bars in a row.

    Prevents acting on single-bar signals.  Used to require that all buy
    conditions have held for a sustained window before entering a trade.

    Args:
        condition: Boolean Series.
        n: Minimum consecutive-True bars required (1 = no filter).
    """
    if n <= 1:
        return condition.astype(bool)
    return (
        condition.astype(int)
        .rolling(window=n, min_periods=n)
        .sum()
        .eq(n)
    )


# ---------------------------------------------------------------------------
# Retained from earlier versions — ATR, VWAP, MACD, efficiency ratio
# ---------------------------------------------------------------------------

def efficiency_ratio(series: pd.Series, window: int) -> pd.Series:
    """Kaufman efficiency ratio: net move / total path.  Near 1 = trending."""
    if window < 2:
        raise ValueError("efficiency_ratio window must be at least 2")
    net_move = (series - series.shift(window)).abs()
    total_move = series.diff().abs().rolling(window=window, min_periods=window).sum()
    return (net_move / total_move.replace(0, pd.NA)).fillna(0.0)


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Average True Range."""
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift(1)).abs()
    lc = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.ewm(span=window, adjust=False).mean()


def vwap(df: pd.DataFrame) -> pd.Series:
    """Cumulative session VWAP.  Pass execution-window data so cumsum resets at 09:30."""
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    return (typical * df["Volume"]).cumsum() / df["Volume"].cumsum().replace(0, pd.NA)


def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, signal line, histogram."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line

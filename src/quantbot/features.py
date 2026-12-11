"""features.py — causal per-bar feature engineering for the probability model.

Given a per-symbol intraday minute-bar DataFrame (NY-tz-naive index, OHLCV
columns) this module produces a DataFrame of ~22 features per bar.  Every
feature uses **only** information available at or before bar `t` — no
look-ahead.  NaN rows during warm-up are left as NaN so the caller can
`.dropna(subset=FEATURE_COLS)` cleanly.

Feature groups (numbered as in the design doc):
  A — price momentum         : ret_5/10/30/60, consec_up_5, range_pos_30,
                                 hh_count_10_30
  B — volatility / regime    : atr_14, atr_pct_60, vol_ratio_5_20, ker_30
  C — volume microstructure  : vol_ratio_20, vol_on_up_share_10, vol_div_10,
                                 tick_density_10
  D — market context         : spy_ret_5, spy_ret_30, spy_atr_pct_60
  E — time-of-day            : minutes_since_open, minutes_to_close,
                                 day_of_week
  F — trigger memory         : triggers_today_so_far, mins_since_last_trigger
  G — interactions           : trigger_aligned_with_spy

The feature matrix is computed per (symbol, day) so that intraday rolling
windows do not bleed across the overnight gap.

USAGE
-----
    from quantbot.features import build_features, FEATURE_COLS

    df = build_features(bars, spy_bars=spy)             # one symbol
    X = df[FEATURE_COLS].dropna()
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .indicators import atr, efficiency_ratio


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RTH_OPEN_MIN = 9 * 60 + 30   # 09:30 ET in minutes-since-midnight
RTH_CLOSE_MIN = 16 * 60      # 16:00 ET

# The trigger we use to define "this bar fired a setup."  Matches the
# probability-strategy illustration: a ≥0.75 % move in the last 5 bars.
DEFAULT_TRIGGER_N = 5
DEFAULT_TRIGGER_X = 0.0075


# Public list of feature column names so callers (model trainers) can grab
# them in a stable order.
FEATURE_COLS: list[str] = [
    # A — momentum
    "ret_5", "ret_10", "ret_30", "ret_60",
    "consec_up_5", "range_pos_30", "hh_count_10_30",
    # B — volatility / regime
    "atr_14", "atr_pct_60", "vol_ratio_5_20", "ker_30",
    # C — volume
    "vol_ratio_20", "vol_on_up_share_10", "vol_div_10", "tick_density_10",
    # D — market context
    "spy_ret_5", "spy_ret_30", "spy_atr_pct_60",
    # E — time
    "minutes_since_open", "minutes_to_close", "day_of_week",
    # F — trigger memory
    "triggers_today_so_far", "mins_since_last_trigger",
    # G — interactions
    "trigger_aligned_with_spy",
]


# ---------------------------------------------------------------------------
# Small private helpers
# ---------------------------------------------------------------------------
def _safe_pct_change(close: pd.Series, n: int) -> pd.Series:
    return close.pct_change(n)


def _rolling_quantile_rank(series: pd.Series, window: int) -> pd.Series:
    """For each bar t, what percentile is the current value in the trailing
    `window`-bar distribution (0–1).  Uses min_periods=window so warm-up
    rows are NaN — no leakage."""
    return series.rolling(window=window, min_periods=window).apply(
        lambda v: (v[-1] >= v[:-1]).mean() if len(v) > 1 else np.nan,
        raw=True,
    )


def _consec_up_count(close: pd.Series, n: int) -> pd.Series:
    """Count of the last `n` bars where close[t] > close[t-1].  Pure causal."""
    up = (close.diff() > 0).astype(int)
    return up.rolling(window=n, min_periods=n).sum()


def _range_position(close: pd.Series, high: pd.Series, low: pd.Series,
                     window: int) -> pd.Series:
    """Where in the last `window`-bar range does the current close sit.
    0.0 = at the period low, 1.0 = at the period high."""
    # IMPORTANT: include the current bar's high/low (it is information already
    # available at end-of-bar t).  Use min_periods=window for stable warm-up.
    hh = high.rolling(window=window, min_periods=window).max()
    ll = low.rolling(window=window, min_periods=window).min()
    rng = (hh - ll).replace(0, np.nan)
    return ((close - ll) / rng).clip(0.0, 1.0)


def _higher_highs_count(high: pd.Series, lookback: int, ref_window: int
                         ) -> pd.Series:
    """For each bar t, count how many of the last `lookback` bars made a
    fresh high relative to the prior `ref_window` bars.  Cheap proxy for
    'pattern is in an accelerating uptrend'."""
    # high_t makes a fresh ref_window-bar high if high_t == max(high[t-ref_window+1 : t])
    ref_max = high.rolling(window=ref_window, min_periods=ref_window).max()
    fresh = (high >= ref_max).astype(int)
    # Now count fresh-high bars over the last `lookback` bars (causal sum)
    return fresh.rolling(window=lookback, min_periods=lookback).sum()


def _volume_up_share(close: pd.Series, vol: pd.Series, window: int
                      ) -> pd.Series:
    """Fraction of total volume in the last `window` bars that came on
    bars where close rose vs the prior bar.  Range 0–1."""
    up = (close.diff() > 0).astype(float)
    vol_up = vol * up
    num = vol_up.rolling(window=window, min_periods=window).sum()
    den = vol.rolling(window=window, min_periods=window).sum().replace(0, np.nan)
    return num / den


def _vol_divergence(close: pd.Series, vol: pd.Series, window: int
                     ) -> pd.Series:
    """Volume divergence: rolling correlation between bar-return and volume
    over the last `window` bars.  When price is rising but volume is falling
    (or vice-versa) this number is negative — classic exhaustion proxy.
    Range −1 to +1; NaN until warm-up complete."""
    ret = close.pct_change()
    return ret.rolling(window=window, min_periods=window).corr(vol)


def _tick_density(vol: pd.Series, window: int) -> pd.Series:
    """Fraction of last `window` bars with non-zero volume.  Liquidity proxy."""
    has_trade = (vol > 0).astype(float)
    return has_trade.rolling(window=window, min_periods=window).mean()


# ---------------------------------------------------------------------------
# SPY context features
# ---------------------------------------------------------------------------
def _attach_spy_context(out: pd.DataFrame, spy_bars: pd.DataFrame) -> pd.DataFrame:
    """Add spy_ret_5, spy_ret_30, spy_atr_pct_60 to `out` by aligning on
    timestamp.  `spy_bars` is the full multi-day SPY DataFrame; we compute
    SPY's per-day rolling features once and then reindex to `out`'s index."""
    if spy_bars is None or spy_bars.empty:
        out["spy_ret_5"] = np.nan
        out["spy_ret_30"] = np.nan
        out["spy_atr_pct_60"] = np.nan
        return out

    # Compute SPY features per-day so rolling windows don't span overnight.
    parts = []
    for _day, day_df in spy_bars.groupby(spy_bars.index.normalize(), sort=True):
        if len(day_df) < 60:
            continue
        spy = pd.DataFrame(index=day_df.index)
        spy["spy_ret_5"] = day_df["Close"].pct_change(5)
        spy["spy_ret_30"] = day_df["Close"].pct_change(30)
        spy_atr = atr(day_df, window=14)
        spy["spy_atr_pct_60"] = _rolling_quantile_rank(spy_atr, 60)
        parts.append(spy)
    if not parts:
        out["spy_ret_5"] = np.nan
        out["spy_ret_30"] = np.nan
        out["spy_atr_pct_60"] = np.nan
        return out

    spy_feats = pd.concat(parts).sort_index()
    spy_feats = spy_feats[~spy_feats.index.duplicated(keep="last")]
    # Align to out's index — use as-of merge so a symbol bar gets the
    # most-recent SPY bar ≤ its timestamp (avoids look-ahead from a SPY bar
    # that ticked slightly after the symbol bar).
    aligned = spy_feats.reindex(out.index, method="ffill", limit=5)
    for c in ("spy_ret_5", "spy_ret_30", "spy_atr_pct_60"):
        out[c] = aligned[c]
    return out


# ---------------------------------------------------------------------------
# Per-day feature builder
# ---------------------------------------------------------------------------
def _build_features_one_day(day_df: pd.DataFrame,
                             trigger_n: int,
                             trigger_x: float) -> pd.DataFrame:
    """Compute the full feature DataFrame for a single trading day."""
    out = pd.DataFrame(index=day_df.index)
    close = day_df["Close"].astype(float)
    high  = day_df["High"].astype(float)
    low   = day_df["Low"].astype(float)
    vol   = day_df["Volume"].astype(float)

    # ----- A. Momentum -----
    out["ret_5"]  = _safe_pct_change(close, 5)
    out["ret_10"] = _safe_pct_change(close, 10)
    out["ret_30"] = _safe_pct_change(close, 30)
    out["ret_60"] = _safe_pct_change(close, 60)
    out["consec_up_5"] = _consec_up_count(close, 5)
    out["range_pos_30"] = _range_position(close, high, low, 30)
    out["hh_count_10_30"] = _higher_highs_count(high, lookback=10,
                                                  ref_window=30)

    # ----- B. Volatility / regime -----
    out["atr_14"] = atr(day_df, window=14)
    out["atr_pct_60"] = _rolling_quantile_rank(out["atr_14"], 60)
    # std of 1-bar returns over 5 vs 20 bars — vol expansion ratio
    ret_1 = close.pct_change()
    s5 = ret_1.rolling(5, min_periods=5).std()
    s20 = ret_1.rolling(20, min_periods=20).std().replace(0, np.nan)
    out["vol_ratio_5_20"] = s5 / s20
    out["ker_30"] = efficiency_ratio(close, window=30)

    # ----- C. Volume microstructure -----
    vol_ma = vol.rolling(20, min_periods=20).mean().replace(0, np.nan)
    out["vol_ratio_20"] = vol / vol_ma
    out["vol_on_up_share_10"] = _volume_up_share(close, vol, 10)
    out["vol_div_10"] = _vol_divergence(close, vol, 10)
    out["tick_density_10"] = _tick_density(vol, 10)

    # ----- E. Time-of-day -----
    # Use the bar's *own* time-of-day (already known at the bar close).
    ts = day_df.index
    min_of_day = ts.hour * 60 + ts.minute
    out["minutes_since_open"] = (min_of_day - RTH_OPEN_MIN).astype(float)
    out["minutes_to_close"]   = (RTH_CLOSE_MIN - min_of_day).astype(float)
    out["day_of_week"]        = ts.dayofweek.astype(float)

    # ----- F. Trigger memory -----
    # Trigger: did the past `trigger_n` bars deliver ≥ trigger_x?  Use
    # ret_5 if trigger_n=5, otherwise compute on the fly.
    if trigger_n == 5:
        trig_ret = out["ret_5"]
    else:
        trig_ret = _safe_pct_change(close, trigger_n)
    trigger_fired = (trig_ret >= trigger_x).fillna(False)

    # Cumulative count of triggers so far today, evaluated BEFORE this bar
    # (so a bar can be the Nth trigger of the day rather than the (N+1)th).
    cum_trig = trigger_fired.cumsum().shift(1).fillna(0)
    out["triggers_today_so_far"] = cum_trig.astype(float)

    # Minutes since the last trigger (NaN if no triggers yet today).
    last_trig_min = pd.Series(np.where(trigger_fired, min_of_day, np.nan),
                                index=ts).ffill().shift(1)
    out["mins_since_last_trigger"] = pd.Series(min_of_day, index=ts) - last_trig_min

    # ----- G. Interactions (filled later, needs SPY) -----
    # Placeholder.  Filled in build_features() once spy_ret_5 is attached.
    out["_trigger_fired"] = trigger_fired.astype(float)  # private helper col
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def build_features(bars: pd.DataFrame,
                    spy_bars: pd.DataFrame | None = None,
                    trigger_n: int = DEFAULT_TRIGGER_N,
                    trigger_x: float = DEFAULT_TRIGGER_X,
                    rth_only: bool = True) -> pd.DataFrame:
    """Compute the per-bar feature matrix for one symbol.

    Parameters
    ----------
    bars : DataFrame indexed by NY-tz-naive timestamp with columns
        Open, High, Low, Close, Volume.  May span many days; rolling windows
        are computed per-day to avoid overnight contamination.
    spy_bars : DataFrame in the same shape for SPY (the market index).
        If None, market-context features are NaN.
    trigger_n, trigger_x : pattern used for the "triggers_today" memory
        features.  Default matches the probability-strategy slide.
    rth_only : if True, restrict to 09:30–16:00 ET bars before computing
        features.  Strongly recommended — pre/post-market liquidity is bad.

    Returns
    -------
    DataFrame with the same index as the input (restricted to RTH if asked)
    and one column per feature listed in FEATURE_COLS.  Warm-up rows are
    NaN — caller should `.dropna(subset=FEATURE_COLS)` before training.
    """
    if rth_only:
        m = bars.index.hour * 60 + bars.index.minute
        bars = bars.loc[(m >= RTH_OPEN_MIN) & (m <= RTH_CLOSE_MIN)]
    if bars.empty:
        return pd.DataFrame(columns=FEATURE_COLS)

    # Process each day independently to keep rolling windows session-local.
    parts: list[pd.DataFrame] = []
    for _day, day_df in bars.groupby(bars.index.normalize(), sort=True):
        if len(day_df) < 60:  # need enough warm-up for the 60-bar percentile
            continue
        parts.append(_build_features_one_day(day_df, trigger_n, trigger_x))
    if not parts:
        return pd.DataFrame(columns=FEATURE_COLS)

    out = pd.concat(parts).sort_index()

    # Attach SPY context features.
    if spy_bars is not None and rth_only:
        m = spy_bars.index.hour * 60 + spy_bars.index.minute
        spy_bars = spy_bars.loc[(m >= RTH_OPEN_MIN) & (m <= RTH_CLOSE_MIN)]
    out = _attach_spy_context(out, spy_bars)

    # Interaction: trigger fired AND SPY was up over the last 5 min.
    spy_up = (out["spy_ret_5"] > 0).astype(float)
    out["trigger_aligned_with_spy"] = (out["_trigger_fired"] * spy_up).astype(float)
    out = out.drop(columns=["_trigger_fired"])

    # Final column order matches FEATURE_COLS.
    return out[FEATURE_COLS]


# ---------------------------------------------------------------------------
# Label helper — co-located so trainers can grab features + labels together
# ---------------------------------------------------------------------------
@dataclass
class LabelConfig:
    """How to label each bar's forward outcome.  Matches the strategy's
    exit rules (target Y%, hard stop Z%, max-hold M bars)."""
    M: int = 60        # max forward bars
    Y: float = 0.005   # target +0.5 %
    Z: float = 0.010   # stop -1.0 %


def build_labels(bars: pd.DataFrame,
                  cfg: LabelConfig = LabelConfig()) -> pd.DataFrame:
    """For each bar t, walk forward bar-by-bar to determine the outcome of
    a trade entered at close[t].  Returns DataFrame with columns:
      y_win      : 1 if target hit before stop within M bars, else 0
      y_outcome  : 'win' / 'loss' / 'timeout'
      y_ret      : realized return %
      y_bars_held: how many bars to exit

    Computed per-day so trades don't span overnight gaps.
    """
    parts: list[pd.DataFrame] = []
    M, Y, Z = cfg.M, cfg.Y, cfg.Z
    for _day, day_df in bars.groupby(bars.index.normalize(), sort=True):
        close = day_df["Close"].astype(float).values
        idx = day_df.index
        n = len(close)
        if n < 2:
            continue
        win = np.zeros(n, dtype=np.int8)
        outcome = np.empty(n, dtype=object)
        ret = np.full(n, np.nan)
        held = np.full(n, np.nan)
        for t in range(n):
            entry = close[t]
            target_px = entry * (1.0 + Y)
            stop_px = entry * (1.0 - Z)
            end = min(n, t + M + 1)
            done = False
            for k in range(t + 1, end):
                c = close[k]
                if c >= target_px:
                    win[t] = 1
                    outcome[t] = "win"
                    ret[t] = (c - entry) / entry
                    held[t] = k - t
                    done = True
                    break
                if c <= stop_px:
                    outcome[t] = "loss"
                    ret[t] = (c - entry) / entry
                    held[t] = k - t
                    done = True
                    break
            if not done:
                if end - 1 > t:
                    last = close[end - 1]
                    outcome[t] = "timeout"
                    ret[t] = (last - entry) / entry
                    held[t] = end - 1 - t
                else:
                    outcome[t] = "timeout"
                    ret[t] = 0.0
                    held[t] = 0
        parts.append(pd.DataFrame({
            "y_win": win,
            "y_outcome": outcome,
            "y_ret": ret,
            "y_bars_held": held,
        }, index=idx))
    if not parts:
        return pd.DataFrame(columns=["y_win", "y_outcome", "y_ret", "y_bars_held"])
    return pd.concat(parts).sort_index()

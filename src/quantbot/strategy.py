from __future__ import annotations

from typing import Any
import pandas as pd

from .indicators import atr as _atr, ema, sma, slope_per_bar


def prepare_signals(data: pd.DataFrame, strategy_cfg: dict[str, Any]) -> pd.DataFrame:
    """MA crossover + post-crossover accumulated-gap entry strategy.

    Buy logic
    ---------
    1. Detect a fresh crossover-up: short MA moves from <= long MA to > long MA.
    2. Starting on that crossover-up bar, accumulate on each bar:
           (short_ma - long_ma) / close
       while the short MA remains above the long MA.
    3. Only consider the first `buy_accumulation_window_bars` bars of that run
       (0 means unlimited).
    4. Fire exactly one BUY for that crossover run when:
       - accumulated gap >= buy_cumsum_threshold, and
       - at least `buy_min_above_bars` bars have elapsed in that run.

    Sell logic
    ----------
    Sell on the crossover-down event only:
    previous bar short MA >= long MA and current bar short MA < long MA.

    Optional hard exits such as stop-loss / take-profit / drawdown can still be
    enabled in the backtest engine, but setting them to 0 disables them.
    """

    short_window = int(strategy_cfg["short_window"])
    long_window = int(strategy_cfg["long_window"])
    use_ema = bool(strategy_cfg.get("use_ema", False))
    buy_cumsum_threshold = float(strategy_cfg.get("buy_cumsum_threshold", 0.002))
    buy_accumulation_window_bars = int(strategy_cfg.get("buy_accumulation_window_bars", 5))
    buy_min_above_bars = int(strategy_cfg.get("buy_min_above_bars", 1))
    # Chop detector (Kaufman Efficiency Ratio).
    # When chop_window_bars > 0, compute KER = |close_t - close_{t-W}| /
    # Σ|close_i - close_{i-1}| over the trailing W bars.  KER ∈ [0, 1]:
    # 1 = perfectly linear trend, 0 = perfectly choppy.  We publish a
    # weighted score `ma_gap_cumsum_chop = ma_gap_cumsum * KER**alpha` so
    # the scanner can rank on trend *quality* instead of raw gap.
    # 0 = disabled (legacy ma_gap_cumsum behavior).
    chop_window_bars = int(strategy_cfg.get("chop_window_bars", 0))
    chop_weight_alpha = float(strategy_cfg.get("chop_weight_alpha", 1.0))

    # ATR-adaptive stop.  atr_window_bars > 0 publishes `atr_pct` (ATR as a
    # fraction of Close); the sim can then set an entry stop at
    #   entry_price * (1 - atr_pct * atr_stop_mult)
    # instead of the fixed stop_loss_pct.  0 = disabled (sim falls back to
    # the fixed stop).
    atr_window_bars = int(strategy_cfg.get("atr_window_bars", 0))

    # Trend-confirmation filter: require a positive long-horizon slope before
    # allowing a buy signal to fire.  trend_slope_window_bars == 0 disables it.
    # Uses slope_per_bar on Close over that window; >0 means uptrend.
    trend_slope_window_bars = int(strategy_cfg.get("trend_slope_window_bars", 0))
    trend_slope_min = float(strategy_cfg.get("trend_slope_min", 0.0))

    # Vol-regime stand-down: block entries when trailing realized vol exceeds
    # `vol_regime_max_pct`.  `vol_regime_window_bars` is the lookback (bars)
    # for realized vol computed on log returns.  0 = disabled.
    vol_regime_window_bars = int(strategy_cfg.get("vol_regime_window_bars", 0))
    vol_regime_max_pct = float(strategy_cfg.get("vol_regime_max_pct", 0.0))

    if short_window >= long_window:
        raise ValueError("short_window must be less than long_window")
    if buy_accumulation_window_bars < 0:
        raise ValueError("buy_accumulation_window_bars must be >= 0")
    if buy_min_above_bars < 1:
        raise ValueError("buy_min_above_bars must be >= 1")

    df = data.copy()
    ma_fn = ema if use_ema else sma
    df["sma_short"] = ma_fn(df["Close"], short_window)
    df["sma_long"] = ma_fn(df["Close"], long_window)

    above = df["sma_short"] > df["sma_long"]
    crossover_up = above & ~above.shift(1, fill_value=False)
    run_id = crossover_up.cumsum()

    df["ma_gap_pct"] = ((df["sma_short"] - df["sma_long"]) / df["Close"]).where(above, 0.0)

    bars_since_crossover = (
        above.groupby(run_id).cumsum().where(above, 0).astype(int)
    )
    df["bars_since_crossover"] = bars_since_crossover

    if buy_accumulation_window_bars == 0:
        within_window = above
    else:
        within_window = above & (bars_since_crossover <= buy_accumulation_window_bars)
    df["within_buy_window"] = within_window

    gap_for_accum = df["ma_gap_pct"].where(within_window, 0.0)
    df["ma_gap_cumsum"] = gap_for_accum.groupby(run_id).cumsum().where(above, 0.0)

    threshold_reached = above & (bars_since_crossover >= buy_min_above_bars) & (df["ma_gap_cumsum"] >= buy_cumsum_threshold)
    first_threshold_hit = threshold_reached & ~threshold_reached.groupby(run_id).cummax().shift(1, fill_value=False)

    df["buy_signal"] = first_threshold_hit

    prev_short = df["sma_short"].shift(1)
    prev_long = df["sma_long"].shift(1)
    sell_crossover = (prev_short >= prev_long) & (df["sma_short"] < df["sma_long"])
    df["sell_signal"] = sell_crossover.fillna(False)

    df["crossover_up"] = crossover_up
    df["sell_crossover"] = df["sell_signal"]
    df["threshold_reached"] = threshold_reached
    df["buy_run_id"] = run_id.where(above, 0).astype(int)

    df["drawdown_from_peak_pct"] = float(strategy_cfg.get("max_drawdown_from_peak_pct", 0.0))
    df["profit_giveback_pct"] = float(strategy_cfg.get("profit_giveback_pct", 0.0))

    # ------------------------------------------------------------------
    # Chop-weighted score.  Scanner can rank on this instead of raw
    # ma_gap_cumsum when the config enables the detector.
    # ------------------------------------------------------------------
    if chop_window_bars > 0:
        close = df["Close"]
        net_move = (close - close.shift(chop_window_bars)).abs()
        path_length = close.diff().abs().rolling(chop_window_bars).sum()
        # Guard divide-by-zero on flat windows: treat as 0 trendiness.
        efficiency = (net_move / path_length.replace(0.0, pd.NA)).fillna(0.0)
        efficiency = efficiency.clip(lower=0.0, upper=1.0).astype(float)
        df["trend_efficiency"] = efficiency
        weight = efficiency.pow(chop_weight_alpha)
        df["ma_gap_cumsum_chop"] = (df["ma_gap_cumsum"] * weight).astype(float)
    else:
        df["trend_efficiency"] = 1.0
        df["ma_gap_cumsum_chop"] = df["ma_gap_cumsum"]

    # ------------------------------------------------------------------
    # ATR-adaptive stop.  Published as a per-bar column; the sim reads
    # `atr_pct` at the entry bar to size the stop.  ATR itself is always
    # smoothed via EMA in indicators.atr — we just normalize by Close.
    # ------------------------------------------------------------------
    if atr_window_bars > 0 and set(["High", "Low", "Close"]).issubset(df.columns):
        atr_series = _atr(df, window=atr_window_bars)
        df["atr_pct"] = (atr_series / df["Close"]).astype(float)
    else:
        df["atr_pct"] = 0.0

    # ------------------------------------------------------------------
    # Trend-confirmation gate.  Compute long-horizon slope on Close; if
    # the slope at the buy bar is below trend_slope_min, veto the buy.
    # Disabled when trend_slope_window_bars == 0 (trend_up = all True).
    # ------------------------------------------------------------------
    if trend_slope_window_bars >= 2:
        trend_slope = slope_per_bar(df["Close"], trend_slope_window_bars)
        df["trend_slope"] = trend_slope.astype(float)
        trend_up = trend_slope > trend_slope_min
    else:
        df["trend_slope"] = 0.0
        trend_up = pd.Series(True, index=df.index)

    # ------------------------------------------------------------------
    # Vol-regime filter.  Trailing realized log-return stdev × sqrt(bars);
    # when this exceeds vol_regime_max_pct, block entries.  Disabled if
    # vol_regime_window_bars == 0 (vol_ok = all True).
    # ------------------------------------------------------------------
    if vol_regime_window_bars >= 2 and vol_regime_max_pct > 0.0:
        # Use simple pct-change stdev as the realized-vol proxy.
        # Threshold is in the same units (e.g. 0.002 = 20 bps/bar stdev).
        pct_ret = df["Close"].pct_change().fillna(0.0)
        realized_vol = pct_ret.rolling(
            vol_regime_window_bars, min_periods=vol_regime_window_bars
        ).std()
        df["realized_vol"] = realized_vol.astype(float).fillna(0.0)
        # Allow entries while warm-up (realized_vol == 0) so day-1 of the
        # session isn't silently blocked.
        vol_ok = (df["realized_vol"] <= vol_regime_max_pct) | (df["realized_vol"] == 0.0)
    else:
        df["realized_vol"] = 0.0
        vol_ok = pd.Series(True, index=df.index)

    # Re-gate buy_signal once all filters are computed.  Existing
    # threshold-hit logic still drives candidate generation; the new
    # filters just mask those candidates.
    df["buy_signal"] = df["buy_signal"] & trend_up & vol_ok

    return df.dropna(subset=["sma_short", "sma_long"]).copy()

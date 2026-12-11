"""stage6_engine.py — LiveInferenceEngine for the Stage 5d strategy.

Pure inference layer: takes a dict of per-symbol bar histories + a SPY
history + current timestamp, and emits trade decisions.  No Alpaca I/O
here — those live in stage6_paper.py.

Design contract:
  - Idempotent: given identical inputs, always emits identical decisions
  - Causal:     never inspects data past `current_ts`
  - Backtest-equivalent: replaying historical bars minute-by-minute
                          through the engine must reproduce Stage 5d's
                          chronological trade list exactly

The engine owns:
  - Four trained GBT models (v3b, v4b, v3x, v4x)
  - Adaptive sizer state (rolling list of recent net returns)
  - Open-positions bookkeeping (K=1 pooled with 1-position-per-symbol rule)

USAGE
-----
    engine = LiveInferenceEngine.load(
        base_pkl="results/reinforce_v1/model_v4.pkl",
        ...)
    # For each new minute close:
    engine.ingest_bar(sym, ts, ohlcv)   # update all symbols first
    decisions = engine.decide(ts)       # then get decisions
    # On trade close, feed the realised return back so the sizer learns:
    engine.record_exit(net_ret)
"""
from __future__ import annotations
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from quantbot.features import (  # noqa: E402
    build_features, FEATURE_COLS as BASE_FEATURES, RTH_OPEN_MIN, RTH_CLOSE_MIN,
)
from train_model_v3 import GBTClassifier, TreeNode  # noqa: E402
from train_and_backtest_xs import XS_FEATURES, FEATURE_COLS_XS  # noqa: E402
from stage5d_adaptive import SizerConfig, compute_multiplier  # noqa: E402
from run_dynamic_intraday import STOCKS_50_BY_ADV  # noqa: E402

sys.modules["__main__"].TreeNode = TreeNode


# ---------------------------------------------------------------------------
@dataclass
class StrategyConfig:
    """All Stage 5d parameters in one place."""
    trigger_x:  float = 0.01     # 1% momentum trigger in 5 min
    tau:        float = 0.58     # ensemble threshold
    alpha:      float = 0.6      # within-set (v3 vs v4) weight
    beta:       float = 0.7      # BASE vs XS super-ensemble weight
    k_max:      int   = 1        # concurrent positions
    target_y:   float = 0.005    # +0.5% target
    stop_z:     float = 0.010    # -1.0% stop
    max_hold_m: int   = 60       # 60 minutes
    eod_flatten_minute: int = 15 * 60 + 55  # 15:55 ET
    round_trip: float = 0.0001   # 1bp commission
    # Regime filters (Stage 5b)
    block_mid_vol: bool = True
    block_spy_up: bool = True
    spy_up_threshold: float = 0.0015
    vol_lo: float = 0.33
    vol_hi: float = 0.66
    # Adaptive sizer (Stage 5d)
    sizer: SizerConfig = field(default_factory=SizerConfig)


@dataclass
class Decision:
    action:    str                     # "enter", "hold", "skip"
    symbol:    str
    timestamp: pd.Timestamp
    reason:    str = ""
    score:     float = 0.0
    size_mult: float = 0.0
    notes:     dict = field(default_factory=dict)


@dataclass
class OpenPosition:
    symbol:      str
    entry_ts:    pd.Timestamp
    entry_price: float
    target_px:   float
    stop_px:     float
    deadline_ts: pd.Timestamp
    size_mult:   float
    entry_qty:   int = 0        # populated by the runner after fill


# ---------------------------------------------------------------------------
def _load_gbt(pkl_path: Path) -> GBTClassifier:
    with pkl_path.open("rb") as f:
        d = pickle.load(f)
    m = GBTClassifier(n_trees=len(d["trees"]),
                       learning_rate=d["learning_rate"])
    m.init_logit = d.get("init_logit", 0.0)
    m.trees = d["trees"]
    return m


# ---------------------------------------------------------------------------
class LiveInferenceEngine:
    """Owns strategy state.  Doesn't do I/O — that's the runner's job."""

    def __init__(self, cfg: StrategyConfig,
                  v3b: GBTClassifier, v4b: GBTClassifier,
                  v3x: GBTClassifier, v4x: GBTClassifier,
                  universe: list[str] | None = None,
                  max_bars_per_symbol: int = 500):
        self.cfg = cfg
        self.v3b, self.v4b, self.v3x, self.v4x = v3b, v4b, v3x, v4x
        self.universe = universe or STOCKS_50_BY_ADV
        self.max_bars = max_bars_per_symbol

        # Bar buffers — one deque-like list per symbol (append-only)
        self.bars: dict[str, list[dict]] = {s: [] for s in self.universe + ["SPY"]}

        # Open positions keyed by symbol
        self.open_positions: dict[str, OpenPosition] = {}
        # Sizer state (rolling recent net_rets)
        self.sizer_recent: list[float] = []

        # Diagnostic log
        self.decisions_log: list[dict] = []

    # ---------------- Bar ingestion ----------------

    def ingest_bar(self, symbol: str, ts: pd.Timestamp, ohlcv: dict):
        """Add a single bar (Open/High/Low/Close/Volume) for a symbol."""
        if symbol not in self.bars:
            return  # not in universe
        row = {"timestamp": pd.Timestamp(ts),
                "Open":  float(ohlcv["Open"]),
                "High":  float(ohlcv["High"]),
                "Low":   float(ohlcv["Low"]),
                "Close": float(ohlcv["Close"]),
                "Volume": float(ohlcv["Volume"])}
        buf = self.bars[symbol]
        # Idempotent: replace if same timestamp already present
        if buf and buf[-1]["timestamp"] == row["timestamp"]:
            buf[-1] = row
        else:
            buf.append(row)
        if len(buf) > self.max_bars:
            del buf[: len(buf) - self.max_bars]

    def _bars_df(self, symbol: str) -> pd.DataFrame:
        if not self.bars.get(symbol):
            return pd.DataFrame()
        df = pd.DataFrame(self.bars[symbol]).set_index("timestamp")
        return df.sort_index()

    def _ret_at(self, symbol: str, ts: pd.Timestamp, n: int) -> float | None:
        """Fast path: compute close-to-close return over last n bars without
        materialising the full features DataFrame.  Returns None if not enough
        history at the given timestamp."""
        buf = self.bars.get(symbol)
        if not buf or len(buf) <= n:
            return None
        # buf is time-ordered; ts is almost always the last element
        if buf[-1]["timestamp"] == ts:
            i = len(buf) - 1
        else:
            i = None
            for j in range(len(buf) - 1, -1, -1):
                if buf[j]["timestamp"] == ts:
                    i = j; break
            if i is None or i < n:
                return None
        c_now = buf[i]["Close"]
        c_then = buf[i - n]["Close"]
        if c_then == 0:
            return None
        return (c_now / c_then) - 1.0

    # ---------------- Feature computation ----------------

    def _compute_base_features(self, symbol: str,
                                 ts: pd.Timestamp) -> pd.Series | None:
        bars = self._bars_df(symbol)
        if bars.empty or ts not in bars.index:
            return None
        spy_bars = self._bars_df("SPY")
        feats = build_features(bars, spy_bars=spy_bars, rth_only=True)
        if ts not in feats.index:
            return None
        row = feats.loc[ts]
        if row.isna().any():
            return None
        return row

    def _compute_xs_features(self, symbol: str,
                              ts: pd.Timestamp) -> dict | None:
        """Per-timestamp cross-sectional features for one symbol.

        Requires all universe symbols to have been ingested up through `ts`.
        Silently returns None if too few symbols have data at this ts.
        """
        # Collect all symbols' returns at this timestamp
        ret_5s: list[float] = []
        ret_30s: list[float] = []
        ret_60s: list[float] = []
        this_ret_5: float | None = None
        this_ret_30: float | None = None
        this_ret_60: float | None = None
        for sym in self.universe:
            bars = self._bars_df(sym)
            if bars.empty or ts not in bars.index:
                continue
            close = bars["Close"].astype(float)
            r5 = close.pct_change(5).get(ts, np.nan)
            r30 = close.pct_change(30).get(ts, np.nan)
            r60 = close.pct_change(60).get(ts, np.nan)
            if pd.notna(r30) and pd.notna(r60):
                ret_5s.append(float(r5) if pd.notna(r5) else 0.0)
                ret_30s.append(float(r30))
                ret_60s.append(float(r60))
                if sym == symbol:
                    this_ret_5 = float(r5) if pd.notna(r5) else 0.0
                    this_ret_30 = float(r30)
                    this_ret_60 = float(r60)
        if this_ret_30 is None:
            return None
        if len(ret_30s) < 10:
            return None  # not enough universe coverage

        # SPY returns
        spy_bars = self._bars_df("SPY")
        if spy_bars.empty or ts not in spy_bars.index:
            return None
        spy_close = spy_bars["Close"].astype(float)
        spy_r30 = spy_close.pct_change(30).get(ts, np.nan)
        spy_r60 = spy_close.pct_change(60).get(ts, np.nan)
        if pd.isna(spy_r30) or pd.isna(spy_r60):
            return None

        # Aggregates
        ret_30_arr = np.array(ret_30s)
        ret_60_arr = np.array(ret_60s)
        ret_5_arr  = np.array(ret_5s)

        breadth_30 = float((ret_30_arr > 0).mean())
        breadth_60 = float((ret_60_arr > 0).mean())
        # Symbol rank (percentile of this_ret_30 among universe)
        below = int((ret_30_arr < this_ret_30).sum())
        rank_30 = below / len(ret_30_arr)
        # Concurrent triggers (others firing ≥ 0.75%)
        concurrent = int((ret_5_arr >= 0.0075).sum())
        # Subtract self if we're firing
        if this_ret_5 is not None and this_ret_5 >= 0.0075:
            concurrent -= 1

        return {
            "spy_rel_ret_30":       this_ret_30 - float(spy_r30),
            "spy_rel_ret_60":       this_ret_60 - float(spy_r60),
            "universe_breadth_30":  breadth_30,
            "universe_breadth_60":  breadth_60,
            "symbol_rank_30":       rank_30,
            "concurrent_triggers":  float(concurrent),
        }

    def _score(self, base_row: pd.Series, xs: dict) -> float:
        """Combine v3+v4 base and v3+v4 XS into the super-ensemble score."""
        Xb = base_row[BASE_FEATURES].to_numpy(dtype=float).reshape(1, -1)
        xs_row = pd.Series({**base_row.to_dict(), **xs})
        Xx = xs_row[FEATURE_COLS_XS].to_numpy(dtype=float).reshape(1, -1)
        p3b = float(self.v3b.predict_proba(Xb)[0])
        p4b = float(self.v4b.predict_proba(Xb)[0])
        p3x = float(self.v3x.predict_proba(Xx)[0])
        p4x = float(self.v4x.predict_proba(Xx)[0])
        p_base = self.cfg.alpha * p3b + (1 - self.cfg.alpha) * p4b
        p_xs   = self.cfg.alpha * p3x + (1 - self.cfg.alpha) * p4x
        return (1 - self.cfg.beta) * p_base + self.cfg.beta * p_xs

    def _regime_filter(self, base_row: pd.Series) -> tuple[bool, str]:
        """Return (pass, reason)."""
        if self.cfg.block_mid_vol:
            atr = float(base_row.get("spy_atr_pct_60", np.nan))
            if pd.notna(atr) and self.cfg.vol_lo < atr < self.cfg.vol_hi:
                return False, f"blocked_mid_vol atr={atr:.2f}"
        if self.cfg.block_spy_up:
            sret = float(base_row.get("spy_ret_30", np.nan))
            if pd.notna(sret) and sret > self.cfg.spy_up_threshold:
                return False, f"blocked_spy_up ret30={sret:+.4f}"
        return True, "ok"

    # ---------------- Decision loop ----------------

    def decide(self, ts: pd.Timestamp) -> list[Decision]:
        """For each symbol, produce a Decision at bar close `ts`.

        Handles both ENTRIES (new positions) and EXITS (target/stop/M-bar).
        Returns Decision list.  Caller executes them.
        """
        ts = pd.Timestamp(ts)
        out: list[Decision] = []

        # ---- EXIT decisions ----
        for sym, pos in list(self.open_positions.items()):
            bars = self._bars_df(sym)
            if bars.empty or ts not in bars.index:
                continue
            price = float(bars.loc[ts, "Close"])
            # EOD flatten check
            eod_minute = ts.hour * 60 + ts.minute
            if eod_minute >= self.cfg.eod_flatten_minute:
                out.append(Decision(action="exit", symbol=sym, timestamp=ts,
                                     reason="eod",
                                     notes={"exit_price": price}))
                continue
            if price >= pos.target_px:
                out.append(Decision(action="exit", symbol=sym, timestamp=ts,
                                     reason="target",
                                     notes={"exit_price": price}))
                continue
            if price <= pos.stop_px:
                out.append(Decision(action="exit", symbol=sym, timestamp=ts,
                                     reason="stop",
                                     notes={"exit_price": price}))
                continue
            if ts >= pos.deadline_ts:
                out.append(Decision(action="exit", symbol=sym, timestamp=ts,
                                     reason="timeout",
                                     notes={"exit_price": price}))
                continue

        # ---- ENTRY decisions ----
        # RTH check on `ts`
        m = ts.hour * 60 + ts.minute
        if m < RTH_OPEN_MIN or m > RTH_CLOSE_MIN:
            return out
        # If K positions already open, no new entries
        if len(self.open_positions) >= self.cfg.k_max:
            return out

        # Candidate scoring — early exit on cheap ret_5 check
        candidates: list[tuple[str, float, pd.Series, dict]] = []
        for sym in self.universe:
            if sym in self.open_positions:
                continue  # one position per symbol
            # Fast path: skip if the trigger clearly won't fire
            r5 = self._ret_at(sym, ts, 5)
            if r5 is None or r5 < self.cfg.trigger_x:
                continue
            # Only NOW do full feature computation
            base_row = self._compute_base_features(sym, ts)
            if base_row is None:
                continue
            xs = self._compute_xs_features(sym, ts)
            if xs is None:
                continue
            score = self._score(base_row, xs)
            if score < self.cfg.tau:
                continue
            candidates.append((sym, score, base_row, xs))

        # Rank by score desc, take top slots to fill capacity
        candidates.sort(key=lambda x: -x[1])
        slots_open = self.cfg.k_max - len(self.open_positions)
        for sym, score, base_row, xs in candidates[:slots_open]:
            ok, reason = self._regime_filter(base_row)
            if not ok:
                out.append(Decision(action="skip", symbol=sym, timestamp=ts,
                                     reason=reason, score=score))
                continue
            size_mult = compute_multiplier(self.sizer_recent, self.cfg.sizer)
            if size_mult <= 0:
                out.append(Decision(action="skip", symbol=sym, timestamp=ts,
                                     reason="sizer_zero", score=score,
                                     size_mult=size_mult))
                continue
            bars = self._bars_df(sym)
            entry_price = float(bars.loc[ts, "Close"])
            out.append(Decision(action="enter", symbol=sym, timestamp=ts,
                                 reason="trigger+model+filter",
                                 score=score,
                                 size_mult=size_mult,
                                 notes={
                                     "entry_price": entry_price,
                                     "target_px": entry_price * (1 + self.cfg.target_y),
                                     "stop_px":   entry_price * (1 - self.cfg.stop_z),
                                     "deadline_ts": ts + pd.Timedelta(minutes=self.cfg.max_hold_m),
                                     "spy_atr_pct_60": float(base_row.get("spy_atr_pct_60", np.nan)),
                                     "spy_ret_30":     float(base_row.get("spy_ret_30", np.nan)),
                                 }))

        # Log everything
        for d in out:
            self.decisions_log.append({
                "timestamp": d.timestamp, "symbol": d.symbol,
                "action": d.action, "reason": d.reason,
                "score": d.score, "size_mult": d.size_mult,
                **d.notes,
            })
        return out

    # ---------------- Bookkeeping helpers for the runner ----------------

    def register_entry(self, sym: str, ts: pd.Timestamp, entry_price: float,
                        target_px: float, stop_px: float,
                        deadline_ts: pd.Timestamp, size_mult: float,
                        entry_qty: int = 0):
        self.open_positions[sym] = OpenPosition(
            symbol=sym, entry_ts=ts, entry_price=entry_price,
            target_px=target_px, stop_px=stop_px,
            deadline_ts=deadline_ts, size_mult=size_mult,
            entry_qty=entry_qty)

    def register_exit(self, sym: str, ts: pd.Timestamp, exit_price: float,
                       reason: str) -> float:
        """Close a position, compute net return, feed to sizer.  Returns net_ret."""
        pos = self.open_positions.pop(sym, None)
        if pos is None:
            return 0.0
        gross = (exit_price / pos.entry_price) - 1.0
        net = gross - self.cfg.round_trip
        self.sizer_recent.append(net)
        # Keep last 500 for memory
        if len(self.sizer_recent) > 500:
            self.sizer_recent = self.sizer_recent[-500:]
        return net

    # ---------------- Persistence ----------------

    def snapshot_state(self) -> dict:
        return {
            "open_positions": {k: v.__dict__ for k, v in self.open_positions.items()},
            "sizer_recent":   list(self.sizer_recent),
        }

    def restore_state(self, snap: dict):
        self.open_positions = {}
        for sym, d in snap.get("open_positions", {}).items():
            self.open_positions[sym] = OpenPosition(**d)
        self.sizer_recent = list(snap.get("sizer_recent", []))

    # ---------------- Factory ----------------

    @classmethod
    def load_from_shards(cls, shard_dir: Path, train_years: list[str],
                          cfg: StrategyConfig | None = None
                          ) -> "LiveInferenceEngine":
        """Fit all four models fresh from the shards.  Used by the runner
        so the engine's model artifacts are always in sync with the
        strategy configuration."""
        from stage5b_audit import train_ensemble  # local import to avoid cycles
        from stage5_audit import load_triggers_xs
        cfg = cfg or StrategyConfig()

        # Load feature matrix (with XS)
        matrix_path = REPO / "results/feature_matrix_v1/triggers_with_xs.pkl.gz"
        df = load_triggers_xs(matrix_path)
        v3b, v4b, v3x, v4x = train_ensemble(df, train_years)
        # v4 requires XS features — train separately
        from train_and_backtest_xs import FEATURE_COLS_XS as _fcx
        # (train_ensemble in stage5b_audit already returns v3b/v4b using BASE_FEATURES
        # and v3x/v4x using FEATURE_COLS_XS.)
        return cls(cfg, v3b, v4b, v3x, v4x)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("This is a library — import LiveInferenceEngine to use.")
    print("For offline verification, run: python3 stage6_verify.py")
    print("For live paper trading, run:   python3 stage6_paper.py")

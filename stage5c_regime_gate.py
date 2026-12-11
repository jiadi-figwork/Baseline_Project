"""stage5c_regime_gate.py — day-level regime meta-classifier.

Adds a top-level gate that decides whether the base strategy should trade
at all on a given day.  Features are strictly market-level and known at
start-of-day (no look-ahead into the day's price action):

  spy_ret_5d          — SPY 5-day return through prior close
  spy_ret_20d         — SPY 20-day return
  spy_vol_20d         — 20-day realised daily vol of SPY log returns
  spy_dd_60d          — SPY current close vs its 60-day peak
  breadth_5d          — fraction of stocks-50 universe with 5-day return > 0
  dispersion_5d       — cross-sectional std of 5-day returns

Label for each trading day D:
  1 if the base strategy's realised P&L over D was ≥ 0, else 0.

Training: rotational — for each year Y, train the regime gate on {features,
labels} from the OTHER three years, then apply on Y.  This mirrors the
Stage 5b rotational hold-out so results are directly comparable.

USAGE
-----
    python3 stage5c_regime_gate.py
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

from quantbot.features import FEATURE_COLS as BASE_FEATURES  # noqa: E402
from train_model_v3 import GBTClassifier, TreeNode  # noqa: E402
from train_model import LogisticRegressionNP  # noqa: E402
from train_and_backtest_xs import fit_pair_xs, FEATURE_COLS_XS  # noqa: E402
from stage5_audit import (  # noqa: E402
    simulate_pooled_var, stats, make_super_score, load_triggers_xs,
)
from stage5b_audit import apply_regime_filters, train_ensemble  # noqa: E402
from run_dynamic_intraday import DATA_DIRS, STOCKS_50_BY_ADV  # noqa: E402
from run_ytd_universe_scanner import _find_csv, _load_symbol_data  # noqa: E402

sys.modules["__main__"].TreeNode = TreeNode

GATE_FEATURES = [
    "spy_ret_5d", "spy_ret_20d", "spy_vol_20d",
    "spy_dd_60d", "breadth_5d", "dispersion_5d",
]


# ---------------------------------------------------------------------------
def build_daily_market_features(years: list[str]) -> pd.DataFrame:
    """One DataFrame indexed by trading date with columns = GATE_FEATURES.
    All values are known at START-OF-DAY (computed from prior-day close and
    earlier).  Returned frame carries an extra `date` column that is the
    same as the index for convenience."""
    print("  loading SPY + universe daily closes…")
    all_closes: dict[str, list[pd.Series]] = {}
    for y in years:
        ddir = REPO / DATA_DIRS[y]
        for sym in STOCKS_50_BY_ADV + ["SPY"]:
            try:
                bars = _load_symbol_data(_find_csv(ddir, sym))
            except FileNotFoundError:
                continue
            # RTH close for the last minute of each day
            m = bars.index.hour * 60 + bars.index.minute
            rth = bars.loc[(m >= 570) & (m <= 960)]
            if rth.empty:
                continue
            daily = rth.resample("D").agg({"Close": "last",
                                              "High":  "max",
                                              "Low":   "min"}).dropna()
            all_closes.setdefault(sym, []).append(daily)
    # Concatenate per-symbol multi-year daily bars
    daily_per_sym: dict[str, pd.DataFrame] = {}
    for sym, parts in all_closes.items():
        d = pd.concat(parts).sort_index()
        d = d[~d.index.duplicated(keep="last")]
        daily_per_sym[sym] = d

    if "SPY" not in daily_per_sym:
        raise SystemExit("SPY missing — cannot build regime features")
    spy = daily_per_sym["SPY"]
    print(f"  SPY daily bars: {len(spy):,}  "
          f"({spy.index.min().date()} → {spy.index.max().date()})")

    # ---- SPY features ----
    feats = pd.DataFrame(index=spy.index)
    close = spy["Close"].astype(float)
    logret = np.log(close / close.shift(1))
    feats["spy_ret_5d"]  = close.pct_change(5).shift(1)   # SHIFT so start-of-day
    feats["spy_ret_20d"] = close.pct_change(20).shift(1)
    feats["spy_vol_20d"] = logret.rolling(20, min_periods=20).std().shift(1)
    peak_60 = close.rolling(60, min_periods=20).max()
    feats["spy_dd_60d"] = (close / peak_60 - 1.0).shift(1)

    # ---- Universe breadth + dispersion ----
    print("  computing breadth + dispersion across universe…")
    per_sym_r5 = {}
    for sym, d in daily_per_sym.items():
        if sym == "SPY":
            continue
        per_sym_r5[sym] = d["Close"].pct_change(5)
    r5_wide = pd.DataFrame(per_sym_r5).reindex(feats.index)
    feats["breadth_5d"]    = ((r5_wide > 0).sum(axis=1) /
                                r5_wide.notna().sum(axis=1)).shift(1)
    feats["dispersion_5d"] = r5_wide.std(axis=1).shift(1)

    # Restrict to RTH weekdays and drop any warmup NaNs
    feats = feats.dropna(subset=GATE_FEATURES).copy()
    feats["date"] = feats.index
    print(f"  daily feature rows after warmup: {len(feats):,}")
    return feats


# ---------------------------------------------------------------------------
def trades_to_daily_pnl(trades: list, k_max: int) -> pd.Series:
    """Aggregate per-trade net returns into a per-DAY total-return series.
    Returns Series indexed by date, value = sum of (1/K * net_ret) for that day."""
    if not trades:
        return pd.Series(dtype=float)
    tdf = pd.DataFrame(trades)
    tdf["date"] = pd.to_datetime(tdf["timestamp"]).dt.normalize()
    daily = tdf.groupby("date")["net_ret"].sum() / k_max
    return daily


# ---------------------------------------------------------------------------
def _apply_gate(trades: list, allowed_dates: set) -> list:
    """Keep only trades whose entry date is in allowed_dates."""
    out = []
    for t in trades:
        d = pd.Timestamp(t["timestamp"]).normalize()
        if d in allowed_dates:
            out.append(t)
    return out


def _replay_equity(trades: list, k_max: int) -> pd.Series:
    """Chronologically compound trades using pooled 1/K sizing."""
    if not trades:
        return pd.Series(dtype=float)
    trades = sorted(trades, key=lambda t: pd.Timestamp(t["timestamp"]))
    eq = 1.0
    times = [pd.Timestamp(trades[0]["timestamp"])]
    vals = [1.0]
    for t in trades:
        eq *= (1.0 + (1.0 / k_max) * t["net_ret"])
        times.append(pd.Timestamp(t["timestamp"]))
        vals.append(eq)
    return pd.Series(vals, index=times)


def _stats_from_trades(trades: list, k_max: int, label: str) -> dict:
    eq = _replay_equity(trades, k_max)
    return stats(trades, eq, label)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xs-path",    default="results/feature_matrix_v1/triggers_with_xs.pkl.gz")
    ap.add_argument("--out-dir",    default="results/stage5c_audit")
    ap.add_argument("--beta",       type=float, default=0.7)
    ap.add_argument("--alpha",      type=float, default=0.6)
    ap.add_argument("--tau",        type=float, default=0.58)
    ap.add_argument("--k",          type=int,   default=1)
    ap.add_argument("--gate-tau",   type=float, default=0.50,
                     help="Regime-gate P threshold to allow trading (default 0.50)")
    args = ap.parse_args()
    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    years = ["2023", "2024", "2025", "2026"]

    # ===== Step 1: build daily market features =====
    print(f"[1/4] Building daily market features…")
    daily_feats = build_daily_market_features(years)
    daily_feats.to_csv(out_dir / "daily_market_features.csv", index=False)

    # ===== Step 2: per-year trades (train on other 3, apply on Y) =====
    print(f"\n[2/4] Building per-year trade lists (Stage 5b rotational, filters ON)…")
    df = load_triggers_xs(REPO / args.xs_path)
    yearly_trades: dict[str, list] = {}
    for hold in years:
        train_years = [y for y in years if y != hold]
        v3b, v4b, v3x, v4x = train_ensemble(df, train_years)

        te = df.loc[(df["year"] == hold) & (df["ret_5"] >= 0.01)].copy()
        te["_score"] = make_super_score(v3b, v4b, v3x, v4x, te,
                                            args.beta, args.alpha)
        te_f, _ = apply_regime_filters(te)
        tr, _ = simulate_pooled_var(te_f, "_score", args.tau, args.k, 0.0001)
        yearly_trades[hold] = tr
        # Also compute daily P&L for use as regime-gate LABELS
        daily_pnl = trades_to_daily_pnl(tr, args.k)
        s = _stats_from_trades(tr, args.k, f"{hold} pre-gate")
        print(f"  {hold}  pre-gate  n={s['n']:>4}  ann={s['ann']*100:>+7.2f}%  "
              f"DD={s['max_dd']*100:>+7.2f}%   "
              f"{len(daily_pnl)} trading days")

    # ===== Step 3: rotational regime-gate training + application =====
    print(f"\n[3/4] Training day-level regime gate (rotational)…")
    gate_rows = []
    yearly_eq_ungated: dict[str, pd.Series] = {}
    yearly_eq_gated:   dict[str, pd.Series] = {}

    for hold in years:
        # Build training set: features + labels from OTHER 3 years
        train_years = [y for y in years if y != hold]

        # Aggregate all training-year trades → daily P&L → labels
        train_daily_pnl_parts = []
        for y in train_years:
            tr_y = yearly_trades[y]
            pnl = trades_to_daily_pnl(tr_y, args.k)
            train_daily_pnl_parts.append(pnl)
        train_daily_pnl = pd.concat(train_daily_pnl_parts).sort_index()

        # Feature index: keep only dates present in the training years
        train_dates_mask = daily_feats["date"].dt.year.astype(str).isin(train_years)
        train_feat = daily_feats.loc[train_dates_mask].copy()
        # Join labels: default 0 for days without trades (nothing traded → no P&L → no vote)
        train_feat["daily_pnl"] = train_feat["date"].map(train_daily_pnl).fillna(0.0)
        train_feat["y"] = (train_feat["daily_pnl"] > 0).astype(int)

        # Drop days with no strategy activity (they don't inform the classifier
        # about whether we SHOULD have traded — they're just neutral)
        train_active = train_feat.loc[train_feat["daily_pnl"] != 0.0].copy()
        if len(train_active) < 30:
            print(f"  {hold}  ! only {len(train_active)} active-day training rows, skipping")
            continue

        X_tr = train_active[GATE_FEATURES].to_numpy()
        y_tr = train_active["y"].to_numpy().astype(float)
        pos_share = float(y_tr.mean())
        print(f"  {hold}  regime-gate train days={len(y_tr):,}  "
              f"positive={pos_share*100:.1f}%")

        gate = LogisticRegressionNP(lr=0.5, n_iter=800, l2=0.01)
        gate.fit(X_tr, y_tr)

        # Apply to held-out year: get gate P for each date in that year
        hold_mask = daily_feats["date"].dt.year.astype(str) == hold
        hold_feats = daily_feats.loc[hold_mask].copy()
        X_te = hold_feats[GATE_FEATURES].to_numpy()
        hold_feats["gate_p"] = gate.predict_proba(X_te)

        allowed = set(pd.Timestamp(d).normalize()
                        for d in hold_feats.loc[hold_feats["gate_p"] >= args.gate_tau,
                                                   "date"])

        # Trades before and after gate
        trades_all = yearly_trades[hold]
        trades_gated = _apply_gate(trades_all, allowed)

        s_all   = _stats_from_trades(trades_all,   args.k, f"{hold} pre-gate")
        s_gated = _stats_from_trades(trades_gated, args.k, f"{hold} gated")

        # Estimate days gated
        n_days = len(hold_feats)
        n_open = len(allowed)
        pct_open = n_open / n_days * 100 if n_days else 0
        # Gate diagnostics
        gate_wr_on_pos = float(y_tr.mean())

        gate_rows.append({
            "hold_year":       hold,
            "n_train_days":    len(y_tr),
            "train_positive_share": pos_share,
            "n_hold_days":     n_days,
            "n_days_open":     n_open,
            "pct_days_open":   pct_open / 100.0,
            "n_pre_gate":      s_all["n"],
            "ann_pre_gate":    s_all["ann"],
            "dd_pre_gate":     s_all["max_dd"],
            "n_gated":         s_gated["n"],
            "ann_gated":       s_gated["ann"],
            "dd_gated":        s_gated["max_dd"],
            "wr_gated":        s_gated["wr"],
        })
        yearly_eq_ungated[hold] = _replay_equity(trades_all,   args.k)
        yearly_eq_gated  [hold] = _replay_equity(trades_gated, args.k)

        print(f"  {hold}  gate open {pct_open:5.1f}%  "
              f"| pre  n={s_all['n']:>4} ann={s_all['ann']*100:>+7.2f}%  "
              f"| gated n={s_gated['n']:>4} ann={s_gated['ann']*100:>+7.2f}%  "
              f"DD={s_gated['max_dd']*100:>+7.2f}%")

    rot = pd.DataFrame(gate_rows)
    rot.to_csv(out_dir / "rotational_gated.csv", index=False)

    print(f"\n[4/4] Acceptance metrics with regime gate:")
    min_ann = rot["ann_gated"].min()
    mean_ann = rot["ann_gated"].mean()
    n_positive = int((rot["ann_gated"] > 0).sum())
    worst_dd = rot["dd_gated"].min()
    print(f"    minimum-year annualized  : {min_ann*100:+.2f}%  "
          f"({'✓ ≥ 0%' if min_ann >= 0 else '✗ NEGATIVE'})")
    print(f"    mean-of-years annualized : {mean_ann*100:+.2f}%")
    print(f"    years with positive ann  : {n_positive}/{len(rot)}")
    print(f"    worst drawdown           : {worst_dd*100:+.2f}%")

    # Compare with Stage 5b (from CSV if exists)
    print(f"\n Stage-by-stage acceptance progression (min-year ann):")
    prior_5 = -0.2742  # from Stage 5 baseline
    prior_5b_min = rot["ann_pre_gate"].min()
    prior_5b_mean = rot["ann_pre_gate"].mean()
    print(f"    Stage 5   (no fixes)       : min = {prior_5*100:+.2f}%  "
          f"(2024 catastrophic)")
    print(f"    Stage 5b  (regime filters) : min = {prior_5b_min*100:+.2f}%  "
          f"mean = {prior_5b_mean*100:+.2f}%")
    print(f"    Stage 5c  (+ regime gate)  : min = {min_ann*100:+.2f}%  "
          f"mean = {mean_ann*100:+.2f}%  ← current")

    verdict = ("✓ DEPLOY-READY" if min_ann >= 0 and mean_ann >= 0.10
                else "◐ MARGINAL" if min_ann >= -0.05
                else "✗ NOT READY")
    print(f"\nVERDICT: {verdict}")

    # ===== Render comparison chart =====
    NAVY = "#1E2761"; TEAL = "#1C7293"; GOLD = "#F5B700"
    GREEN = "#10B981"; RED = "#EF4444"; MUTED = "#64748B"; LIGHT = "#E2E8F0"
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#475569", "axes.labelcolor": "#475569",
        "xtick.color": "#475569", "ytick.color": "#475569",
    })

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

    # Left panel: rotational hold-out — three-stage progression
    ax = axes[0]
    xs = np.arange(len(rot))
    # Stage 5b values (pre-gate)
    ax.bar(xs - 0.22, rot["ann_pre_gate"] * 100, width=0.44,
             color=MUTED, alpha=0.75, label="Stage 5b (filters only)")
    ax.bar(xs + 0.22, rot["ann_gated"] * 100, width=0.44,
             color=NAVY, alpha=0.95, label="Stage 5c (filters + regime gate)")
    for i in range(len(rot)):
        ax.text(i - 0.22, rot["ann_pre_gate"].iloc[i] * 100 +
                 (1 if rot["ann_pre_gate"].iloc[i] >= 0 else -3),
                 f"{rot['ann_pre_gate'].iloc[i]*100:+.1f}%",
                 ha="center", fontsize=8.5, color=MUTED)
        ax.text(i + 0.22, rot["ann_gated"].iloc[i] * 100 +
                 (1 if rot["ann_gated"].iloc[i] >= 0 else -3),
                 f"{rot['ann_gated'].iloc[i]*100:+.1f}%",
                 ha="center", fontsize=8.5, color=NAVY, fontweight="bold")
    ax.axhline(0, color=RED, lw=0.8, alpha=0.6)
    ax.axhline(10, color=GREEN, lw=0.5, linestyle=":", alpha=0.5)
    ax.set_xticks(xs); ax.set_xticklabels(rot["hold_year"].tolist())
    ax.set_xlabel("Hold-out year")
    ax.set_ylabel("Annualized return (%)")
    ax.set_title("Rotational hold-out — Stage 5b vs Stage 5c",
                    fontsize=12, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, axis="y", color=LIGHT, linestyle="--", lw=0.5)

    # Right panel: 2024 equity curves (the failure case)
    ax = axes[1]
    if "2024" in yearly_eq_ungated and not yearly_eq_ungated["2024"].empty:
        eq_u = yearly_eq_ungated["2024"]
        ax.plot(eq_u.index, eq_u.values, color=MUTED, lw=1.5,
                 label=f"Filters only  {(eq_u.iloc[-1]-1)*100:+.1f}%")
    if "2024" in yearly_eq_gated and not yearly_eq_gated["2024"].empty:
        eq_g = yearly_eq_gated["2024"]
        ax.plot(eq_g.index, eq_g.values, color=NAVY, lw=2.3,
                 label=f"Filters + regime gate  {(eq_g.iloc[-1]-1)*100:+.1f}%")
    ax.axhline(1.0, color=MUTED, lw=0.7, linestyle="--", alpha=0.6)
    ax.set_xlabel("Trade timestamp (2024)")
    ax.set_ylabel("Equity")
    ax.set_title("2024 hold-out — did the regime gate rescue it?",
                    fontsize=12, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, color=LIGHT, linestyle="--", lw=0.5)

    fig.suptitle("Stage 5c — Day-level Regime Meta-Classifier",
                    fontsize=13.5, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "audit5c_panel.png", dpi=150, bbox_inches="tight",
                 facecolor="white")
    plt.close(fig)

    summary = {
        "min_ann_gated":         float(min_ann),
        "mean_ann_gated":        float(mean_ann),
        "n_positive_gated":      n_positive,
        "worst_dd_gated":        float(worst_dd),
        "min_ann_pre_gate":      float(rot["ann_pre_gate"].min()),
        "mean_ann_pre_gate":     float(rot["ann_pre_gate"].mean()),
        "verdict":               verdict,
        "yearly":                gate_rows,
    }
    with (out_dir / "audit5c_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n→ outputs in {out_dir}")


if __name__ == "__main__":
    main()

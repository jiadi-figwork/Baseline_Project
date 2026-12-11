"""Multi-strategy correlation & ensemble analysis.

Loads the daily returns of every candidate sleeve we've backtested so far —
scanner cutoff90, ORB vanilla15, and the VWAP/gap/NR variants — then reports:

  1.  Per-sleeve summary   : total return, ann. Sharpe, vol, hit rate
  2.  Pairwise correlation : Pearson ρ on daily returns (per-year + combined)
  3.  Ensemble simulations :
        a. Equal-weight across positive-Sharpe sleeves
        b. Inverse-vol across positive-Sharpe sleeves
        c. Inverse-vol across ALL sleeves (tests if uncorrelated losers help)
        d. Pair sweeps against the anchor sleeve (ORB vanilla15)

Outputs land in results_multi_strategy/
  - daily_returns_wide.csv      (Date × Strategy matrix, in % return units)
  - correlation_matrix.csv      (combined-year pairwise ρ)
  - correlation_matrix_2025.csv
  - correlation_matrix_2026.csv
  - per_strategy_summary.csv
  - ensemble_summary.csv

The scanner daily returns reuse the CSV run_correlation_analysis.py already
persisted in results_correlation/scanner_daily_returns.csv.  If that file is
missing the script aborts with a clear error instead of silently skipping.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results_multi_strategy"

TRADING_DAYS_PER_YEAR = 252

# Catalog of daily-return CSVs to ingest.  Each entry is:
#   (strategy_label, path, return_column_name)
# All files share the same shape (year, date, portfolio_return_pct) except the
# scanner CSV, which writes the return under a custom column.
STRATEGY_SOURCES: list[tuple[str, Path, str]] = [
    ("scanner_cutoff90", HERE / "results_correlation" / "scanner_daily_returns.csv", "scanner_ret_pct"),
    ("orb_vanilla15",    HERE / "results_orb"         / "daily_vanilla15.csv",      "portfolio_return_pct"),
    ("orb_v15_7sym",     HERE / "results_orb_7sym"    / "daily_vanilla15.csv",      "portfolio_return_pct"),
    ("orb_v30_7sym",     HERE / "results_orb_7sym"    / "daily_vanilla30.csv",      "portfolio_return_pct"),
    ("orb_60min_7sym",   HERE / "results_orb_7sym"    / "daily_orb_60min.csv",      "portfolio_return_pct"),
    ("orb_vanilla30",    HERE / "results_orb"         / "daily_vanilla30.csv",      "portfolio_return_pct"),
    ("orb_volconfirm15", HERE / "results_orb"         / "daily_volconfirm15.csv",   "portfolio_return_pct"),
    ("vwap_z15",         HERE / "results_candidates"  / "daily_vwap_z15.csv",       "portfolio_return_pct"),
    ("vwap_z20",         HERE / "results_candidates"  / "daily_vwap_z20.csv",       "portfolio_return_pct"),
    ("vwap_z15_w60",     HERE / "results_candidates"  / "daily_vwap_z15_w60.csv",   "portfolio_return_pct"),
    ("gap_cont_040",     HERE / "results_candidates"  / "daily_gap_cont_040.csv",   "portfolio_return_pct"),
    ("gap_cont_060",     HERE / "results_candidates"  / "daily_gap_cont_060.csv",   "portfolio_return_pct"),
    ("gap_fade_040",     HERE / "results_candidates"  / "daily_gap_fade_040.csv",   "portfolio_return_pct"),
    ("gap_fade_060",     HERE / "results_candidates"  / "daily_gap_fade_060.csv",   "portfolio_return_pct"),
    ("nr4",              HERE / "results_candidates"  / "daily_nr4.csv",            "portfolio_return_pct"),
    ("nr7",              HERE / "results_candidates"  / "daily_nr7.csv",            "portfolio_return_pct"),
    ("xsm_top2_lb20",    HERE / "results_xsm"         / "daily_xsm_top2_lb20.csv",  "portfolio_return_pct"),
    ("xsm_top2_lb40",    HERE / "results_xsm"         / "daily_xsm_top2_lb40.csv",  "portfolio_return_pct"),
    ("xsm_top3_lb20",    HERE / "results_xsm"         / "daily_xsm_top3_lb20.csv",  "portfolio_return_pct"),
    ("xsm_ls_top2_lb20", HERE / "results_xsm"         / "daily_xsm_ls_top2_lb20.csv","portfolio_return_pct"),
]

ANCHOR_STRATEGY = "orb_vanilla15"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _load_sleeve(label: str, path: Path, col: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"missing daily CSV for '{label}': {path}")
    df = pd.read_csv(path)
    if col not in df.columns:
        raise KeyError(f"column '{col}' not in {path}")
    df = df[["year", "date", col]].copy()
    df.columns = ["year", "date", label]
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["year"] = df["year"].astype(str)
    return df


def load_all_strategies() -> pd.DataFrame:
    """Return a wide dataframe: rows = trading date, cols = strategy returns."""
    merged: pd.DataFrame | None = None
    for label, path, col in STRATEGY_SOURCES:
        sleeve = _load_sleeve(label, path, col)
        if merged is None:
            merged = sleeve
        else:
            merged = merged.merge(sleeve, on=["year", "date"], how="outer")
    assert merged is not None
    merged = merged.sort_values("date").reset_index(drop=True)
    # Any NaN means the strategy produced no daily row for that date — treat
    # as 0% return (no trade == flat) which is what all our runners intend.
    strat_cols = [lbl for lbl, _, _ in STRATEGY_SOURCES]
    merged[strat_cols] = merged[strat_cols].fillna(0.0)
    return merged


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def summarize_series(ret_pct: pd.Series) -> dict:
    """Takes daily % returns, returns total / ann vol / sharpe / etc."""
    ret = pd.to_numeric(ret_pct, errors="coerce").dropna() / 100.0
    if ret.empty:
        return {
            "days": 0,
            "trading_days": 0,
            "total_return_pct": 0.0,
            "ann_vol_pct": 0.0,
            "ann_sharpe": 0.0,
            "hit_rate_pct": 0.0,
            "best_day_pct": 0.0,
            "worst_day_pct": 0.0,
        }
    total_ret = (1.0 + ret).prod() - 1.0
    mu = ret.mean()
    sd = ret.std(ddof=1)
    sharpe = (mu / sd) * np.sqrt(TRADING_DAYS_PER_YEAR) if sd > 0 else 0.0
    nonzero = ret[ret != 0]
    hit_rate = float((nonzero > 0).mean() * 100) if not nonzero.empty else 0.0
    return {
        "days": int(len(ret)),
        "trading_days": int((ret != 0).sum()),
        "total_return_pct": round(total_ret * 100, 3),
        "ann_vol_pct": round(sd * np.sqrt(TRADING_DAYS_PER_YEAR) * 100, 3),
        "ann_sharpe": round(sharpe, 3),
        "hit_rate_pct": round(hit_rate, 2),
        "best_day_pct": round(float(ret.max()) * 100, 3),
        "worst_day_pct": round(float(ret.min()) * 100, 3),
    }


def per_strategy_summary(df: pd.DataFrame, strat_cols: list[str]) -> pd.DataFrame:
    rows = []
    for label in strat_cols:
        # Combined
        combined = summarize_series(df[label])
        combined["strategy"] = label
        combined["scope"] = "combined"
        rows.append(combined)
        # Per year
        for yr, grp in df.groupby("year"):
            stats = summarize_series(grp[label])
            stats["strategy"] = label
            stats["scope"] = str(yr)
            rows.append(stats)
    out = pd.DataFrame(rows)[
        [
            "strategy", "scope", "days", "trading_days",
            "total_return_pct", "ann_vol_pct", "ann_sharpe",
            "hit_rate_pct", "best_day_pct", "worst_day_pct",
        ]
    ]
    # Sort so combined is first for each strat, then years
    scope_order = {"combined": 0, "2025": 1, "2026": 2}
    out["_scope_rank"] = out["scope"].map(scope_order).fillna(9)
    out = out.sort_values(["strategy", "_scope_rank"]).drop(columns="_scope_rank")
    return out.reset_index(drop=True)


def correlation_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df[cols].corr(method="pearson").round(3)


# ---------------------------------------------------------------------------
# Ensemble constructors
# ---------------------------------------------------------------------------
def _apply_weights(df: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    total = sum(abs(w) for w in weights.values())
    if total <= 0:
        raise ValueError("weights sum to zero")
    normed = {k: w / total for k, w in weights.items()}
    series = pd.Series(0.0, index=df.index)
    for k, w in normed.items():
        series = series + df[k] * w
    return series


def equal_weight(sleeves: Iterable[str]) -> dict[str, float]:
    sleeves = list(sleeves)
    if not sleeves:
        return {}
    w = 1.0 / len(sleeves)
    return {s: w for s in sleeves}


def inverse_vol_weight(df: pd.DataFrame, sleeves: Iterable[str]) -> dict[str, float]:
    sleeves = list(sleeves)
    vols = {s: df[s].std(ddof=1) for s in sleeves}
    inv = {s: (1.0 / vols[s] if vols[s] > 0 else 0.0) for s in sleeves}
    tot = sum(inv.values())
    if tot <= 0:
        return equal_weight(sleeves)
    return {s: v / tot for s, v in inv.items()}


def pair_sweep(
    df: pd.DataFrame,
    anchor: str,
    partner: str,
    weights: Iterable[float] = (0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0),
) -> pd.DataFrame:
    """For each weight w applied to `partner`, compute blend stats."""
    rows = []
    for w_partner in weights:
        blend = df[anchor] * (1.0 - w_partner) + df[partner] * w_partner
        stats = summarize_series(blend)
        stats["w_partner"] = round(w_partner, 3)
        stats["partner"] = partner
        rows.append(stats)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 78}")
    print(" Multi-strategy correlation & ensemble analysis")
    print(f"{'=' * 78}")

    wide = load_all_strategies()
    strat_cols = [lbl for lbl, _, _ in STRATEGY_SOURCES]
    print(f"  Loaded {len(wide)} daily rows across {len(strat_cols)} sleeves")
    print(f"  Strategies: {', '.join(strat_cols)}")

    wide.to_csv(OUT_DIR / "daily_returns_wide.csv", index=False)

    # -- Per-sleeve summary ------------------------------------------------
    summary = per_strategy_summary(wide, strat_cols)
    summary.to_csv(OUT_DIR / "per_strategy_summary.csv", index=False)

    print(f"\n{'-' * 78}")
    print(" Per-strategy summary (combined 2025+2026 rows shown)")
    print(f"{'-' * 78}")
    combined = summary[summary["scope"] == "combined"].drop(columns="scope")
    combined = combined.sort_values("ann_sharpe", ascending=False).reset_index(drop=True)
    print(combined.to_string(index=False))

    # -- Correlation matrices ---------------------------------------------
    corr_combined = correlation_matrix(wide, strat_cols)
    corr_combined.to_csv(OUT_DIR / "correlation_matrix.csv")
    print(f"\n{'-' * 78}")
    print(" Pairwise Pearson ρ — combined 2025+2026")
    print(f"{'-' * 78}")
    print(corr_combined.to_string())

    for yr, grp in wide.groupby("year"):
        corr_yr = correlation_matrix(grp, strat_cols)
        corr_yr.to_csv(OUT_DIR / f"correlation_matrix_{yr}.csv")

    # -- Ensemble simulations ---------------------------------------------
    ensemble_rows: list[dict] = []

    # Determine positive-Sharpe sleeves on combined series
    pos_sharpe_sleeves = combined[combined["ann_sharpe"] > 0]["strategy"].tolist()

    def record(name: str, returns: pd.Series, weights: dict[str, float]) -> None:
        stats = summarize_series(returns)
        stats["ensemble"] = name
        stats["weights"] = "; ".join(f"{k}={w:.3f}" for k, w in weights.items() if w > 0)
        ensemble_rows.append(stats)

    if pos_sharpe_sleeves:
        w = equal_weight(pos_sharpe_sleeves)
        record("equal_weight_positive_sharpe", _apply_weights(wide, w), w)
        w = inverse_vol_weight(wide, pos_sharpe_sleeves)
        record("inverse_vol_positive_sharpe", _apply_weights(wide, w), w)

    # Inverse-vol across ALL sleeves (even losers, to test uncorrelated-loser hypothesis)
    w_all = inverse_vol_weight(wide, strat_cols)
    record("inverse_vol_all", _apply_weights(wide, w_all), w_all)

    # Equal weight across the 3 strongest sleeves
    top3 = combined.head(3)["strategy"].tolist()
    if len(top3) == 3:
        w = equal_weight(top3)
        record("equal_weight_top3", _apply_weights(wide, w), w)

    # Classic scanner+ORB baseline as a sanity check
    if {"scanner_cutoff90", "orb_vanilla15"}.issubset(strat_cols):
        for w_scan in (0.25, 0.30, 0.40):
            weights = {"scanner_cutoff90": w_scan, "orb_vanilla15": 1 - w_scan}
            record(f"scanner_{w_scan:.2f}_orb_{1 - w_scan:.2f}",
                   _apply_weights(wide[["scanner_cutoff90", "orb_vanilla15"]], weights),
                   weights)

    # 7-symbol ORB blends — same weight grid, but the ORB sleeve is the
    # upgraded universe (XLK XLE XLV XLY GLD SPY QQQ) instead of including TLT.
    if {"scanner_cutoff90", "orb_v15_7sym"}.issubset(strat_cols):
        for w_scan in (0.20, 0.25, 0.30, 0.35, 0.40):
            weights = {"scanner_cutoff90": w_scan, "orb_v15_7sym": 1 - w_scan}
            record(f"scanner_{w_scan:.2f}_orb7sym_{1 - w_scan:.2f}",
                   _apply_weights(wide[["scanner_cutoff90", "orb_v15_7sym"]], weights),
                   weights)

    # 3-way blend search: scanner + orb_v15_7sym + (third sleeve)
    # Probes whether a third uncorrelated sleeve adds Sharpe on top of
    # the current 2-way champion (scanner_0.35_orb7sym_0.65 = 1.547).
    third_sleeves = ["gap_cont_040", "orb_v30_7sym", "orb_60min_7sym",
                     "orb_volconfirm15", "vwap_z15", "vwap_z20",
                     "xsm_top2_lb20", "xsm_top2_lb40"]
    if {"scanner_cutoff90", "orb_v15_7sym"}.issubset(strat_cols):
        for third in third_sleeves:
            if third not in strat_cols:
                continue
            # Sweep both anchors: scanner ∈ {0.20, 0.30}, third ∈ {0.05, 0.10, 0.15, 0.20}
            for w_scan in (0.20, 0.25, 0.30, 0.35):
                for w_third in (0.05, 0.10, 0.15, 0.20, 0.25):
                    w_orb = 1 - w_scan - w_third
                    if w_orb <= 0:
                        continue
                    weights = {"scanner_cutoff90": w_scan,
                               "orb_v15_7sym": w_orb,
                               third: w_third}
                    record(f"3way_scan{w_scan:.2f}_orb7{w_orb:.2f}_{third}{w_third:.2f}",
                           _apply_weights(wide[["scanner_cutoff90", "orb_v15_7sym", third]], weights),
                           weights)

    # 4-way blend search: scanner + orb_v15_7sym + xsm_top2_lb20 + xsm_top2_lb40
    # Tests whether stacking the 40d XSM lookback on top of the 20d adds Sharpe
    # despite the two XSM variants being internally correlated (ρ ≈ 0.67).
    if {"scanner_cutoff90", "orb_v15_7sym", "xsm_top2_lb20", "xsm_top2_lb40"}.issubset(strat_cols):
        for w_scan in (0.15, 0.20, 0.25, 0.30):
            for w_xsm20 in (0.15, 0.20, 0.25, 0.30):
                for w_xsm40 in (0.05, 0.10, 0.15, 0.20):
                    w_orb = 1 - w_scan - w_xsm20 - w_xsm40
                    if w_orb <= 0.20:
                        continue  # keep ORB sleeve meaningful
                    weights = {
                        "scanner_cutoff90": w_scan,
                        "orb_v15_7sym":     w_orb,
                        "xsm_top2_lb20":    w_xsm20,
                        "xsm_top2_lb40":    w_xsm40,
                    }
                    label = (f"4way_scan{w_scan:.2f}_orb7{w_orb:.2f}"
                             f"_xsm20{w_xsm20:.2f}_xsm40{w_xsm40:.2f}")
                    record(label,
                           _apply_weights(wide[list(weights)], weights),
                           weights)
        # Equal-weight 4-way for reference
        eq4 = {"scanner_cutoff90": 0.25, "orb_v15_7sym": 0.25,
               "xsm_top2_lb20": 0.25, "xsm_top2_lb40": 0.25}
        record("4way_equal_weight",
               _apply_weights(wide[list(eq4)], eq4),
               eq4)
        # Inverse-vol 4-way for reference
        invol4 = inverse_vol_weight(wide,
                                    ["scanner_cutoff90", "orb_v15_7sym",
                                     "xsm_top2_lb20", "xsm_top2_lb40"])
        record("4way_inverse_vol", _apply_weights(wide[list(invol4)], invol4), invol4)

    # Multi-horizon ORB blend: 15-min + 30-min + 60-min on the 7-sym universe.
    # Tests whether different breakout windows capture independent edges.
    horizons = [s for s in ("orb_v15_7sym", "orb_v30_7sym", "orb_60min_7sym") if s in strat_cols]
    if len(horizons) >= 2:
        # Equal-weight across the available horizons
        w = equal_weight(horizons)
        record(f"orb_multi_horizon_eq_{'+'.join(horizons)}", _apply_weights(wide, w), w)
        # Inverse-vol across the available horizons
        w = inverse_vol_weight(wide, horizons)
        record(f"orb_multi_horizon_invol_{'+'.join(horizons)}", _apply_weights(wide, w), w)
        # Pair the multi-horizon ORB blend with scanner at the 35/65 mix
        if "scanner_cutoff90" in strat_cols:
            for w_scan in (0.25, 0.30, 0.35, 0.40):
                multi_orb = _apply_weights(wide, w)  # use inv-vol weighted multi-horizon
                blend = wide["scanner_cutoff90"] * w_scan + multi_orb * (1 - w_scan)
                stats = summarize_series(blend)
                stats["ensemble"] = f"scanner_{w_scan:.2f}_orbMH_{1 - w_scan:.2f}"
                stats["weights"] = f"scanner={w_scan:.2f}; orb_multi_horizon={1 - w_scan:.2f}"
                ensemble_rows.append(stats)

    ens_df = pd.DataFrame(ensemble_rows)[
        ["ensemble", "days", "trading_days",
         "total_return_pct", "ann_vol_pct", "ann_sharpe",
         "hit_rate_pct", "best_day_pct", "worst_day_pct", "weights"]
    ]
    ens_df = ens_df.sort_values("ann_sharpe", ascending=False).reset_index(drop=True)
    ens_df.to_csv(OUT_DIR / "ensemble_summary.csv", index=False)

    print(f"\n{'-' * 78}")
    print(" Ensemble simulation — sorted by ann Sharpe (combined years)")
    print(f"{'-' * 78}")
    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
        print(ens_df.to_string(index=False))

    # -- Pair sweeps vs anchor --------------------------------------------
    pair_all: list[pd.DataFrame] = []
    for partner in strat_cols:
        if partner == ANCHOR_STRATEGY:
            continue
        swept = pair_sweep(wide, ANCHOR_STRATEGY, partner)
        swept["anchor"] = ANCHOR_STRATEGY
        pair_all.append(swept)
    pair_df = pd.concat(pair_all, ignore_index=True)
    pair_df.to_csv(OUT_DIR / "pair_sweep_vs_anchor.csv", index=False)

    # Second pair sweep with orb_v15_7sym as anchor, to see how the upgraded
    # universe pairs with every other sleeve.
    if "orb_v15_7sym" in strat_cols:
        pair_all_7 = []
        for partner in strat_cols:
            if partner == "orb_v15_7sym":
                continue
            swept = pair_sweep(wide, "orb_v15_7sym", partner)
            swept["anchor"] = "orb_v15_7sym"
            pair_all_7.append(swept)
        pair7_df = pd.concat(pair_all_7, ignore_index=True)
        pair7_df.to_csv(OUT_DIR / "pair_sweep_vs_orb_v15_7sym.csv", index=False)
        best7 = (
            pair7_df.sort_values(["partner", "ann_sharpe"], ascending=[True, False])
            .groupby("partner", as_index=False)
            .head(1)
            .sort_values("ann_sharpe", ascending=False)
        )
        print(f"\n{'-' * 78}")
        print(" Pair sweep — anchor = orb_v15_7sym (best-Sharpe partner each)")
        print(f"{'-' * 78}")
        with pd.option_context("display.max_colwidth", 80, "display.width", 200):
            print(best7.to_string(index=False))

    # For each partner, pick the best-Sharpe blend
    best_per_partner = (
        pair_df.sort_values(["partner", "ann_sharpe"], ascending=[True, False])
        .groupby("partner", as_index=False)
        .head(1)
        .sort_values("ann_sharpe", ascending=False)
    )
    print(f"\n{'-' * 78}")
    print(f" Best blend per partner vs {ANCHOR_STRATEGY} (combined years)")
    print(f"{'-' * 78}")
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(best_per_partner[[
            "partner", "w_partner", "total_return_pct",
            "ann_vol_pct", "ann_sharpe", "hit_rate_pct",
        ]].to_string(index=False))

    print(f"\n{'-' * 78}")
    print(f" Outputs written to {OUT_DIR.relative_to(HERE)}/")
    print(f"{'-' * 78}")


if __name__ == "__main__":
    main()

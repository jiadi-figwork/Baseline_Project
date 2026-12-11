"""run_multi_strategy_correlation_14sym.py — Wider-window 4-sleeve analysis.

Companion to run_multi_strategy_correlation.py, focused on the
14-symbol expanded universe across 2023..2026 YTD so we can see how the
sleeves behave outside the 6-sym × 2025-2026 window we originally tuned
on.

Sleeves & variants ingested
---------------------------
    scanner_14sym         results_scanner_14sym/daily_scanner.csv
    orb_v15_14sym         results_orb_14sym/daily_vanilla15.csv
    orb_v30_14sym         results_orb_14sym/daily_vanilla30.csv
    orb_volconfirm15_14sym results_orb_14sym/daily_volconfirm15.csv
    orb_rr2_v15_14sym     results_orb_14sym/daily_rr2_vanilla15.csv
    xsm_top2_lb40_14sym   results_xsm_14sym/daily_xsm_top2_lb40.csv
    xsm_top2_lb20_14sym   results_xsm_14sym/daily_xsm_top2_lb20.csv
    xsm_top3_lb20_14sym   results_xsm_14sym/daily_xsm_top3_lb20.csv
    ibs_th30_14sym        results_ibs_14sym/daily_ibs_th30.csv
    ibs_th20_14sym        results_ibs_14sym/daily_ibs_th20.csv
    ibs_top5_14sym        results_ibs_14sym/daily_ibs_top5.csv

Outputs
-------
    results_multi_strategy_14sym/
        daily_returns_wide.csv
        per_strategy_summary.csv
        correlation_matrix.csv
        correlation_matrix_<year>.csv
        ensemble_summary.csv          equal-weight, inv-vol, top-2/3/4 blends

Usage
-----
    python3 run_multi_strategy_correlation_14sym.py
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results_multi_strategy_14sym"
TRADING_DAYS_PER_YEAR = 252
RISK_FREE_RATE_ANNUAL = 0.042  # ~ avg 3-mo T-bill 2023-2026


STRATEGY_SOURCES: list[tuple[str, Path, str]] = [
    ("scanner_14sym",          HERE / "results_scanner_14sym" / "daily_scanner.csv",            "portfolio_return_pct"),
    ("orb_v15_14sym",          HERE / "results_orb_14sym"     / "daily_vanilla15.csv",          "portfolio_return_pct"),
    ("orb_v30_14sym",          HERE / "results_orb_14sym"     / "daily_vanilla30.csv",          "portfolio_return_pct"),
    ("orb_volconfirm15_14sym", HERE / "results_orb_14sym"     / "daily_volconfirm15.csv",       "portfolio_return_pct"),
    ("orb_rr2_v15_14sym",      HERE / "results_orb_14sym"     / "daily_rr2_vanilla15.csv",      "portfolio_return_pct"),
    ("xsm_top2_lb40_14sym",    HERE / "results_xsm_14sym"     / "daily_xsm_top2_lb40.csv",      "portfolio_return_pct"),
    ("xsm_top2_lb20_14sym",    HERE / "results_xsm_14sym"     / "daily_xsm_top2_lb20.csv",      "portfolio_return_pct"),
    ("xsm_top3_lb20_14sym",    HERE / "results_xsm_14sym"     / "daily_xsm_top3_lb20.csv",      "portfolio_return_pct"),
    ("ibs_th30_14sym",         HERE / "results_ibs_14sym"     / "daily_ibs_th30.csv",           "portfolio_return_pct"),
    ("ibs_th20_14sym",         HERE / "results_ibs_14sym"     / "daily_ibs_th20.csv",           "portfolio_return_pct"),
    ("ibs_top5_14sym",         HERE / "results_ibs_14sym"     / "daily_ibs_top5.csv",           "portfolio_return_pct"),
]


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
    merged: pd.DataFrame | None = None
    for label, path, col in STRATEGY_SOURCES:
        sleeve = _load_sleeve(label, path, col)
        if merged is None:
            merged = sleeve
        else:
            merged = merged.merge(sleeve, on=["year", "date"], how="outer")
    assert merged is not None
    merged = merged.sort_values("date").reset_index(drop=True)
    strat_cols = [lbl for lbl, _, _ in STRATEGY_SOURCES]
    merged[strat_cols] = merged[strat_cols].fillna(0.0)
    return merged


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------
def summarize_series(ret_pct: pd.Series) -> dict:
    ret = pd.to_numeric(ret_pct, errors="coerce").dropna() / 100.0
    if ret.empty:
        return {"days": 0, "total_return_pct": 0.0, "ann_vol_pct": 0.0,
                "ann_sharpe_gross": 0.0, "ann_sharpe_net": 0.0,
                "hit_rate_pct": 0.0, "best_day_pct": 0.0, "worst_day_pct": 0.0,
                "ann_return_pct": 0.0}
    total = (1.0 + ret).prod() - 1.0
    n_days = len(ret)
    yrs = n_days / TRADING_DAYS_PER_YEAR
    ann_ret = (1.0 + total) ** (1.0 / yrs) - 1.0 if yrs > 0 else 0.0
    vol = ret.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
    if vol > 0:
        sharpe_g = ret.mean() / ret.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
        sharpe_n = (ann_ret - RISK_FREE_RATE_ANNUAL) / vol
    else:
        sharpe_g, sharpe_n = 0.0, 0.0
    return {
        "days": int(n_days),
        "total_return_pct": float(total * 100.0),
        "ann_return_pct":   float(ann_ret * 100.0),
        "ann_vol_pct":      float(vol * 100.0),
        "ann_sharpe_gross": float(sharpe_g),
        "ann_sharpe_net":   float(sharpe_n),
        "hit_rate_pct":     float((ret > 0).mean() * 100.0),
        "best_day_pct":     float(ret.max() * 100.0),
        "worst_day_pct":    float(ret.min() * 100.0),
    }


# ---------------------------------------------------------------------------
# Ensemble helpers
# ---------------------------------------------------------------------------
def equal_weight_blend(merged: pd.DataFrame, sleeves: list[str]) -> pd.Series:
    return merged[sleeves].mean(axis=1)


def inv_vol_blend(merged: pd.DataFrame, sleeves: list[str]) -> pd.Series:
    vols = {}
    for s in sleeves:
        ret = merged[s] / 100.0
        v = ret.std(ddof=1)
        vols[s] = max(v, 1e-9)
    inv = {s: 1.0 / v for s, v in vols.items()}
    total = sum(inv.values())
    weights = {s: inv[s] / total for s in sleeves}
    out = sum(weights[s] * merged[s] for s in sleeves)
    return out, weights


def best_blend_search(merged: pd.DataFrame, sleeves: list[str], k: int) -> list[dict]:
    """Try every k-tuple (and within each tuple try equal + inv-vol weights).
    Return rows ranked by net Sharpe.
    """
    rows: list[dict] = []
    for combo in itertools.combinations(sleeves, k):
        blend_eq = equal_weight_blend(merged, list(combo))
        s_eq = summarize_series(blend_eq)
        rows.append({
            "blend":  "+".join(combo),
            "weight": "equal",
            **s_eq,
        })
        blend_iv, w = inv_vol_blend(merged, list(combo))
        s_iv = summarize_series(blend_iv)
        rows.append({
            "blend":  "+".join(combo),
            "weight": "inv_vol",
            **s_iv,
            **{f"w_{s}": round(w[s], 4) for s in combo},
        })
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    merged = load_all_strategies()
    print(f"Loaded {len(merged)} day rows across "
          f"{merged['year'].nunique()} years.")

    sleeves = [lbl for lbl, _, _ in STRATEGY_SOURCES]
    merged.to_csv(OUT_DIR / "daily_returns_wide.csv", index=False)

    # ---------------- Per-sleeve summary -----------------
    per = []
    for s in sleeves:
        st = summarize_series(merged[s])
        st["strategy"] = s
        per.append(st)
    pd.DataFrame(per).set_index("strategy").to_csv(OUT_DIR / "per_strategy_summary.csv")

    # ---------------- Correlation matrices ----------------
    rr = merged[sleeves]
    rr.corr(method="pearson").round(3).to_csv(OUT_DIR / "correlation_matrix.csv")
    for year, group in merged.groupby("year"):
        if len(group) < 5:
            continue
        group[sleeves].corr(method="pearson").round(3).to_csv(
            OUT_DIR / f"correlation_matrix_{year}.csv"
        )

    # ---------------- Blends ----------------
    # 1.  Single sleeves
    rows: list[dict] = []
    for s in sleeves:
        st = summarize_series(merged[s])
        rows.append({"blend": s, "weight": "single", **st})

    # 2.  All pairs / triples / 4-tuples
    for k in (2, 3, 4):
        rows.extend(best_blend_search(merged, sleeves, k))

    df = pd.DataFrame(rows)
    df = df.sort_values("ann_sharpe_net", ascending=False).reset_index(drop=True)
    df.to_csv(OUT_DIR / "ensemble_summary.csv", index=False)

    # ---------------- Console print ----------------
    print("\n=== Per-sleeve summary ===")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    p = pd.DataFrame(per).set_index("strategy")[
        ["days", "ann_return_pct", "ann_vol_pct", "ann_sharpe_gross",
         "ann_sharpe_net", "hit_rate_pct", "worst_day_pct", "best_day_pct"]
    ].round(3)
    print(p.to_string())

    print("\n=== Correlation matrix (all years) ===")
    print(rr.corr().round(2).to_string())

    print("\n=== Top 15 blends by net Sharpe ===")
    show = df.head(15)[["blend", "weight", "ann_return_pct", "ann_vol_pct",
                        "ann_sharpe_gross", "ann_sharpe_net", "worst_day_pct"]]
    print(show.round(3).to_string(index=False))

    print(f"\nOutputs: {OUT_DIR.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

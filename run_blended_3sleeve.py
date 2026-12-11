"""run_blended_3sleeve.py — Coordinated 3-sleeve portfolio analysis.

Loads the daily-return CSVs produced by the sleeve-specific universe runs
(ORB on 10 sym, XSM on 13 sym, IBS on 13 sym) and answers two questions:

1.  Do the sleeves "step on each other's toes"?  i.e. on a given trading
    day, how many *symbols* are simultaneously held by 2 or 3 sleeves?
    A capital-partitioned (1/3 each) blend is mathematically safe — the
    book never exceeds 1.0x leverage — but it does mean the broker sees
    a single net position size on each name, which is fine if the
    sleeves agree on direction.  Mixed signals (e.g. ORB long + XSM
    holding overnight, IBS not holding) require alignment of the
    intraday vs overnight book, not netting.  This is the diagnostic
    we surface here.

2.  How does a coordinated capital-partition blend perform vs each
    sleeve standalone?  We compute equal-weight (1/3 each), inv-vol,
    and a "best-pair" blend.

Inputs (must already exist — run the sleeves first):
    results_orb_10sym/daily_vanilla.csv          ORB / 10 sym / vanilla15
    results_xsm_13sym/daily_xsm_top2_lb40.csv    XSM / 13 sym / top2 lb40
    results_ibs_13sym/daily_ibs_th30.csv         IBS / 13 sym / th30

Output:
    results_blend_3sleeve/
        daily_returns_wide.csv          merged daily returns
        per_sleeve_summary.csv          standalone stats per sleeve
        correlation_matrix.csv          full-sample
        correlation_matrix_<year>.csv   per-year
        blend_summary.csv               equal & inv-vol & top-2 blends
        overlap_diagnostic.csv          per-day name-overlap counts
        overlap_per_symbol.csv          how often each symbol is shared
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results_blend_3sleeve"
TRADING_DAYS_PER_YEAR = 252
RISK_FREE_RATE_ANNUAL = 0.042

SLEEVE_SOURCES: list[tuple[str, Path, list[str]]] = [
    # (label, daily csv, symbol universe for that sleeve)
    ("orb_10",  HERE / "results_orb_10sym" / "daily_vanilla.csv",
     ["XLK", "XLY", "XLB", "XLI", "XLU", "XLP", "XLC", "GLD", "SPY", "QQQ"]),
    ("xsm_13",  HERE / "results_xsm_13sym" / "daily_xsm_top2_lb40.csv",
     ["XLK", "XLV", "XLY", "XLF", "XLI", "XLB", "XLU", "XLP", "XLRE",
      "XLC", "GLD", "SPY", "QQQ"]),
    ("ibs_13",  HERE / "results_ibs_13sym" / "daily_ibs_th30.csv",
     ["XLK", "XLE", "XLV", "XLY", "XLF", "XLI", "XLB", "XLP", "XLRE",
      "XLC", "GLD", "SPY", "QQQ"]),
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _load_sleeve(label: str, path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"missing daily CSV for '{label}': {path}")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["year"] = df["year"].astype(str)
    return df


def _load_all() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Return (merged daily returns, per-sleeve full frames)."""
    merged: pd.DataFrame | None = None
    per_sleeve: dict[str, pd.DataFrame] = {}
    for label, path, _ in SLEEVE_SOURCES:
        df = _load_sleeve(label, path)
        per_sleeve[label] = df
        cut = df[["year", "date", "portfolio_return_pct"]].rename(
            columns={"portfolio_return_pct": label}
        )
        if merged is None:
            merged = cut
        else:
            merged = merged.merge(cut, on=["year", "date"], how="outer")
    assert merged is not None
    merged = merged.sort_values("date").reset_index(drop=True)
    sleeves = [lbl for lbl, _, _ in SLEEVE_SOURCES]
    merged[sleeves] = merged[sleeves].fillna(0.0)
    # backfill year for any all-null row (shouldn't happen but defensive)
    merged["year"] = merged["year"].fillna(method="ffill")
    return merged, per_sleeve


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------
def summarize_series(ret_pct: pd.Series) -> dict:
    ret = pd.to_numeric(ret_pct, errors="coerce").dropna() / 100.0
    if ret.empty:
        return {"days": 0, "total_return_pct": 0.0, "ann_return_pct": 0.0,
                "ann_vol_pct": 0.0, "ann_sharpe_gross": 0.0,
                "ann_sharpe_net": 0.0, "hit_rate_pct": 0.0,
                "best_day_pct": 0.0, "worst_day_pct": 0.0,
                "max_drawdown_pct": 0.0}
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
    eq = (1.0 + ret).cumprod()
    dd = (eq / eq.cummax() - 1.0).min()
    return {
        "days":             int(n_days),
        "total_return_pct": float(total * 100.0),
        "ann_return_pct":   float(ann_ret * 100.0),
        "ann_vol_pct":      float(vol * 100.0),
        "ann_sharpe_gross": float(sharpe_g),
        "ann_sharpe_net":   float(sharpe_n),
        "hit_rate_pct":     float((ret > 0).mean() * 100.0),
        "best_day_pct":     float(ret.max() * 100.0),
        "worst_day_pct":    float(ret.min() * 100.0),
        "max_drawdown_pct": float(dd * 100.0),
    }


# ---------------------------------------------------------------------------
# Blends
# ---------------------------------------------------------------------------
def equal_weight(merged: pd.DataFrame, sleeves: list[str]) -> pd.Series:
    return merged[sleeves].mean(axis=1)


def inv_vol_weights(merged: pd.DataFrame, sleeves: list[str]) -> dict[str, float]:
    vols = {}
    for s in sleeves:
        v = (merged[s] / 100.0).std(ddof=1)
        vols[s] = max(v, 1e-9)
    inv = {s: 1.0 / v for s, v in vols.items()}
    tot = sum(inv.values())
    return {s: inv[s] / tot for s in sleeves}


def weighted_blend(merged: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    return sum(weights[s] * merged[s] for s in weights)


# ---------------------------------------------------------------------------
# Position overlap diagnostic
# ---------------------------------------------------------------------------
def _per_symbol_traded(df: pd.DataFrame) -> pd.DataFrame:
    """Boolean (year, date, SYMBOL) -> True if sleeve had a non-zero per-symbol
    return that day.  Non-zero return is our proxy for 'sleeve held this name'.
    """
    sym_cols = [c for c in df.columns if c.endswith("_ret_pct") and c != "portfolio_return_pct"]
    out = df[["year", "date"] + sym_cols].copy()
    for c in sym_cols:
        out[c] = (pd.to_numeric(out[c], errors="coerce").fillna(0.0) != 0.0)
    out.columns = ["year", "date"] + [c.replace("_ret_pct", "") for c in sym_cols]
    return out


def overlap_diagnostic(per_sleeve: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-day count of names traded by 0/1/2/3 sleeves, plus per-symbol freq."""
    # Build (date, symbol) -> set of sleeves that touched it.
    touched = {}  # (date, symbol) -> set[str]
    sleeve_universes = {lbl: set(uni) for lbl, _, uni in SLEEVE_SOURCES}
    for label, df in per_sleeve.items():
        ts = _per_symbol_traded(df)
        sym_cols = [c for c in ts.columns if c not in ("year", "date")]
        for _, row in ts.iterrows():
            for s in sym_cols:
                if row[s]:
                    touched.setdefault((row["date"], s), set()).add(label)

    # Per-day rollup: count names by overlap level
    per_day: dict[object, dict[str, int]] = {}
    for (d, _sym), sleeves in touched.items():
        rec = per_day.setdefault(d, {"overlap_1": 0, "overlap_2": 0, "overlap_3": 0,
                                     "shared_with_orb": 0, "shared_with_xsm": 0,
                                     "shared_with_ibs": 0})
        if len(sleeves) == 1:
            rec["overlap_1"] += 1
        elif len(sleeves) == 2:
            rec["overlap_2"] += 1
        elif len(sleeves) == 3:
            rec["overlap_3"] += 1
        # which pairings?
        if len(sleeves) >= 2:
            if "orb_10" in sleeves:
                rec["shared_with_orb"] += 1
            if "xsm_13" in sleeves:
                rec["shared_with_xsm"] += 1
            if "ibs_13" in sleeves:
                rec["shared_with_ibs"] += 1

    rows = []
    for d, rec in per_day.items():
        rows.append({"date": d, **rec})
    per_day_df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    # Per-symbol rollup: how often is each symbol shared?
    sym_freq: dict[str, dict[str, int]] = {}
    for (_d, sym), sleeves in touched.items():
        rec = sym_freq.setdefault(sym, {"days_in_orb": 0, "days_in_xsm": 0,
                                        "days_in_ibs": 0,
                                        "days_shared_2x": 0, "days_shared_3x": 0})
        if "orb_10" in sleeves:
            rec["days_in_orb"] += 1
        if "xsm_13" in sleeves:
            rec["days_in_xsm"] += 1
        if "ibs_13" in sleeves:
            rec["days_in_ibs"] += 1
        if len(sleeves) == 2:
            rec["days_shared_2x"] += 1
        if len(sleeves) == 3:
            rec["days_shared_3x"] += 1
    sym_df = pd.DataFrame(sym_freq).T.reset_index().rename(columns={"index": "symbol"})
    sym_df = sym_df.sort_values("days_shared_2x", ascending=False).reset_index(drop=True)
    return per_day_df, sym_df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    merged, per_sleeve = _load_all()
    sleeves = [lbl for lbl, _, _ in SLEEVE_SOURCES]
    print(f"Loaded {len(merged)} day rows across {merged['year'].nunique()} years.")
    merged.to_csv(OUT_DIR / "daily_returns_wide.csv", index=False)

    # ---- per-sleeve standalone summary
    rows = []
    for s in sleeves:
        r = summarize_series(merged[s])
        r["sleeve"] = s
        rows.append(r)
    per_df = pd.DataFrame(rows).set_index("sleeve")
    per_df.to_csv(OUT_DIR / "per_sleeve_summary.csv")

    # ---- correlations
    corr = merged[sleeves].corr().round(3)
    corr.to_csv(OUT_DIR / "correlation_matrix.csv")
    for year, g in merged.groupby("year"):
        if len(g) < 5:
            continue
        g[sleeves].corr().round(3).to_csv(OUT_DIR / f"correlation_matrix_{year}.csv")

    # ---- blends
    blend_rows: list[dict] = []
    # singles
    for s in sleeves:
        r = summarize_series(merged[s])
        blend_rows.append({"blend": s, "weight": "single", **r})

    # all pairs
    for combo in itertools.combinations(sleeves, 2):
        eq = equal_weight(merged, list(combo))
        blend_rows.append({"blend": "+".join(combo), "weight": "equal",
                           **summarize_series(eq)})
        w = inv_vol_weights(merged, list(combo))
        iv = weighted_blend(merged, w)
        blend_rows.append({"blend": "+".join(combo), "weight": "inv_vol",
                           **summarize_series(iv),
                           **{f"w_{k}": round(v, 3) for k, v in w.items()}})

    # all 3
    eq = equal_weight(merged, sleeves)
    blend_rows.append({"blend": "+".join(sleeves), "weight": "equal",
                       **summarize_series(eq)})
    w = inv_vol_weights(merged, sleeves)
    iv = weighted_blend(merged, w)
    blend_rows.append({"blend": "+".join(sleeves), "weight": "inv_vol",
                       **summarize_series(iv),
                       **{f"w_{k}": round(v, 3) for k, v in w.items()}})

    blend_df = pd.DataFrame(blend_rows).sort_values(
        "ann_sharpe_net", ascending=False).reset_index(drop=True)
    blend_df.to_csv(OUT_DIR / "blend_summary.csv", index=False)

    # ---- overlap
    per_day_df, sym_df = overlap_diagnostic(per_sleeve)
    per_day_df.to_csv(OUT_DIR / "overlap_diagnostic.csv", index=False)
    sym_df.to_csv(OUT_DIR / "overlap_per_symbol.csv", index=False)

    # ============== console print ==============
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print("\n=== Per-sleeve summary ===")
    print(per_df[["days", "ann_return_pct", "ann_vol_pct",
                  "ann_sharpe_gross", "ann_sharpe_net",
                  "hit_rate_pct", "worst_day_pct",
                  "max_drawdown_pct"]].round(3).to_string())

    print("\n=== Correlation (full sample) ===")
    print(corr.to_string())

    print("\n=== Blend summary (top 10 by net Sharpe) ===")
    cols = ["blend", "weight", "ann_return_pct", "ann_vol_pct",
            "ann_sharpe_gross", "ann_sharpe_net", "worst_day_pct",
            "max_drawdown_pct"]
    print(blend_df.head(10)[cols].round(3).to_string(index=False))

    print("\n=== Position overlap (per-day rollup, totals) ===")
    if not per_day_df.empty:
        n_days = len(per_day_df)
        print(f"Trading days observed: {n_days}")
        for col in ["overlap_1", "overlap_2", "overlap_3"]:
            v = per_day_df[col].sum()
            mean_per_day = per_day_df[col].mean()
            n_days_pos = (per_day_df[col] > 0).sum()
            print(f"  {col:12s}  total_name-days={int(v):5d}   "
                  f"avg_per_day={mean_per_day:.2f}   "
                  f"days_with_>0={n_days_pos}")

    print("\n=== Top symbols by 2-sleeve overlap ===")
    print(sym_df.head(14).to_string(index=False))

    print(f"\nOutputs: {OUT_DIR.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

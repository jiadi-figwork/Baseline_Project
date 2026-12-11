"""run_correlation_analysis.py — Scanner ↔ ORB correlation + ensemble study.

Re-runs the scanner cutoff90 config day-by-day on 2025 and 2026, loads the
already-cached ORB vanilla15 per-day returns, aligns them on date, and
reports:

  * Pearson correlation of daily returns (by year + combined)
  * Year-by-year and combined stats for each sleeve alone and for a 50/50
    equal-weight ensemble
  * A coarse grid of mix weights (e.g. 25/75 .. 75/25) so we can see how
    the combined curve changes with weighting

The point is to answer: are ORB and the tuned scanner complementary (low ρ
→ combine them), redundant (high ρ → pick one), or offsetting (negative ρ,
which usually means we've inadvertently built a market-timing overlay).

Usage
-----
    python3 run_correlation_analysis.py
    python3 run_correlation_analysis.py --orb-variant vanilla15
"""

from __future__ import annotations

import argparse
import copy
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from quantbot.config import load_config  # noqa: E402
from run_ytd_universe_scanner import (  # noqa: E402
    _find_csv,
    _load_symbol_data,
    _run_one_day,
    RECOMMENDED_UNIVERSE,
)

import contextlib
import io


@contextlib.contextmanager
def _silence():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield


DATA_DIRS = {
    "2025": Path("data/market_data_2025"),
    "2026": Path("data/market_data_2026_ytd"),
}

# The winning combined-years config from the v3 sweep.
CUTOFF90_OVERRIDES = {
    "stop_loss_pct": 0.0,
    "trend_slope_window_bars": 120,
    "trend_slope_min": 0.0,
    "min_score_threshold": 0.002,
    "vol_regime_window_bars": 30,
    "vol_regime_max_pct": 0.0008,
    "entry_cutoff_bars": 90,
}


def _scanner_daily_returns(
    year: str,
    data_dir: Path,
    symbols: list[str],
    base_cfg: dict,
) -> pd.DataFrame:
    """Run the scanner (with cutoff90 overrides) per-day; return [date, ret_pct]."""
    cfg = copy.deepcopy(base_cfg)
    cfg["strategy"].update(CUTOFF90_OVERRIDES)
    strat = cfg["strategy"]

    symbol_data: dict[str, pd.DataFrame] = {}
    for s in symbols:
        try:
            path = _find_csv(data_dir, s)
        except FileNotFoundError:
            continue
        symbol_data[s] = _load_symbol_data(path)
    if not symbol_data:
        return pd.DataFrame(columns=["date", "ret_pct"])

    scan_interval = int(strat.get("scan_interval_bars", 10))
    min_score = float(strat.get("min_score_threshold", 0.0))
    open_buffer_bars = int(strat.get("open_buffer_bars", 30))
    min_hold_bars = int(strat.get("min_hold_bars", 15))
    allow_mid_position_switch = bool(strat.get("allow_mid_position_switch", False))
    entry_cutoff_bars = int(strat.get("entry_cutoff_bars", 0))
    profit_giveback_pct = float(strat.get("profit_giveback_pct", 0.0))
    giveback_min_hold_bars = int(strat.get("giveback_min_hold_bars", 0))
    score_column = str(strat.get("score_column", "ma_gap_cumsum"))
    atr_stop_mult = float(strat.get("atr_stop_mult", 0.0))
    daily_stop_pct = float(strat.get("daily_loss_stop_pct", 0.0))
    max_consecutive_losses = int(strat.get("max_consecutive_losses", 0))
    max_per_symbol_losses = int(strat.get("per_symbol_loss_block_count", 0))

    all_dates = sorted({d for df in symbol_data.values() for d in df.index.normalize().unique()})
    rows: list[dict] = []
    for trade_date in all_dates:
        day_cfg = copy.deepcopy(cfg)
        dl = trade_date.strftime("%Y-%m-%d")
        day_cfg["backtest"]["start"] = f"{dl}T09:30:00"
        day_cfg["backtest"]["end"] = f"{dl}T16:00:00"
        try:
            with _silence():
                day_res = _run_one_day(
                    trade_date=trade_date,
                    symbol_data=symbol_data,
                    cfg=day_cfg,
                    scan_interval=scan_interval,
                    min_score=min_score,
                    open_buffer_bars=open_buffer_bars,
                    min_hold_bars=min_hold_bars,
                    allow_mid_position_switch=allow_mid_position_switch,
                    entry_cutoff_bars=entry_cutoff_bars,
                    profit_giveback_pct=profit_giveback_pct,
                    giveback_min_hold_bars=giveback_min_hold_bars,
                    daily_stop_pct=daily_stop_pct,
                    max_consecutive_losses=max_consecutive_losses,
                    max_per_symbol_losses=max_per_symbol_losses,
                    score_column=score_column,
                    atr_stop_mult=atr_stop_mult,
                    out_dir=None,
                )
        except Exception as exc:  # noqa: BLE001
            print(f"  [{year} {dl}] ERROR: {exc}")
            continue
        if day_res is None:
            continue
        ret = float(day_res.summary.get("total_return_pct", 0.0))
        rows.append({"year": year, "date": dl, "scanner_ret_pct": ret})

    return pd.DataFrame(rows)


def _compound(series: pd.Series) -> float:
    eq = 1.0
    for r in series:
        eq *= 1.0 + float(r) / 100.0
    return (eq - 1.0) * 100.0


@dataclass
class SleeveStats:
    label: str
    year: str
    days: int
    compound_pct: float
    avg_daily_pct: float
    stdev_daily_pct: float
    worst_day_pct: float
    best_day_pct: float
    win_days: int
    loss_days: int
    sharpe_annualized: float  # √252 * mean/stdev of daily pct

    def pretty(self) -> str:
        return (f"{self.label:<22s} {self.year:<9s}  days={self.days:>3d}  "
                f"compound={self.compound_pct:+6.2f}%  "
                f"avg={self.avg_daily_pct:+.3f}%  std={self.stdev_daily_pct:.3f}%  "
                f"sharpe={self.sharpe_annualized:+.2f}  "
                f"worst={self.worst_day_pct:+.2f}%  "
                f"win/loss={self.win_days}/{self.loss_days}")


def _sleeve_stats(label: str, year: str, returns: pd.Series) -> SleeveStats:
    if returns.empty:
        return SleeveStats(label, year, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    mean = float(returns.mean())
    std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    sharpe = (mean / std) * (252 ** 0.5) if std > 0 else 0.0
    return SleeveStats(
        label=label, year=year, days=len(returns),
        compound_pct=_compound(returns),
        avg_daily_pct=mean, stdev_daily_pct=std,
        worst_day_pct=float(returns.min()), best_day_pct=float(returns.max()),
        win_days=int((returns > 0).sum()), loss_days=int((returns < 0).sum()),
        sharpe_annualized=sharpe,
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--symbols", nargs="+", default=RECOMMENDED_UNIVERSE)
    p.add_argument("--orb-variant", default="vanilla15",
                   help="Which ORB variant's daily CSV to compare against "
                        "(looks for results_orb/daily_<variant>.csv)")
    p.add_argument("--out", default="results_correlation")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    base_cfg = load_config(args.config)

    # 1. Scanner daily returns, per year
    print("Running scanner (cutoff90) per-day on 2025 + 2026 …")
    scanner_frames = []
    for year, dd in DATA_DIRS.items():
        print(f"  [{year}] ...")
        df = _scanner_daily_returns(year, dd, args.symbols, base_cfg)
        print(f"  [{year}] {len(df)} trading days")
        scanner_frames.append(df)
    scanner_df = pd.concat(scanner_frames, ignore_index=True)
    scanner_df.to_csv(out_root / "scanner_daily_returns.csv", index=False)

    # 2. Load ORB daily returns
    orb_path = Path("results_orb") / f"daily_{args.orb_variant}.csv"
    if not orb_path.exists():
        print(f"ERROR: {orb_path} not found. Run `python3 run_orb_backtest.py` first.")
        return 2
    orb_df = pd.read_csv(orb_path)
    orb_df = orb_df[["year", "date", "portfolio_return_pct"]].rename(
        columns={"portfolio_return_pct": "orb_ret_pct"}
    )
    # ORB CSV stores year as int; scanner_df has it as str — coerce both to str.
    orb_df["year"] = orb_df["year"].astype(str)
    scanner_df["year"] = scanner_df["year"].astype(str)

    # 3. Merge by (year, date) — inner join to keep only overlap
    merged = scanner_df.merge(orb_df, on=["year", "date"], how="inner")
    merged.to_csv(out_root / "merged_daily_returns.csv", index=False)
    print(f"\nMerged daily returns: {len(merged)} rows "
          f"(2025={sum(merged['year']=='2025')}, 2026={sum(merged['year']=='2026')})")

    # 4. Correlation by year + combined
    print("\n" + "=" * 76)
    print(" Pearson correlation of daily returns")
    print("=" * 76)
    for year, sub in list(merged.groupby("year")) + [("combined", merged)]:
        if len(sub) < 3:
            continue
        r = float(sub["scanner_ret_pct"].corr(sub["orb_ret_pct"]))
        print(f"  {year:<10s}  ρ = {r:+.3f}   (n={len(sub)} days)")

    # 5. Per-sleeve year/combined stats
    print("\n" + "=" * 76)
    print(" Per-sleeve stats")
    print("=" * 76)
    for year, sub in list(merged.groupby("year")) + [("combined", merged)]:
        s = _sleeve_stats("scanner_cutoff90", year, sub["scanner_ret_pct"])
        o = _sleeve_stats("orb_vanilla15",    year, sub["orb_ret_pct"])
        print(" ", s.pretty())
        print(" ", o.pretty())
        print()

    # 6. Ensemble sweeps: daily-return weighted blend, rebalanced daily.
    print("=" * 76)
    print(" Ensemble (scanner * w  +  ORB * (1-w)) — rebalanced daily")
    print("=" * 76)
    weights = [0.0, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 1.0]
    rows = []
    for w in weights:
        blend = w * merged["scanner_ret_pct"] + (1.0 - w) * merged["orb_ret_pct"]
        merged[f"blend_w{int(w*100):03d}"] = blend
        s_all = _sleeve_stats(f"blend_w{w:.2f}", "combined", blend)
        # per-year cuts
        cy: dict[str, SleeveStats] = {}
        for y, sub in merged.groupby("year"):
            bld = w * sub["scanner_ret_pct"] + (1.0 - w) * sub["orb_ret_pct"]
            cy[y] = _sleeve_stats(f"blend_w{w:.2f}", y, bld)
        worst_year = min(cy[y].compound_pct for y in cy)
        best_year = max(cy[y].compound_pct for y in cy)
        print(f"  w_scanner={w:.2f}  combined={s_all.compound_pct:+6.2f}%  "
              f"worst_yr={worst_year:+6.2f}%  best_yr={best_year:+6.2f}%  "
              f"sharpe={s_all.sharpe_annualized:+.2f}  "
              f"worst_day={s_all.worst_day_pct:+.2f}%  "
              f"std={s_all.stdev_daily_pct:.3f}%")
        rows.append({
            "w_scanner": w,
            "combined_compound_pct": s_all.compound_pct,
            "worst_year_pct": worst_year,
            "best_year_pct": best_year,
            "sharpe_annualized": s_all.sharpe_annualized,
            "stdev_daily_pct": s_all.stdev_daily_pct,
            "worst_day_pct": s_all.worst_day_pct,
            "avg_daily_pct": s_all.avg_daily_pct,
            "2025_compound_pct": cy.get("2025").compound_pct if "2025" in cy else None,
            "2026_compound_pct": cy.get("2026").compound_pct if "2026" in cy else None,
        })
    pd.DataFrame(rows).to_csv(out_root / "ensemble_weights.csv", index=False)
    merged.to_csv(out_root / "merged_with_blends.csv", index=False)
    print(f"\nArtifacts written to {out_root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

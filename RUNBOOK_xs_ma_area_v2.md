# Runbook — XS MA-area v2

Standalone CLI scripts.  No `config.yaml` interaction — everything is either
a CLI flag or a top-of-file constant.

## 1. Prerequisites

You need 1-minute bar CSVs sitting under `data/`, one folder per year:

```
Baseline_Project/
  data/
    market_data_2023/
    market_data_2024/
    market_data_2025/
    market_data_2026_ytd/      ← YTD-only folder
```

Year-folder mapping is hard-coded in `run_dynamic_intraday.py`:

```python
DATA_DIRS = {
    "2023": Path("data/market_data_2023"),
    "2024": Path("data/market_data_2024"),
    "2025": Path("data/market_data_2025"),
    "2026": Path("data/market_data_2026_ytd"),
}
```

If you're refreshing 2026 YTD data, repopulate `data/market_data_2026_ytd/`
before the run.  `pull_history_minute_bars.py` is the puller for this layout.

Python deps: `pandas`, `numpy`, `matplotlib`.  The scripts use `Agg` backend
so no display is needed.

## 2. Run the full sweep (12 variants)

From the project root:

```bash
cd ~/path/to/Baseline_Project

python3 run_xs_ma_area_v2.py \
    --years 2025 2026 \
    --ma-pairs 5,20 9,21 10,30 \
    --idx-thresholds 0.10 0.20 \
    --area-thresholds 2.0 5.0 \
    --out-dir results/results_xs_ma_area_v2
```

Wall time on the cloud sandbox: ~19 minutes for 50 symbols × 2 years × 12
variants.  Locally on a mid-range laptop expect 8–15 min.

If you want to background it and keep the log:

```bash
nohup python3 -u run_xs_ma_area_v2.py \
    --years 2025 2026 \
    --ma-pairs 5,20 9,21 10,30 \
    --idx-thresholds 0.10 0.20 \
    --area-thresholds 2.0 5.0 \
    --out-dir results/results_xs_ma_area_v2 \
    > results/results_xs_ma_area_v2/sweep.log 2>&1 &

tail -f results/results_xs_ma_area_v2/sweep.log
```

## 3. Generate the report (overall + symbol viz + best/worst day charts)

```bash
python3 compare_xs_ma_area_v2.py \
    --in-dir results/results_xs_ma_area_v2 \
    --n-best 5 --n-worst 5
```

Outputs land back in the same `--in-dir`:

```
results/results_xs_ma_area_v2/
  summary.csv               (raw runner output, per-variant per-year)
  oos_table.csv             (per-variant 2025/2026/ALL with sharpe + DD)
  symbol_summary.csv        (per-(variant, symbol) trades + contribution)
  report.png                (4-panel: equity, bars, exit-mix, scatter)
  symbol_summary.png        (heatmap × variants + mean bar)
  signal_charts/
    xs_ma9x21_idx10_area50/
      best_01_2025-04-09.png
      best_02_2025-06-10.png
      ...
      worst_01_2025-08-05.png
      ...
```

## 4. Setting variants

### 4a. Sweep dimensions — CLI flags

| Flag                | Purpose                              | Default                  |
|---------------------|--------------------------------------|--------------------------|
| `--years`           | Which year folders to process        | `2025 2026`              |
| `--ma-pairs`        | EMA fast,slow pairs (cartesian sweep) | `5,20 9,21 10,30`       |
| `--idx-thresholds`  | min `(ema_fast-ema_slow)/close*100` (%) | `0.10 0.20`            |
| `--area-thresholds` | min cumulative area since cross (%·bars) | `2.0 5.0`             |
| `--symbols`         | Override the universe                | None (uses `STOCKS_50_BY_ADV`) |
| `--commission-pct`  | Per-side friction                    | `0.00005`                |
| `--out-dir`         | Where to write outputs               | `results/results_xs_ma_area_v2` |

The sweep runs **the cartesian product of `ma-pairs × idx-thresholds × area-thresholds`**.
With the defaults that's 3 × 2 × 2 = 12 variants.

### 4b. Single-variant runs (faster iteration)

Just pass one value per axis:

```bash
# Run only the best-finishing variant (ma 9x21, idx>0.10, area>5.0)
python3 run_xs_ma_area_v2.py \
    --years 2025 2026 \
    --ma-pairs 9,21 \
    --idx-thresholds 0.10 \
    --area-thresholds 5.0 \
    --out-dir results/single_best
```

### 4c. Smaller universe (very fast iteration)

```bash
python3 run_xs_ma_area_v2.py \
    --symbols AAPL MSFT NVDA AMD INTC \
    --years 2026 \
    --ma-pairs 9,21 \
    --idx-thresholds 0.10 \
    --area-thresholds 5.0 \
    --out-dir results/_smoke
```

### 4d. Constants you have to edit in code

These are at the top of `run_xs_ma_area_v2.py` (around lines 78–84):

```python
ALLOCATION_FRACTION  = 0.5    # 50% of remaining cash per new entry
K_MAX                = 3      # max simultaneous positions
HARD_STOP_PCT        = 0.5    # exit if close < entry * (1 - 0.5%)
TRAIL_ACTIVATION_PCT = 0.3    # give-back trail only after high >= entry*(1+0.3%)
```

Change them in the source file if you want to tune them.  They're not CLI
flags because they're invariants of the strategy design, not sweep axes.

### 4e. The universe list

The 50-symbol universe is hard-coded in `run_dynamic_intraday.py`
(`STOCKS_50_BY_ADV` constant, ~line 71).  To change it permanently edit that
list; to override for a single run pass `--symbols A B C ...`.

## 5. Where config.yaml fits in

`config.yaml` is the legacy config used by:

- `run_backtest.py`        (single-stock Alpaca-style backtest)
- `run_scanner_backtest.py` (cross-sectional scanner with ma_gap_cumsum)
- `run_paper_trader.py`    (paper trading harness)

It is **not** read by any of the XS sleeves
(`run_xsm_backtest.py`, `run_xs_ma_cross.py`, `run_xs_ma_area.py`,
`run_xs_ma_area_v2.py`, `run_xs_donchian.py`, `run_orb_backtest.py`,
`run_dynamic_intraday.py`).  Those are all CLI-driven.

So you can leave `config.yaml` alone — none of the v2 work depends on it.

## 6. Quick re-run for v3 directions

If you want to test the v3 ideas from `SYNTHESIS.md`:

```bash
# (a) Asymmetric stops — edit HARD_STOP_PCT to 0.3 in the source first, then
python3 run_xs_ma_area_v2.py \
    --ma-pairs 9,21 --idx-thresholds 0.10 --area-thresholds 5.0 \
    --years 2025 2026 --out-dir results/v3_tighter_stop

# (b) Drop persistent bleeders — pass an explicit universe minus them
python3 run_xs_ma_area_v2.py \
    --symbols NVDA TSLA AAPL MSFT AMZN META GOOGL AVGO AMD NFLX TSM INTC \
              MU QCOM ADBE CRM ORCL CSCO PLTR COIN JPM BAC WFC C GS MS V \
              BLK LLY UNH JNJ ABBV WMT COST HD MCD NKE SBUX DIS XOM CVX \
              COP BA CAT UBER F T VZ \
    --ma-pairs 9,21 --idx-thresholds 0.10 --area-thresholds 5.0 \
    --years 2025 2026 --out-dir results/v3_clean_universe
# (above drops PFE, MRK, BMY, MO, WBA from the 50)

# (c) Time-of-day window — would need a code change to add an
#     entry_cutoff_minute parameter; not currently a flag.
```

## 7. Prior version (v1) is preserved

`run_xs_ma_area.py` and `compare_xs_ma_area.py` are still in place, with
output dir `results/results_xs_ma_area/`.  Don't accidentally point v2's
`--out-dir` at v1's folder — they share label naming for `9,21` so you'd
overwrite v1 trade files.

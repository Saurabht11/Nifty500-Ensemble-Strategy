# Stock Analysis Train/Test

Standalone Nifty 500 stock-analysis workspace for downloading Yahoo Finance OHLCV data, building ensemble trading signals, running portfolio backtests, and reviewing recommendations locally.

## Main Files

- `ensemble_pipeline.py` - primary runnable pipeline. This is the safest entry point for backtests and recommendation generation.
- `fetch_nifty500_price_volume.py` - downloads per-symbol Yahoo Finance data into `stock_data/`.
- `backtest_runner.py` - threshold-aware backtest helper used by the CLI optimizer and ad hoc parameter testing.
- `optimize_thresholds.py` - CLI grid search for entry and exit thresholds.
- `feature_selection_report.py` - writes feature-calibration plots and summary files from a pipeline run.
- `Nifty500_data_financial.csv` - current universe plus embedded lagged quarterly and annual fundamental fields.
- `stock_data/` - per-symbol OHLCV files named `{NSE_CODE}_data.csv`.
- `ensemble_results/` - generated signals, trades, metrics, portfolio history, and latest recommendation files.
- `*.ipynb` - exploratory notebooks and older strategy experiments. Treat the Python pipeline as canonical unless a notebook has been explicitly updated.

## Setup

```bash
python3 -m pip install -r requirements.txt
```

## Common Commands

Run a small smoke-test backtest:

```bash
python3 ensemble_pipeline.py --mode sample --symbols RELIANCE,TCS,INFY
```

Run the full universe and write recommendations:

```bash
python3 ensemble_pipeline.py --mode recommend
```

The current default research setup uses a 30-day minimum holding period with a 3-year lookback. The technical model trains on the 1 year immediately before the test window, evaluates on the latest 1 year, and keeps the remaining history only as feature warmup for long-window indicators such as `MA200`.

Download or refresh price data:

```bash
python3 fetch_nifty500_price_volume.py --years 10 --overwrite
```

Run regression tests:

```bash
python3 -m unittest discover -s tests
```

Generate feature-selection plots after a run:

```bash
python3 feature_selection_report.py --summary ensemble_results/full_symbol_summary.csv
```

## Pipeline Summary

The ensemble combines four signal families:

- Technical LASSO model using lagged return, volatility, moving-average, and volume features.
- Fundamental percentile score built from lag-aware quality, growth, and leverage factors reconstructed from the embedded quarterly and annual history in `Nifty500_data_financial.csv`.
- MA50 plus Vol20 breakout confirmation.
- MA200 trend filter.

Signals are generated from end-of-day information and executed on the next available trading date in the portfolio simulator. The simulator includes transaction costs and configurable one-way slippage through `--slippage-bps`:

```bash
python3 ensemble_pipeline.py --mode sample --slippage-bps 10
```

## Outputs

For `sample` mode, output files use the `sample_` prefix. For `full` and `recommend`, output files use the `full_` prefix.

- `{prefix}_signals.csv`
- `{prefix}_symbol_summary.csv`
- `{prefix}_portfolio_history.csv`
- `{prefix}_trades.csv`
- `{prefix}_metrics.csv`
- `latest_open_positions.csv`
- `latest_buy_candidates.csv`
- `latest_sell_or_avoid.csv`
- `latest_recommendations.csv`

Metrics include strategy returns and equal-weight buy-and-hold benchmark fields:

- `benchmark_total_return`
- `benchmark_annualized_return`
- `benchmark_volatility`
- `benchmark_sharpe`
- `benchmark_max_drawdown`
- `alpha_vs_benchmark`

## Important Caveats

The current fundamental model now uses `Result Announced Date` together with embedded `1Qtr ago` and `1Yr Ago` style fields to approximate a historical as-of fundamentals process. This materially reduces leakage versus a single latest snapshot, but it is still not a fully production-grade point-in-time fundamentals database because it does not include a complete filing-history table with explicit publication timestamps for every metric.

Most notebooks are retained for auditability and exploration. The canonical implementation is `ensemble_pipeline.py`, which contains the leakage fixes, standardized scaling, LASSO cross-validation, next-day execution, slippage, and benchmark reporting.

This workspace is intentionally focused on local research and backtesting. Deployment-specific infrastructure has been removed so the runnable surface stays centered on the pipeline, optimizer, and tests.

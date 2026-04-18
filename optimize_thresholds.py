#!/usr/bin/env python3
"""
Threshold Optimizer - Find optimal entry/exit thresholds using grid search
"""

import argparse
import pandas as pd
from pathlib import Path
from backtest_runner import BacktestRunner
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Run threshold optimization."""
    
    parser = argparse.ArgumentParser(description="Optimize trading thresholds")
    parser.add_argument(
        "--entry-thresholds",
        type=float,
        nargs="+",
        default=[0.5, 1.0],
        help="Entry thresholds to test. Because ensemble signals are discrete, 0.5 and 1.0 are the meaningful entry cutoffs."
    )
    parser.add_argument(
        "--exit-thresholds",
        type=float,
        nargs="+",
        default=[-1.0, -0.5],
        help="Exit thresholds to test. Because ensemble signals are discrete, -1.0 and -0.5 are the meaningful exit cutoffs."
    )
    parser.add_argument(
        "--symbols-limit",
        type=int,
        default=500,
        help="Number of symbols to use (1-500, lower for faster testing)"
    )
    parser.add_argument(
        "--holding-days",
        type=int,
        default=30,
        help="Minimum holding period in days"
    )
    parser.add_argument(
        "--mode",
        choices=["sample", "full"],
        default="full",
        help="Universe size to use during threshold tuning"
    )
    parser.add_argument(
        "--train-years",
        type=float,
        default=1.0,
        help="Training period in years before the test window. Default: 1.0"
    )
    parser.add_argument(
        "--years",
        type=int,
        default=3,
        help="Total years of price history to use. Default: 3"
    )
    parser.add_argument(
        "--test-years",
        type=float,
        default=1.0,
        help="Years reserved for the test period. Default: 1.0"
    )
    parser.add_argument(
        "--optimize-for",
        choices=["sharpe", "return", "drawdown", "winrate"],
        default="sharpe",
        help="Metric to optimize for"
    )
    parser.add_argument(
        "--output",
        default="grid_search_results.csv",
        help="Output CSV filename"
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("THRESHOLD OPTIMIZER - Grid Search")
    print("="*70)
    print(f"Entry Thresholds:  {args.entry_thresholds}")
    print(f"Exit Thresholds:   {args.exit_thresholds}")
    print(f"Symbols to Test:   {args.symbols_limit}")
    print(f"Mode:              {args.mode}")
    print(f"Holding Days:      {args.holding_days}")
    print(f"Train / Test:      {args.train_years}y / {args.test_years}y")
    print(f"Total Lookback:    {args.years}y")
    print(f"Optimize For:      {args.optimize_for}")
    print("="*70 + "\n")
    
    # Run grid search
    runner = BacktestRunner()
    results_df = runner.compare_thresholds(
        entry_thresholds=args.entry_thresholds,
        exit_thresholds=args.exit_thresholds,
        symbols_limit=args.symbols_limit,
        holding_days=args.holding_days,
        mode=args.mode,
        train_years=args.train_years,
        years=args.years,
        test_years=args.test_years,
    )
    
    if results_df.empty:
        logger.error("No results from grid search")
        return 1
    
    # Save results
    results_df.to_csv(args.output, index=False)
    logger.info(f"Results saved to {args.output}")
    
    # Display results
    print("\n" + "="*70)
    print("GRID SEARCH RESULTS")
    print("="*70)
    print(results_df.to_string(index=False))
    print("="*70 + "\n")
    
    # Find best
    if args.optimize_for == "sharpe":
        best_idx = results_df["sharpe_ratio"].idxmax()
        best_metric = "Sharpe Ratio"
    elif args.optimize_for == "return":
        best_idx = results_df["total_return"].idxmax()
        best_metric = "Total Return"
    elif args.optimize_for == "drawdown":
        best_idx = results_df["max_drawdown"].idxmax()  # Least negative
        best_metric = "Max Drawdown (least negative)"
    else:  # winrate
        best_idx = results_df["win_rate"].idxmax()
        best_metric = "Win Rate"
    
    best = results_df.loc[best_idx]
    
    print("✅ BEST CONFIGURATION")
    print("="*70)
    print(f"Optimize For:       {best_metric}")
    print(f"Entry Threshold:    {best['entry_threshold']:.2f}")
    print(f"Exit Threshold:     {best['exit_threshold']:.2f}")
    print("-"*70)
    print(f"Total Return:       {best['total_return']:.2%}")
    print(f"Annualized Return:  {best['annualized_return']:.2%}")
    print(f"Sharpe Ratio:       {best['sharpe_ratio']:.4f}")
    print(f"Max Drawdown:       {best['max_drawdown']:.2%}")
    print(f"Win Rate:           {best['win_rate']:.2%}")
    print(f"Trades:             {int(best['trades'])}")
    print(f"Alpha:              {best['alpha']:.2%}")
    print("="*70)
    
    print("\nSuggested next run:")
    print(
        f"   --entry-threshold {best['entry_threshold']:.2f} --exit-threshold {best['exit_threshold']:.2f} "
        f"--min-holding-days {args.holding_days} --train-years {args.train_years} --years {args.years} --test-years {args.test_years}"
    )
    print()
    
    return 0


if __name__ == "__main__":
    exit(main())

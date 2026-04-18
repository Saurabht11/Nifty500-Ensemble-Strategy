"""
Backtest Runner - Execute backtests with custom parameters
Reusable helper for threshold optimization and parameter testing
"""

import logging
import time
from typing import Any, Dict, Tuple

import pandas as pd

from ensemble_pipeline import (
    BacktestConfig,
    load_financial_data,
    select_symbols,
    FundamentalSignal,
    build_all_signals,
    simulate_portfolio,
    validate_config,
)
from src.core.exceptions import DataLoadError, ModelTrainingError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BacktestRunner:
    """Execute backtests with custom parameters."""
    
    def __init__(self):
        """Initialize backtest runner."""
        self.results_cache = {}
        
    def run_backtest_with_thresholds(
        self,
        entry_threshold: float = 0.5,
            exit_threshold: float = -1.0,
        holding_days: int = 30,
        symbols_limit: int = 500,
        mode: str = "full",
        train_years: float = 1.0,
        years: int = 3,
        test_years: float = 1.0,
    ) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Run full backtest with custom thresholds.
        
        Args:
            entry_threshold: BUY signal threshold (0.0-1.0)
            exit_threshold: SELL signal threshold (-1.0 to 0.0)
            holding_days: Days to hold positions
            symbols_limit: Number of symbols to test (1-500)
            mode: "sample" or "full"
            train_years: Years of training data immediately before the test window
            years: Total years of price history to use
            test_years: Years reserved for the test period
        
        Returns:
            (metrics_dict, signals_df, trades_df, portfolio_history_df)
        """
        
        try:
            logger.info(f"Starting backtest: entry={entry_threshold:.2f}, exit={exit_threshold:.2f}, holding={holding_days}")
            started_at = time.perf_counter()
            
            # Build config with custom parameters
            config = BacktestConfig(
                entry_threshold=entry_threshold,
                exit_threshold=exit_threshold,
                min_holding_days=holding_days,
                train_years=train_years,
                years=years,
                test_years=test_years,
            )
            validate_config(config)
            
            # Load financial data
            logger.info("Loading financial data...")
            financial_df = load_financial_data(config)
            
            # Select symbols
            logger.info(f"Selecting up to {symbols_limit} symbols...")
            selected_symbols = select_symbols(
                financial_df, 
                config, 
                mode="full", 
                symbols_arg=None, 
                limit=symbols_limit
            )
            
            if not selected_symbols:
                raise DataLoadError("No symbols selected for backtest")
            
            # Initialize fundamental model
            logger.info("Initializing fundamental model...")
            fundamental_model = FundamentalSignal(financial_df, config.symbol_column)
            
            # Build all signals
            logger.info("Building signals...")
            signals, symbol_summary = build_all_signals(selected_symbols, fundamental_model, config)
            
            if signals.empty:
                raise ModelTrainingError("No signals generated")
            
            # Simulate portfolio
            logger.info("Running portfolio simulation...")
            history, trades, metrics = simulate_portfolio(signals, config)
            metrics["elapsed_seconds"] = time.perf_counter() - started_at
            metrics["symbols_tested"] = len(selected_symbols)
            
            logger.info(f"Backtest complete: Return={metrics.get('total_return', 0):.4f}, "
                       f"Sharpe={metrics.get('sharpe', 0):.4f}")
            
            return metrics, signals, trades, history
            
        except Exception as e:
            logger.error(f"Backtest failed: {e}")
            raise
    
    def compare_thresholds(
        self,
        entry_thresholds: list = None,
        exit_thresholds: list = None,
        symbols_limit: int = 50,
        holding_days: int = 30,
        mode: str = "full",
        train_years: float = 1.0,
        years: int = 3,
        test_years: float = 1.0,
    ) -> pd.DataFrame:
        """
        Compare multiple threshold combinations.
        
        Args:
            entry_thresholds: List of entry thresholds to test
            exit_thresholds: List of exit thresholds to test
            symbols_limit: Number of symbols (use smaller for speed)
            holding_days: Days to hold positions
            mode: sample or full backtest
            train_years: Years of training data immediately before the test window
            years: Total years of price history to use
            test_years: Years reserved for the test period
        
        Returns:
            DataFrame with results for each combination
        """
        
        if entry_thresholds is None:
            entry_thresholds = [0.5, 1.0]
        if exit_thresholds is None:
            exit_thresholds = [-1.0, -0.5]
        
        results = []
        
        logger.info(f"Running grid search: {len(entry_thresholds)}x{len(exit_thresholds)} combinations")
        
        for entry in entry_thresholds:
            for exit_val in exit_thresholds:
                try:
                    metrics, _, _, _ = self.run_backtest_with_thresholds(
                        entry_threshold=entry,
                        exit_threshold=exit_val,
                        holding_days=holding_days,
                        symbols_limit=symbols_limit,
                        mode=mode,
                        train_years=train_years,
                        years=years,
                        test_years=test_years,
                    )
                    
                    results.append({
                        "entry_threshold": entry,
                        "exit_threshold": exit_val,
                        "total_return": metrics.get("total_return", 0),
                        "annualized_return": metrics.get("annualized_return", 0),
                        "sharpe_ratio": metrics.get("sharpe", 0),
                        "max_drawdown": metrics.get("max_drawdown", 0),
                        "win_rate": metrics.get("win_rate", 0),
                        "trades": metrics.get("trades", 0),
                        "alpha": metrics.get("alpha_vs_benchmark", 0),
                    })
                    
                    logger.info(f"  entry={entry:.2f}, exit={exit_val:.2f}: "
                               f"Return={metrics.get('total_return', 0):.4f}, "
                               f"Sharpe={metrics.get('sharpe', 0):.4f}")
                    
                except Exception as e:
                    logger.warning(f"Failed for entry={entry:.2f}, exit={exit_val:.2f}: {e}")
                    continue
        
        results_df = pd.DataFrame(results)
        
        if not results_df.empty:
            # Find best by Sharpe ratio
            best_idx = results_df["sharpe_ratio"].idxmax()
            logger.info(f"Best combination: entry={results_df.loc[best_idx, 'entry_threshold']:.2f}, "
                       f"exit={results_df.loc[best_idx, 'exit_threshold']:.2f}")
        
        return results_df


def run_backtest_simple(
    entry_threshold: float = 0.5,
    exit_threshold: float = -1.0,
    holding_days: int = 30,
) -> Dict[str, Any]:
    """
    Simple backtest execution function for scripted use.
    
    Args:
        entry_threshold: BUY signal threshold
        exit_threshold: SELL signal threshold
        holding_days: Days to hold positions
    
    Returns:
        Dictionary with backtest results
    """
    
    runner = BacktestRunner()
    
    try:
        metrics, signals, trades, history = runner.run_backtest_with_thresholds(
            entry_threshold=entry_threshold,
            exit_threshold=exit_threshold,
            holding_days=holding_days,
            symbols_limit=500,  # Full backtest
            mode="full"
        )
        
        return {
            "success": True,
            "metrics": metrics,
            "signals": signals,
            "trades": trades,
            "history": history,
            "message": f"Backtest complete: Return={metrics.get('total_return', 0):.2%}",
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "message": f"Backtest failed: {e}",
        }


if __name__ == "__main__":
    # Example usage
    print("\n" + "="*60)
    print("BACKTEST RUNNER - Grid Search Example")
    print("="*60 + "\n")
    
    runner = BacktestRunner()
    
    # Run grid search on sample of 50 symbols for speed
    results_df = runner.compare_thresholds(
        entry_thresholds=[0.5, 1.0],
        exit_thresholds=[-1.0, -0.5],
        symbols_limit=50,  # Use smaller sample for testing
    )
    
    print("\n" + "="*60)
    print("GRID SEARCH RESULTS")
    print("="*60)
    print(results_df.to_string(index=False))
    
    # Save results
    results_df.to_csv("grid_search_results.csv", index=False)
    print(f"\nResults saved to grid_search_results.csv")
    
    # Show best
    if not results_df.empty:
        best = results_df.loc[results_df["sharpe_ratio"].idxmax()]
        print(f"\n✅ BEST RESULT:")
        print(f"   Entry Threshold: {best['entry_threshold']:.2f}")
        print(f"   Exit Threshold: {best['exit_threshold']:.2f}")
        print(f"   Sharpe Ratio: {best['sharpe_ratio']:.4f}")
        print(f"   Total Return: {best['total_return']:.2%}")
        print(f"   Max Drawdown: {best['max_drawdown']:.2%}")

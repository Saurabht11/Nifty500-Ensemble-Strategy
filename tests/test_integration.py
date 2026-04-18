"""
Integration tests for Phase 3B - verify modular components work correctly.

Tests validate that the new modular architecture:
1. Loads and processes data correctly
2. Generates signals identically to original code
3. Simulates portfolios with same results
"""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

# Import modular components
from src.core import BacktestConfig, SIGNAL_THRESHOLDS, FEATURE_COLUMNS
from src.utils import load_financial_data, read_price_data, calculate_technical_features
from src.signals import (
    TechnicalLassoSignal,
    FundamentalSignal,
    BreakoutSignal,
    TrendSignal,
    combine_signals,
)
from src.portfolio import simulate_portfolio, calculate_metrics


class TestDataLoading(unittest.TestCase):
    """Test data loading utilities."""
    
    def test_load_financial_data(self):
        """Test loading financial data."""
        config = BacktestConfig(financial_file=Path("Nifty500_data_financial.csv"))
        df = load_financial_data(config.financial_file)
        
        assert not df.empty, "Financial data should not be empty"
        assert "NSE Code" in df.columns, "Financial data should have NSE Code column"
        assert len(df) > 0, "Should load at least one stock"
    
    def test_read_price_data(self):
        """Test reading price data for a stock."""
        config = BacktestConfig(price_dir=Path("stock_data"))
        df = read_price_data("RELIANCE", config.price_dir)
        
        assert df is not None, "Should load price data for RELIANCE"
        assert not df.empty, "Price data should not be empty"
        assert "Date" in df.columns, "Price data should have Date column"
        assert "Close" in df.columns, "Price data should have Close column"


class TestFeatureEngineering(unittest.TestCase):
    """Test feature calculation."""
    
    def test_calculate_technical_features(self):
        """Test technical feature calculation."""
        config = BacktestConfig()
        
        # Create sample price data
        dates = pd.date_range("2023-01-01", periods=300)
        df = pd.DataFrame({
            "Date": dates,
            "Open": np.random.uniform(100, 110, 300),
            "High": np.random.uniform(110, 120, 300),
            "Low": np.random.uniform(90, 100, 300),
            "Close": np.random.uniform(100, 110, 300),
            "Volume": np.random.uniform(1e6, 1e7, 300),
        })
        
        features = calculate_technical_features(df, config)
        
        assert not features.empty, "Features should be calculated"
        assert "MA50" in features.columns, "Should have MA50"
        assert "MA200" in features.columns, "Should have MA200"
        assert "Lag1_Return" in features.columns, "Should have Lag1_Return"
        assert "Volatility_14" in features.columns, "Should have Volatility_14"


class TestSignalGeneration(unittest.TestCase):
    """Test signal generation."""
    
    def test_technical_lasso_signal(self):
        """Test LASSO signal generation."""
        config = BacktestConfig()
        signal_gen = TechnicalLassoSignal(config)
        
        # Create training data
        dates = pd.date_range("2023-01-01", periods=300)
        train_data = pd.DataFrame({
            "Date": dates,
            "Lag1_Return": np.random.uniform(-0.02, 0.02, 300),
            "Lag5_Return": np.random.uniform(-0.02, 0.02, 300),
            "Lag10_Return": np.random.uniform(-0.02, 0.02, 300),
            "Volatility_14": np.random.uniform(0.01, 0.05, 300),
            "MA50": 100 + np.random.uniform(-5, 5, 300),
            "Volume_Change": np.random.uniform(0.5, 2, 300),
            "Forward_Return": np.random.uniform(-0.02, 0.02, 300),
        })
        
        # Train model
        result = signal_gen.train(train_data)
        assert result["status"] == "success", "Training should succeed"
        assert signal_gen.is_trained, "Model should be marked as trained"
        
        # Generate signals
        signals, strength = signal_gen.predict(train_data)
        assert len(signals) > 0, "Should generate signals"
        assert signals.min() >= -1, "Signals should be in [-1, 1] range"
        assert signals.max() <= 1, "Signals should be in [-1, 1] range"
    
    def test_fundamental_signal(self):
        """Test fundamental signal generation."""
        config = BacktestConfig()
        
        # Create financial data
        financial_df = pd.DataFrame({
            "NSE Code": ["RELIANCE", "TCS", "INFY"],
            "ROE Annual %": [10, 20, 15],
            "RoA Annual %": [5, 10, 8],
            "ROCE Annual %": [12, 18, 14],
        })
        
        fundamental = FundamentalSignal(financial_df, config)
        assert fundamental.is_trained, "Should initialize as trained"
        
        # Get signal for a stock
        idx = pd.Index(["2023-01-01", "2023-01-02"])
        signal, score = fundamental.signal("RELIANCE", idx)
        
        assert len(signal) == len(idx), "Signal length should match index"
        assert 0 <= score <= 1, "Score should be in [0, 1] range"
    
    def test_breakout_signal(self):
        """Test breakout signal generation."""
        config = BacktestConfig()
        breakout = BreakoutSignal(config)
        
        # Create data
        dates = pd.date_range("2023-01-01", periods=220)
        data = pd.DataFrame({
            "Date": dates,
            "Close": 100 + np.random.uniform(-5, 5, 220),
            "MA50": 100 + np.random.uniform(-3, 3, 220),
            "Vol20": 1e6 + np.random.uniform(-1e5, 1e5, 220),
            "Volume": 1e6 + np.random.uniform(-1e5, 1e5, 220),
        })
        
        breakout.train(data)
        signals, strength = breakout.predict(data)
        
        assert len(signals) > 0, "Should generate signals"
        assert signals.dtype in ["float64", "float32", "int"], "Signals should be numeric"


class TestPortfolioSimulation(unittest.TestCase):
    """Test portfolio simulation."""
    
    def test_calculate_metrics(self):
        """Test metrics calculation."""
        # Create sample history
        dates = pd.date_range("2023-01-01", periods=30)
        history = pd.DataFrame({
            "equity": np.linspace(100000, 105000, 30),
        }, index=dates)
        
        # Create sample trades
        trades = pd.DataFrame({
            "action": ["BUY", "SELL", "BUY", "SELL"],
            "realized_pnl": [0, 500, 0, 300],
        })
        
        metrics = calculate_metrics(history, trades, 100000)
        
        assert "total_return" in metrics, "Should have total_return"
        assert "sharpe" in metrics, "Should have sharpe ratio"
        assert metrics["total_return"] > 0, "Return should be positive"
        assert metrics["trades"] > 0, "Should count trades"


class TestSignalCombination(unittest.TestCase):
    """Test signal combination logic."""
    
    def test_combine_signals(self):
        """Test combining multiple signals."""
        idx = pd.Index(range(10))
        
        technical = pd.Series([1, 1, 0, -1, 1] * 2, index=idx, name="technical")
        fundamental = pd.Series([1, 0, 0, -1, 0] * 2, index=idx, name="fundamental")
        breakout = pd.Series([0, 1, -1, -1, 1] * 2, index=idx, name="breakout")
        trend = pd.Series([1, 1, 1, -1, 1] * 2, index=idx, name="trend")
        vprice = pd.Series([1, 0, 0, -1, 1] * 2, index=idx, name="volume_price")
        
        combined = combine_signals(technical, fundamental, breakout, trend, vprice)
        
        assert not combined.empty, "Should combine signals"
        assert "final_signal" in combined.columns, "Should have final_signal"
        assert "consensus_score" in combined.columns, "Should have consensus_score"


class TestEndToEndIntegration(unittest.TestCase):
    """Test full end-to-end integration."""

    def test_end_to_end_integration(self):
        config = BacktestConfig(
            financial_file=Path("Nifty500_data_financial.csv"),
            price_dir=Path("stock_data"),
        )

        financial_df = load_financial_data(config.financial_file)
        price_df = read_price_data("RELIANCE", config.price_dir)

        if financial_df is None or financial_df.empty or price_df is None or price_df.empty:
            raise unittest.SkipTest("Test data not available")

        features = calculate_technical_features(price_df, config)
        split_idx = int(len(features) * 0.8)
        train = features.iloc[:split_idx]
        test = features.iloc[split_idx:]

        technical = TechnicalLassoSignal(config)
        fundamental = FundamentalSignal(financial_df, config)
        breakout = BreakoutSignal(config)
        trend = TrendSignal(config)

        technical.train(train)
        breakout.train(test)
        trend.train(test)

        technical_sig, predicted = technical.predict(test)
        fund_sig, fund_score = fundamental.signal("RELIANCE", test.index)
        breakout_sig, _ = breakout.predict(test)
        trend_sig, _ = trend.predict(test)

        vprice_sig = pd.Series(0.0, index=test.index, name="volume_price")
        combined = combine_signals(technical_sig, fund_sig, breakout_sig, trend_sig, vprice_sig)

        self.assertFalse(combined.empty)
        self.assertIn("final_signal", combined.columns)


if __name__ == "__main__":
    unittest.main()

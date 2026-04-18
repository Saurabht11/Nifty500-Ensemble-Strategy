"""
Technical pattern signal generators.
"""

from typing import Dict, Any
import pandas as pd
import numpy as np
import logging

from .base import BaseSignalGenerator
from ..core.config import BacktestConfig

logger = logging.getLogger(__name__)


class BreakoutSignal(BaseSignalGenerator):
    """
    MA50 breakout signal generator.
    
    Signals when price crosses above 50-day MA with volume confirmation.
    Uses only historical (shifted) data to avoid look-ahead bias.
    """
    
    def __init__(self, config: BacktestConfig):
        """Initialize breakout signal generator."""
        super().__init__("Breakout (MA50)", config)
    
    def train(self, train_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Breakout signal requires no training.
        
        Args:
            train_data: Training data (used for validation only)
        
        Returns:
            Dictionary with status
        """
        self.validate_training_data(train_data, ["Close", "MA50", "Vol20", "Volume"])
        self.is_trained = True
        logger.debug(f"{self.name} initialized (no model training required)")
        return {"status": "success", "model": "rule-based"}
    
    def predict(self, test_data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """
        Generate breakout signals.
        
        Args:
            test_data: Test data with price, MA50, and volume data
        
        Returns:
            (signals, strength) tuple where:
            - signals: -1 (sell), 0 (hold), 1 (buy)
            - strength: Strength of the signal (unused for rule-based)
        """
        signal = pd.Series(0, index=test_data.index, dtype=float, name="breakout_signal")
        strength = pd.Series(0, index=test_data.index, dtype=float)
        
        if "Close" not in test_data.columns or "MA50" not in test_data.columns:
            logger.warning(f"{self.name}: Missing required columns")
            return signal, strength
        
        # Compare yesterday's price with yesterday's MA50 (both shifted by 1)
        # Check if price crossed ABOVE MA50 in previous bar
        buy = (
            (test_data["Close"].shift(1) > test_data["MA50"])
            & (test_data["Close"].shift(2) <= test_data["MA50"].shift(1))  # Was below day before
            & (test_data["Volume"].shift(1) > test_data.get("Vol20", test_data["Volume"]) * 1.5)  # Volume confirmed
        )
        
        # Signal if price is below MA50 (downtrend)
        sell = test_data["Close"].shift(1) < test_data["MA50"]
        
        signal.loc[buy] = 1
        signal.loc[sell] = -1
        
        logger.debug(f"{self.name}: {(signal == 1).sum()} buy, {(signal == -1).sum()} sell signals")
        
        return signal.fillna(0), strength


class TrendSignal(BaseSignalGenerator):
    """
    MA200 trend signal generator.
    
    Signals based on price position relative to 200-day MA with momentum confirmation.
    Uses only historical (shifted) data to avoid look-ahead bias.
    """
    
    def __init__(self, config: BacktestConfig):
        """Initialize trend signal generator."""
        super().__init__("Trend (MA200)", config)
    
    def train(self, train_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Trend signal requires no training.
        
        Args:
            train_data: Training data (used for validation only)
        
        Returns:
            Dictionary with status
        """
        self.validate_training_data(train_data, ["Close", "MA200", "Lag5_Return"])
        self.is_trained = True
        logger.debug(f"{self.name} initialized (no model training required)")
        return {"status": "success", "model": "rule-based"}
    
    def predict(self, test_data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """
        Generate trend signals.
        
        Args:
            test_data: Test data with price, MA200, and momentum data
        
        Returns:
            (signals, strength) tuple where:
            - signals: -1 (downtrend), 0 (neutral), 1 (uptrend)
            - strength: Strength of the signal (unused for rule-based)
        """
        signal = pd.Series(0, index=test_data.index, dtype=float, name="trend_signal")
        strength = pd.Series(0, index=test_data.index, dtype=float)
        
        if "Close" not in test_data.columns or "MA200" not in test_data.columns:
            logger.warning(f"{self.name}: Missing required columns")
            return signal, strength
        
        # Use yesterday's data (shifted by 1) to determine today's trend
        # Price above MA200 AND recent momentum is positive
        signal.loc[(test_data["Close"].shift(1) > test_data["MA200"]) & (test_data.get("Lag5_Return", 0) > 0)] = 1
        
        # Price below MA200 indicates downtrend
        signal.loc[test_data["Close"].shift(1) < test_data["MA200"]] = -1
        
        logger.debug(f"{self.name}: {(signal == 1).sum()} uptrend, {(signal == -1).sum()} downtrend signals")
        
        return signal.fillna(0), strength

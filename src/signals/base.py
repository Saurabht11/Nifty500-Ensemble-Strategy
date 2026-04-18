"""
Base signal generator class for ensemble trading system.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import pandas as pd
from ..core.config import BacktestConfig


class BaseSignalGenerator(ABC):
    """
    Abstract base class for all signal generators in the ensemble.
    
    All signal generators must implement:
    - train() method
    - predict() method
    """
    
    def __init__(self, name: str, config: BacktestConfig):
        """
        Initialize signal generator.
        
        Args:
            name: Name of the signal generator
            config: BacktestConfig instance
        """
        self.name = name
        self.config = config
        self.is_trained = False
    
    @abstractmethod
    def train(self, train_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Train the signal generator on historical data.
        
        Args:
            train_data: Training dataset with required columns
        
        Returns:
            Dictionary with training metadata/results
        """
        pass
    
    @abstractmethod
    def predict(self, test_data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """
        Generate signals for test data.
        
        Args:
            test_data: Test dataset with required columns
        
        Returns:
            (signal_series, strength_series) where:
            - signal_series: Binary signals (-1, 0, 1)
            - strength_series: Signal strength (continuous values)
        """
        pass
    
    def validate_training_data(self, df: pd.DataFrame, required_cols: list) -> None:
        """
        Validate that training data has all required columns and sufficient rows.
        
        Args:
            df: DataFrame to validate
            required_cols: List of required column names
        
        Raises:
            ValueError: If data is invalid
        """
        if df is None or df.empty:
            raise ValueError(f"{self.name}: Training data is empty")
        
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"{self.name}: Missing columns: {missing}")
        
        if len(df) < self.config.min_train_rows:
            raise ValueError(
                f"{self.name}: Not enough training rows: {len(df)} < {self.config.min_train_rows}"
            )
    
    def get_status(self) -> Dict[str, Any]:
        """Get status information about the signal generator."""
        return {
            "name": self.name,
            "is_trained": self.is_trained,
            "config": self.config.__dict__,
        }

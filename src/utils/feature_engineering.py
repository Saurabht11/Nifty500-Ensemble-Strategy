"""
Feature engineering utilities for the ensemble trading system.
"""

from typing import Optional
import pandas as pd
import logging

from ..core.config import BacktestConfig, FEATURE_COLUMNS
from ..core.exceptions import FeatureEngineeringError

logger = logging.getLogger(__name__)


def calculate_technical_features(df: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    """
    Calculate technical features for signal generation.
    
    Features are shifted by 1 to prevent look-ahead bias - all features use
    only historical data available at the time of trading.
    
    Args:
        df: DataFrame with OHLCV data
        config: BacktestConfig instance
    
    Returns:
        DataFrame with calculated features
    
    Raises:
        FeatureEngineeringError: If feature calculation fails
    """
    if df is None or df.empty:
        raise FeatureEngineeringError("Input DataFrame is None or empty")
    
    try:
        # Create output dataframe
        out = df.copy()
        
        # Calculate returns
        out["Return"] = out["Close"].pct_change()
        
        # Lags (shifted by 1 to prevent look-ahead bias)
        out["Lag1_Return"] = out["Return"].shift(2)  # Use data from 2 periods ago
        out["Lag5_Return"] = out["Return"].shift(6)  # Use data from 6 periods ago
        out["Lag10_Return"] = out["Return"].shift(11)  # Use data from 11 periods ago
        
        # Volatility (using historical data only)
        out["Volatility_14"] = out["Return"].rolling(config.volatility_window).std().shift(1)
        
        # Moving averages (shifted to use only historical data)
        out["MA50"] = out["Close"].rolling(config.ma_short).mean().shift(1)
        out["MA200"] = out["Close"].rolling(config.ma_long).mean().shift(1)
        
        # Volume features
        out["Volume_MA"] = out["Volume"].rolling(config.volume_ma_window).mean().shift(1)
        out["Volume_Change"] = (out["Volume"] / out["Volume_MA"]).shift(1)
        
        # Volume volatility
        out["Vol20"] = out["Volume"].rolling(config.volume_ma_window).mean().shift(1)
        
        # Forward return (target for prediction) - 1 day ahead
        out["Forward_Return"] = out["Return"].shift(-1)
        
        logger.debug(f"Calculated features: {len(out)} rows")
        
        return out
        
    except FeatureEngineeringError:
        raise
    except Exception as e:
        raise FeatureEngineeringError(f"Feature calculation failed: {e}")


def validate_feature_completeness(
    df: pd.DataFrame, required_cols: list, min_rows: int = 50
) -> bool:
    """
    Validate that features are complete and sufficient.
    
    Args:
        df: DataFrame with features
        required_cols: List of required feature columns
        min_rows: Minimum number of rows with all features present
    
    Returns:
        True if features are sufficient, False otherwise
    """
    if df is None or df.empty:
        return False
    
    # Check for required columns
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        logger.warning(f"Missing columns: {missing}")
        return False
    
    # Check for sufficient complete rows (no NaN)
    complete = df[required_cols].dropna()
    if len(complete) < min_rows:
        logger.warning(f"Not enough complete feature rows: {len(complete)} < {min_rows}")
        return False
    
    return True


def get_feature_statistics(df: pd.DataFrame, feature_cols: list) -> dict:
    """
    Get statistics about features.
    
    Args:
        df: DataFrame with features
        feature_cols: List of feature columns
    
    Returns:
        Dictionary with feature statistics
    """
    stats = {}
    
    for col in feature_cols:
        if col in df.columns:
            stats[col] = {
                "mean": df[col].mean(),
                "std": df[col].std(),
                "min": df[col].min(),
                "max": df[col].max(),
                "nan_count": df[col].isna().sum(),
            }
    
    return stats

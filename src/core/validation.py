"""
Data validation utilities for the ensemble trading system.
"""

from typing import Tuple
import pandas as pd
import logging

logger = logging.getLogger(__name__)


def validate_price_data(df: pd.DataFrame, symbol: str) -> Tuple[bool, str]:
    """
    Validate OHLCV data for integrity issues.
    
    Args:
        df: DataFrame with price data
        symbol: Stock symbol for error messages
    
    Returns:
        (is_valid, error_message) tuple
    """
    # Check if DataFrame is empty
    if df is None or df.empty:
        return False, "Empty or None DataFrame"
    
    # Required columns check
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        return False, f"Missing columns: {missing}"
    
    # Check for negative prices
    if (df[["Open", "High", "Low", "Close"]] < 0).any().any():
        return False, "Contains negative prices"
    
    # Check High >= Low relationship
    if (df["High"] < df["Low"]).any():
        return False, "High < Low in some rows"
    
    # Check for too many zero-volume days
    zero_volume_days = (df["Volume"] == 0).sum()
    if zero_volume_days > len(df) * 0.3:  # More than 30%
        return False, f"Too many zero-volume days ({zero_volume_days}/{len(df)})"
    
    # Check for extreme price movements (>50% in one day)
    price_changes = df["Close"].pct_change().abs()
    extreme_moves = (price_changes > 0.5).sum()
    if extreme_moves > len(df) * 0.05:  # More than 5%
        return False, f"Too many extreme price movements ({extreme_moves} days)"
    
    return True, ""


def validate_financial_data(df: pd.DataFrame) -> Tuple[bool, list]:
    """
    Validate financial data consistency.
    
    Args:
        df: DataFrame with financial data
    
    Returns:
        (is_valid, issues) tuple
    """
    issues = []
    
    if df is None or df.empty:
        return False, ["Empty or None DataFrame"]
    
    # Check for duplicate symbols
    if "NSE Code" in df.columns:
        duplicates = df["NSE Code"].duplicated().sum()
        if duplicates > 0:
            issues.append(f"Found {duplicates} duplicate symbols")
    
    # Check for essential columns
    essential_cols = ["NSE Code", "ROE", "Piotroski Score"]
    missing = [col for col in essential_cols if col not in df.columns]
    if missing:
        issues.append(f"Missing essential columns: {missing}")
    
    # Check for NaN in key columns
    if df.empty:
        issues.append("Financial data is empty")
    
    return len(issues) == 0, issues


def validate_feature_data(df: pd.DataFrame, feature_cols: list) -> Tuple[bool, str]:
    """
    Validate feature data integrity.
    
    Args:
        df: DataFrame with calculated features
        feature_cols: List of feature column names
    
    Returns:
        (is_valid, error_message) tuple
    """
    if df is None or df.empty:
        return False, "Empty or None DataFrame"
    
    # Check for required feature columns
    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        return False, f"Missing feature columns: {missing}"
    
    # Check for NaN values in features
    nan_count = df[feature_cols].isna().sum().sum()
    if nan_count > 0:
        return False, f"Contains {nan_count} NaN values in features"
    
    # Check for infinite values
    inf_count = (~df[feature_cols].isin([-float('inf'), float('inf')])).sum().sum()
    if inf_count > 0:
        return False, f"Contains infinite values in features"
    
    return True, ""

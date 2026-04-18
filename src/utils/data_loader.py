"""
Data loading utilities for the ensemble trading system.
"""

from pathlib import Path
from typing import Optional, Tuple
import pandas as pd
import logging

from ..core.exceptions import DataLoadError, DataValidationError
from ..core.validation import validate_price_data, validate_financial_data

logger = logging.getLogger(__name__)


def load_financial_data(file_path: Path) -> pd.DataFrame:
    """
    Load and validate financial data.
    
    Args:
        file_path: Path to financial data CSV file
    
    Returns:
        DataFrame with financial data
    
    Raises:
        DataLoadError: If file cannot be loaded or is invalid
    """
    try:
        if not file_path.exists():
            raise DataLoadError(f"Financial data file not found: {file_path}")
        
        df = pd.read_csv(file_path)
        
        if df.empty:
            raise DataLoadError("Financial data file is empty")
        
        logger.info(f"Loaded financial data: {len(df)} rows")
        
        # Validate financial data
        is_valid, issues = validate_financial_data(df)
        if not is_valid:
            for issue in issues:
                logger.warning(f"Financial data issue: {issue}")
        
        # Handle duplicates
        if "NSE Code" in df.columns:
            initial_count = len(df)
            df = df.drop_duplicates(subset=["NSE Code"], keep="first")
            if len(df) < initial_count:
                logger.warning(
                    f"Found {initial_count - len(df)} duplicate symbols, keeping first occurrence"
                )
        
        logger.info(f"Processed financial data: {len(df)} unique symbols")
        return df
        
    except DataLoadError:
        raise
    except Exception as e:
        raise DataLoadError(f"Failed to load financial data: {e}")


def read_price_data(symbol: str, data_dir: Path) -> Optional[pd.DataFrame]:
    """
    Read and validate price data for a stock symbol.
    
    Args:
        symbol: Stock symbol
        data_dir: Directory containing price data files
    
    Returns:
        DataFrame with price data, or None if loading fails
    """
    file_path = data_dir / f"{symbol}_data.csv"
    
    try:
        if not file_path.exists():
            logger.warning(f"Price data file not found for {symbol}")
            return None
        
        df = pd.read_csv(file_path)
        
        if df.empty:
            logger.warning(f"Price data file empty for {symbol}")
            return None
        
        # Parse dates
        try:
            df["Date"] = pd.to_datetime(df["Date"])
        except Exception as e:
            logger.warning(f"Failed to parse dates for {symbol}: {e}")
            return None
        
        # Sort by date
        df = df.sort_values("Date").reset_index(drop=True)
        
        # Handle duplicates
        if df["Date"].duplicated().any():
            logger.warning(f"Found duplicate dates for {symbol}, keeping first occurrence")
            df = df.drop_duplicates(subset=["Date"], keep="first")
        
        # Validate price data
        is_valid, error_msg = validate_price_data(df, symbol)
        if not is_valid:
            logger.warning(f"Price data validation failed for {symbol}: {error_msg}")
            return None
        
        logger.debug(f"Successfully loaded {len(df)} rows for {symbol}")
        return df
        
    except Exception as e:
        logger.warning(f"Failed to read price data for {symbol}: {e}")
        return None


def load_signals_for_recommendation(symbols: list, output_dir: Path) -> dict:
    """
    Load generated signals from recommendation files.
    
    Args:
        symbols: List of stock symbols
        output_dir: Directory containing signal files
    
    Returns:
        Dictionary mapping symbols to their signals
    """
    signals = {}
    
    try:
        # Load latest recommendations
        rec_file = output_dir / "latest_recommendations.csv"
        if rec_file.exists():
            df = pd.read_csv(rec_file)
            signals["recommendations"] = df
            logger.info(f"Loaded {len(df)} recommendations")
        
        # Load latest buy candidates
        buy_file = output_dir / "latest_buy_candidates.csv"
        if buy_file.exists():
            df = pd.read_csv(buy_file)
            signals["buy_candidates"] = df
            logger.info(f"Loaded {len(df)} buy candidates")
        
        return signals
        
    except Exception as e:
        logger.error(f"Failed to load signals: {e}")
        return {}

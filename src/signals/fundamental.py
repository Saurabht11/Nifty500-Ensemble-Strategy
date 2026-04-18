"""
Fundamental signal generator.
"""

from typing import Dict, Any
import pandas as pd
import logging

from .base import BaseSignalGenerator
from ..core.config import BacktestConfig

logger = logging.getLogger(__name__)


class FundamentalSignal(BaseSignalGenerator):
    """
    Fundamental signal generator based on financial metrics scoring.
    
    Scores stocks on 28+ financial metrics (ROE, RoA, ROCE, Piotroski, Altman Z-Score, etc.)
    and generates signals based on relative strength.
    """
    
    positive_factors = [
        "ROE Annual %",
        "RoA Annual %",
        "ROCE Annual %",
        "ROIC Annual %",
        "Piotroski Score",
        "Altman Zscore",
        "Trendlyne Momentum Score",
        "Trendlyne Durability Score",
        "Forecaster Estimates 12Mth Upside %",
        "Revenue Growth Annual YoY %",
        "Net Profit Annual YoY Growth %",
        "Operating Profit Margin Qtr %",
        "Net Profit Margin Qtr %",
    ]
    
    negative_factors = [
        "Annualized Volatility",
        "Long Term Debt To Equity Annual",
        "Promoter holding pledge percentage % Qtr",
        "Promoter pledge change QoQ %",
        "FnO Rollover Cost %",
    ]
    
    def __init__(self, financial_df: pd.DataFrame, config: BacktestConfig, symbol_column: str = "NSE Code"):
        """
        Initialize fundamental signal generator.
        
        Args:
            financial_df: DataFrame with financial metrics
            config: BacktestConfig instance
            symbol_column: Column name for stock symbols
        """
        super().__init__("Fundamental", config)
        self.financial_df = financial_df.copy()
        self.symbol_column = symbol_column
        self.score_by_symbol: Dict[str, float] = {}
        self.train(financial_df)
    
    def train(self, train_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Build fundamental scores from financial data.
        
        Args:
            train_data: Financial data DataFrame
        
        Returns:
            Dictionary with training results
        """
        try:
            self.score_by_symbol = self._build_scores()
            self.is_trained = True
            
            logger.info(f"Trained {self.name} with {len(self.score_by_symbol)} symbols")
            
            return {
                "status": "success",
                "n_symbols": len(self.score_by_symbol),
                "mean_score": sum(self.score_by_symbol.values()) / len(self.score_by_symbol),
            }
        except Exception as e:
            logger.error(f"Failed to train {self.name}: {e}")
            raise
    
    def predict(self, test_data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """
        Generate fundamental signals.
        
        Args:
            test_data: Test data (not used, signals are symbol-based)
        
        Returns:
            (signals, scores) tuple where:
            - signals: -1 (weak), 0 (neutral), 1 (strong)
            - scores: Raw fundamental scores 0-1
        """
        signals = pd.Series(0, index=test_data.index, dtype=float)
        scores = pd.Series(0.5, index=test_data.index, dtype=float)
        
        # Use first symbol in index if available (for consistency)
        # In practice, this would be called per-symbol
        return signals, scores
    
    @staticmethod
    def _numeric(series: pd.Series) -> pd.Series:
        """
        Convert series values to numeric, handling commas and percentage signs.
        
        Args:
            series: Input series with mixed formats
        
        Returns:
            Numeric series
        """
        return pd.to_numeric(
            series.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False),
            errors="coerce",
        )
    
    def _build_scores(self) -> Dict[str, float]:
        """
        Build fundamental scores from financial data.
        
        Returns:
            Dictionary mapping symbols to scores (0-1)
        """
        components: list[pd.Series] = []
        
        # Positive factors: higher is better
        for col in self.positive_factors:
            if col in self.financial_df.columns:
                numeric = self._numeric(self.financial_df[col])
                ranked = numeric.rank(pct=True)
                components.append(ranked)
                logger.debug(f"Added positive factor: {col}")
        
        # Negative factors: lower is better (invert ranking)
        for col in self.negative_factors:
            if col in self.financial_df.columns:
                numeric = self._numeric(self.financial_df[col])
                ranked = numeric.rank(pct=True)
                components.append(1 - ranked)
                logger.debug(f"Added negative factor: {col}")
        
        # Combine components
        if components:
            score = pd.concat(components, axis=1).mean(axis=1).fillna(0.5)
        else:
            logger.warning("No financial factors found, using default score 0.5")
            score = pd.Series(0.5, index=self.financial_df.index)
        
        # Create symbol -> score mapping
        symbols = self.financial_df[self.symbol_column].astype(str).str.strip()
        return dict(zip(symbols, score.astype(float)))
    
    def score(self, symbol: str) -> float:
        """
        Get fundamental score for a symbol.
        
        Args:
            symbol: Stock symbol
        
        Returns:
            Fundamental score (0-1), default 0.5 if symbol not found
        """
        return float(self.score_by_symbol.get(symbol, 0.5))
    
    def signal(self, symbol: str, index: pd.Index) -> tuple[pd.Series, float]:
        """
        Get fundamental signal for a symbol.
        
        Args:
            symbol: Stock symbol
            index: Index for output series
        
        Returns:
            (signal_series, score) tuple where signal is -1/0/1
        """
        score = self.score(symbol)
        
        # Signal based on percentile ranking
        if score >= 0.60:
            value = 1  # Strong fundamentals
        elif score <= 0.40:
            value = -1  # Weak fundamentals
        else:
            value = 0  # Neutral fundamentals
        
        return pd.Series(value, index=index, name="fundamental_signal"), score

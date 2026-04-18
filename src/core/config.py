"""
Configuration management for ensemble trading system.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# Standardized signal thresholds used consistently throughout the system
SIGNAL_THRESHOLDS = {
    "technical_buy": 0.02,  # Technical LASSO predicted return threshold for buy signal
    "technical_sell": 0.0,  # Technical LASSO predicted return threshold for sell signal
    "entry": 0.5,  # Final signal threshold for entry (maps to consensus >= 2/4)
    "sell": -0.5,  # Final signal threshold for exit (maps to consensus <= -2/4)
        "sell": -1.0,  # Final signal threshold for exit (strong consensus sell only)
    "weak_sell": -0.5,  # Threshold to trigger exit based on consensus breakdown
}

# Feature column names used throughout the system
FEATURE_COLUMNS = [
    "Lag1_Return",
    "Lag5_Return",
    "Lag10_Return",
    "Volatility_14",
    "MA50",
    "Volume_Change",
]


@dataclass
class BacktestConfig:
    """Configuration for backtest execution."""
    
    financial_file: Path = Path("Nifty500_data_financial.csv")
    price_dir: Path = Path("stock_data")
    output_dir: Path = Path("ensemble_results")
    symbol_column: str = "NSE Code"
    
    # Capital and portfolio
    initial_capital: float = 100000.0
    max_positions: int = 12
    min_holding_days: int = 30
    
    # Trading costs
    transaction_cost: float = 0.001  # 0.1%
    slippage_bps: float = 10.0  # 10 basis points
    
    # Data periods
    train_years: float = 1.0  # 1 year train period before the test window
    test_years: float = 1.0  # latest 1 year test period
    years: int = 3  # 1 year train + 1 year test + warmup lookback
    min_rows: int = 150  # ~7-8 months minimum
    min_train_rows: int = 180  # ~9 months minimum
    
    # Signal thresholds
    entry_threshold: float = SIGNAL_THRESHOLDS["entry"]
    exit_threshold: float = SIGNAL_THRESHOLDS["sell"]
    technical_buy_threshold: float = SIGNAL_THRESHOLDS["technical_buy"]
    technical_sell_threshold: float = SIGNAL_THRESHOLDS["technical_sell"]
    
    # Position management
    stop_loss_pct: float = -0.05  # -5%
    take_profit_pct: float = 0.20  # +20%
    
    # Moving average windows (configurable)
    ma_short: int = 50  # Short-term MA
    ma_long: int = 200  # Long-term MA
    volume_ma_window: int = 20  # Volume MA
    volatility_window: int = 14  # Volatility window
    
    def validate(self) -> None:
        """Validate configuration parameters."""
        if self.initial_capital <= 0:
            raise ValueError("--initial-capital must be greater than 0")
        if self.max_positions <= 0:
            raise ValueError("--max-positions must be greater than 0")
        if self.min_holding_days < 0:
            raise ValueError("--min-holding-days must be greater than or equal to 0")
        if not 0 <= self.transaction_cost < 1:
            raise ValueError("--transaction-cost must be in the range [0, 1)")
        if self.slippage_bps < 0:
            raise ValueError("--slippage-bps must be greater than or equal to 0")
        if self.train_years <= 0:
            raise ValueError("--train-years must be greater than 0")
        if self.test_years <= 0:
            raise ValueError("--test-years must be greater than 0")
        if self.years <= 0:
            raise ValueError("--years must be greater than 0")
        if self.train_years + self.test_years >= self.years:
            raise ValueError("--years must be greater than --train-years + --test-years so feature warmup history remains available")
        if self.min_rows <= 0 or self.min_train_rows <= 0:
            raise ValueError("--min-rows and --min-train-rows must be greater than 0")

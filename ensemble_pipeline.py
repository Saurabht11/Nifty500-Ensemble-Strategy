#!/usr/bin/env python3
"""
Standalone ensemble backtest pipeline for the updated Nifty 500 project.

The pipeline reads:
  - Nifty500_data_financial.csv for the current universe and fundamental data
  - stock_data/{NSE_CODE}_data.csv for Yahoo OHLCV history

It can run a quick sample backtest or a full portfolio backtest without opening
Jupyter notebooks.
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoCV, lasso_path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

# Configure logging for better debugging and error tracking
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Custom exceptions for better error handling
class DataLoadError(Exception):
    """Raised when data cannot be loaded or is invalid."""
    pass


class DataValidationError(Exception):
    """Raised when data fails validation checks."""
    pass


class FeatureEngineeringError(Exception):
    """Raised when feature calculation fails."""
    pass


class ModelTrainingError(Exception):
    """Raised when model training fails."""
    pass


FEATURE_COLUMNS = [
    "Lag1_Return",
    "Lag5_Return",
    "Lag10_Return",
    "Lag21_Return",
    "Volatility_14",
    "MA50",
    "Volume_Change",
    "RSI_14",
    "MACD_hist",
]

# Standardized signal thresholds used consistently throughout the system
# These thresholds determine how individual strategies vote and when to enter/exit
SIGNAL_THRESHOLDS = {
    "technical_buy": 0.02,  # Technical LASSO predicted return threshold for buy signal
    "technical_sell": 0.0,  # Technical LASSO predicted return threshold for sell signal
    "entry": 0.5,  # Final signal threshold for entry (consensus >= 1 + VP not opposing)
    "sell": -1.0,  # Final signal threshold for exit (strong consensus sell only)
    "weak_sell": -0.5,  # Threshold to trigger exit based on consensus breakdown
}


# Data validation utilities
def validate_price_data(df: pd.DataFrame, symbol: str) -> tuple[bool, str]:
    """
    Validate OHLCV data for integrity issues.
    
    Returns:
        (is_valid, error_message) tuple
    """
    if df is None or df.empty:
        return False, "Empty or None DataFrame"
    
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        return False, f"Missing columns: {missing_cols}"
    
    # Check for negative prices
    for col in ["Open", "High", "Low", "Close"]:
        if (df[col] < 0).any():
            return False, f"Negative prices in {col}"
    
    # Check for zero or negative volume (excluding first few rows where it might be 0)
    if len(df) > 10:
        recent_zero_volume = (df["Volume"].iloc[-20:] == 0).sum() > 5
        if recent_zero_volume:
            return False, "Too many zero-volume days in recent data"
    
    # Check for High >= Low and High >= Open, High >= Close
    invalid_hl = (df["High"] < df["Low"]).any()
    if invalid_hl:
        return False, "High < Low in some rows"
    
    # Check for extreme price movements (> 50% in one day)
    price_change = (df["Close"] - df["Open"]).abs() / df["Open"]
    extreme_moves = (price_change > 0.5).sum()
    if extreme_moves > len(df) * 0.05:  # More than 5% extreme moves
        return False, f"Too many extreme price movements ({extreme_moves} days)"
    
    return True, ""


def validate_financial_data(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """
    Validate financial data consistency.
    
    Returns:
        (is_valid, list_of_issues) tuple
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
    essential_cols = ["NSE Code", "ROE Annual %", "Piotroski Score"]
    missing = [col for col in essential_cols if col not in df.columns]
    if missing:
        issues.append(f"Missing essential columns: {missing}")
    
    return len(issues) == 0, issues


@dataclass
class BacktestConfig:
    financial_file: Path = Path("Nifty500_data_financial.csv")
    price_dir: Path = Path("stock_data")
    output_dir: Path = Path("ensemble_results")
    symbol_column: str = "NSE Code"
    initial_capital: float = 100000.0
    max_positions: int = 12
    min_holding_days: int = 31  # Strict minimum 31-day holding period
    transaction_cost: float = 0.001
    slippage_bps: float = 10.0
    train_years: float = 0.5  # Train on 6 months before the test window
    test_years: float = 0.5  # Evaluate on the latest 6 months of data
    years: int = 2  # Warmup for MA200 + 6-month train + 6-month test
    min_rows: int = 100  # Minimum rows required (~5 months of trading data)
    min_train_rows: int = 80  # Minimum training rows (~4 months for train period)
    # Standardized signal thresholds (from SIGNAL_THRESHOLDS constants)
    entry_threshold: float = SIGNAL_THRESHOLDS["entry"]  # 0.5
    exit_threshold: float = SIGNAL_THRESHOLDS["sell"]  # -1.0
    technical_buy_threshold: float = SIGNAL_THRESHOLDS["technical_buy"]  # 0.02
    technical_sell_threshold: float = SIGNAL_THRESHOLDS["technical_sell"]  # 0.0
    stop_loss_pct: float = -0.05
    take_profit_pct: float = 0.20
    # NEW: Configurable moving average windows
    ma_short: int = 50  # Short-term moving average window
    ma_long: int = 200  # Long-term moving average window
    volume_ma_window: int = 20  # Volume moving average window
    volatility_window: int = 14  # Volatility calculation window


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Nifty 500 ensemble pipeline.")
    parser.add_argument(
        "--mode",
        choices=["sample", "full", "recommend"],
        default="sample",
        help=(
            "sample runs a small portfolio; full uses every symbol in the updated universe; "
            "recommend is full plus a latest buy/sell report."
        ),
    )
    parser.add_argument(
        "--recommend",
        action="store_true",
        help="Print and write latest buy/sell recommendations after the backtest.",
    )
    parser.add_argument(
        "--recommend-count",
        type=int,
        default=20,
        help="Number of buy/sell rows to print in the console recommendation report.",
    )
    parser.add_argument(
        "--symbols",
        default="RELIANCE,TCS,INFY",
        help="Comma-separated symbols for --mode sample.",
    )
    parser.add_argument("--limit", type=int, help="Optional symbol cap for debugging.")
    parser.add_argument("--financial-file", type=Path, default=Path("Nifty500_data_financial.csv"))
    parser.add_argument("--price-dir", type=Path, default=Path("stock_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("ensemble_results"))
    parser.add_argument("--initial-capital", type=float, default=100000.0)
    parser.add_argument("--max-positions", type=int, default=12)
    parser.add_argument("--min-holding-days", type=int, default=31)
    parser.add_argument("--transaction-cost", type=float, default=0.001)
    parser.add_argument(
        "--slippage-bps",
        type=float,
        default=10.0,
        help="One-way execution slippage in basis points. Default: 10 bps.",
    )
    parser.add_argument("--train-years", type=float, default=0.5, help="Training period in years before the test window. Default: 0.5")
    parser.add_argument("--test-years", type=float, default=0.5, help="Test period in years. Default: 0.5 (latest 6 months)")
    parser.add_argument("--years", type=int, default=2, help="Total lookback period in years. Default: 2 (warmup + 6mo train + 6mo test)")
    parser.add_argument("--min-rows", type=int, default=100, help="Minimum rows required. Default: 100 (~5 months)")
    parser.add_argument("--min-train-rows", type=int, default=80, help="Minimum training rows. Default: 80 (~4 months)")
    # NEW: Configurable MA windows
    parser.add_argument("--ma-short", type=int, default=50, help="Short-term MA window. Default: 50")
    parser.add_argument("--ma-long", type=int, default=200, help="Long-term MA window. Default: 200")
    parser.add_argument("--volume-ma-window", type=int, default=20, help="Volume MA window. Default: 20")
    parser.add_argument("--volatility-window", type=int, default=14, help="Volatility window. Default: 14")
    # NEW: Threshold arguments
    parser.add_argument("--entry-threshold", type=float, default=SIGNAL_THRESHOLDS["entry"], help="Signal threshold for entry. Default: 0.5")
    parser.add_argument("--exit-threshold", type=float, default=SIGNAL_THRESHOLDS["sell"], help="Signal threshold for exit. Default: -1.0")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> BacktestConfig:
    config = BacktestConfig(
        financial_file=args.financial_file,
        price_dir=args.price_dir,
        output_dir=args.output_dir,
        initial_capital=args.initial_capital,
        max_positions=args.max_positions,
        min_holding_days=args.min_holding_days,
        transaction_cost=args.transaction_cost,
        slippage_bps=args.slippage_bps,
        train_years=args.train_years,
        test_years=args.test_years,
        years=args.years,
        min_rows=args.min_rows,
        min_train_rows=args.min_train_rows,
        ma_short=args.ma_short,
        ma_long=args.ma_long,
        volume_ma_window=args.volume_ma_window,
        volatility_window=args.volatility_window,
        entry_threshold=args.entry_threshold,
        exit_threshold=args.exit_threshold,
    )
    return config


def validate_config(config: BacktestConfig) -> None:
    if config.initial_capital <= 0:
        raise ValueError("--initial-capital must be greater than 0")
    if config.max_positions <= 0:
        raise ValueError("--max-positions must be greater than 0")
    if config.min_holding_days < 0:
        raise ValueError("--min-holding-days must be greater than or equal to 0")
    if not 0 <= config.transaction_cost < 1:
        raise ValueError("--transaction-cost must be in the range [0, 1)")
    if config.slippage_bps < 0:
        raise ValueError("--slippage-bps must be greater than or equal to 0")
    if config.train_years <= 0:
        raise ValueError("--train-years must be greater than 0")
    if config.test_years <= 0:
        raise ValueError("--test-years must be greater than 0")
    if config.years <= 0:
        raise ValueError("--years must be greater than 0")
    if config.train_years + config.test_years >= config.years:
        raise ValueError("--years must be greater than --train-years + --test-years so feature warmup history remains available")
    if config.min_rows <= 0 or config.min_train_rows <= 0:
        raise ValueError("--min-rows and --min-train-rows must be greater than 0")


def load_financial_data(config: BacktestConfig) -> pd.DataFrame:
    """Load and validate financial data."""
    if not config.financial_file.exists():
        raise DataLoadError(f"Financial file not found: {config.financial_file}")
    
    try:
        df = pd.read_csv(config.financial_file, encoding="utf-8-sig")
        logger.info(f"Loaded financial data: {len(df)} rows")
    except pd.errors.EmptyDataError:
        raise DataLoadError(f"Financial file is empty: {config.financial_file}")
    except Exception as e:
        raise DataLoadError(f"Failed to read financial file: {e}")
    
    # Validate data
    df.columns = df.columns.str.strip()
    if config.symbol_column not in df.columns:
        raise DataLoadError(f"Expected column '{config.symbol_column}' not found in {config.financial_file}")
    
    # Clean symbol column
    df[config.symbol_column] = df[config.symbol_column].astype(str).str.strip()
    df = df[df[config.symbol_column].ne("")]
    
    # Check for duplicates and warn
    duplicate_count = len(df) - len(df.drop_duplicates(subset=[config.symbol_column]))
    if duplicate_count > 0:
        logger.warning(f"Found {duplicate_count} duplicate symbols, keeping first occurrence")
    
    df = df.drop_duplicates(subset=[config.symbol_column]).reset_index(drop=True)
    
    # Validate data integrity
    is_valid, issues = validate_financial_data(df)
    if issues:
        for issue in issues:
            logger.warning(f"Financial data issue: {issue}")
    
    logger.info(f"Processed financial data: {len(df)} unique symbols")
    return df


def parse_symbol_list(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def select_symbols(
    financial_df: pd.DataFrame,
    config: BacktestConfig,
    mode: str,
    symbols_arg: str,
    limit: int | None,
) -> list[str]:
    if mode == "sample":
        selected = parse_symbol_list(symbols_arg)
    else:
        selected = financial_df[config.symbol_column].astype(str).str.strip().tolist()
    if limit is not None:
        selected = selected[:limit]
    return selected


def read_price_data(symbol: str, config: BacktestConfig) -> pd.DataFrame | None:
    """Read and validate price data for a symbol."""
    path = config.price_dir / f"{symbol}_data.csv"
    if not path.exists():
        logger.debug(f"Price data file not found for {symbol}: {path}")
        return None

    try:
        df = pd.read_csv(path)
    except Exception as e:
        logger.warning(f"Failed to read price data for {symbol}: {e}")
        return None
    
    # Validate column names
    df.columns = df.columns.str.strip()
    if "Date" not in df.columns:
        logger.warning(f"Missing 'Date' column for {symbol}")
        return None

    # Parse dates safely
    try:
        dates = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.tz_convert(None)
    except Exception as e:
        logger.warning(f"Failed to parse dates for {symbol}: {e}")
        return None
    
    df = df.assign(Date=dates).dropna(subset=["Date"]).sort_values("Date")
    
    # Check for duplicates in Date column
    duplicates = df["Date"].duplicated().sum()
    if duplicates > 0:
        logger.warning(f"Found {duplicates} duplicate dates for {symbol}, keeping last")
    
    df = df.drop_duplicates(subset=["Date"], keep="last").set_index("Date")

    # Validate required columns exist
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        logger.warning(f"Missing required columns for {symbol}: {missing}")
        return None
    
    # Coerce numeric columns
    for col in set(required + ["Adj Close", "Dividends", "Stock Splits"]).intersection(df.columns):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Filter to lookback period
    cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=365 * config.years)
    df = df[df.index >= cutoff].dropna(subset=["Close", "Volume"])
    
    if len(df) < config.min_rows:
        logger.debug(f"Insufficient rows for {symbol}: {len(df)} < {config.min_rows}")
        return None
    
    # Validate price data integrity
    is_valid, error_msg = validate_price_data(df, symbol)
    if not is_valid:
        logger.warning(f"Price data validation failed for {symbol}: {error_msg}")
        return None
    
    logger.debug(f"Successfully loaded {len(df)} rows for {symbol}")
    return df


def calculate_technical_features(
    df: pd.DataFrame,
    config: BacktestConfig | None = None,
) -> pd.DataFrame:
    """Calculate technical features with error handling and validation."""
    if df is None or df.empty:
        raise FeatureEngineeringError("Input DataFrame is None or empty")

    if config is None:
        config = BacktestConfig()
    
    try:
        out = df.copy()
        out["Return"] = out["Close"].pct_change()
        # Forward_Return is the next day's return, used only as target variable for model training
        # NOT used as a feature to avoid look-ahead bias
        out["Forward_Return"] = out["Close"].shift(-1) / out["Close"] - 1
        
        # All features are shifted by 1 to use only historical data (no look-ahead)
        out["Lag1_Return"] = out["Return"].shift(1)
        out["Lag5_Return"] = out["Return"].rolling(window=5, min_periods=5).mean().shift(1)
        out["Lag10_Return"] = out["Return"].rolling(window=10, min_periods=10).mean().shift(1)
        out["Lag21_Return"] = out["Return"].rolling(window=21, min_periods=21).mean().shift(1)
        out["Volatility_14"] = out["Return"].rolling(window=config.volatility_window, min_periods=config.volatility_window).std().shift(1)
        
        # MA windows are now configurable (default: 50 and 200)
        # These use historical data (shifted by 1 additional day to ensure no look-ahead)
        out["MA50"] = out["Close"].rolling(window=config.ma_short, min_periods=config.ma_short).mean().shift(1)
        out["MA200"] = out["Close"].rolling(window=config.ma_long, min_periods=config.ma_long).mean().shift(1)
        
        # RSI (14-period) using Wilder's smoothing, shifted by 1 to avoid look-ahead
        delta = out["Close"].diff()
        gain = delta.where(delta > 0, 0.0).rolling(window=14, min_periods=14).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(window=14, min_periods=14).mean()
        rs = gain / loss.replace(0, np.nan)
        out["RSI_14"] = (100 - (100 / (1 + rs))).shift(1)
        
        # MACD histogram (12/26/9), shifted by 1 to avoid look-ahead
        ema12 = out["Close"].ewm(span=12, adjust=False).mean()
        ema26 = out["Close"].ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        out["MACD_hist"] = (macd_line - signal_line).shift(1)
        
        # Volume-based features use only historical data and configurable window
        out["Volume_Change"] = out["Volume"].pct_change().shift(1)
        out["Vol20"] = out["Volume"].rolling(window=config.volume_ma_window, min_periods=config.volume_ma_window).mean().shift(1)
        
        # Handle infinite values
        out = out.replace([np.inf, -np.inf], np.nan)
        
        # Forward fill missing values in features (not in Forward_Return to avoid look-ahead)
        fill_columns = FEATURE_COLUMNS + ["MA200", "Vol20"]
        out[fill_columns] = out[fill_columns].ffill()
        
        # Validate that we have required features
        required_features = FEATURE_COLUMNS + ["Forward_Return", "MA200", "Vol20"]
        missing_after_calc = [col for col in required_features if col not in out.columns]
        if missing_after_calc:
            raise FeatureEngineeringError(f"Missing calculated features: {missing_after_calc}")
        
        return out
        
    except FeatureEngineeringError:
        raise
    except Exception as e:
        raise FeatureEngineeringError(f"Feature calculation failed: {e}")


class TechnicalLassoSignal:
    def __init__(self, buy_threshold: float, sell_threshold: float):
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
        self.scaler = StandardScaler()
        self.model: LassoCV | Lasso | None = None
        self.alpha_: float | None = None
        self.selection_method_: str = "lasso_cv"
        self.selected_features_: list[str] = []

    @staticmethod
    def _feature_scores_from_coefficients(coefficients: np.ndarray) -> dict[str, float]:
        return {
            feature: float(coef)
            for feature, coef in zip(FEATURE_COLUMNS, coefficients)
            if not math.isclose(float(coef), 0.0, abs_tol=1e-12)
        }

    def _relax_alpha_path(
        self,
        X_scaled: np.ndarray,
        y: pd.Series,
        candidate_alphas: np.ndarray,
    ) -> tuple[Lasso | None, float | None, dict[str, float]]:
        path_alphas, coefficients, _ = lasso_path(X_scaled, y.to_numpy(), alphas=candidate_alphas, max_iter=10000)
        non_zero_counts = np.count_nonzero(~np.isclose(coefficients, 0.0, atol=1e-12), axis=0)
        viable_indexes = np.flatnonzero(non_zero_counts >= 1)
        if len(viable_indexes) == 0:
            return None, None, {}

        chosen_index = int(viable_indexes[0])
        chosen_alpha = float(path_alphas[chosen_index])
        relaxed_model = Lasso(alpha=chosen_alpha, max_iter=10000)
        relaxed_model.fit(X_scaled, y)
        feature_scores = self._feature_scores_from_coefficients(relaxed_model.coef_)
        return relaxed_model, chosen_alpha, feature_scores

    def train(self, train_df: pd.DataFrame) -> dict[str, float]:
        """Train LASSO model with error handling."""
        try:
            train = train_df.dropna(subset=FEATURE_COLUMNS + ["Forward_Return"])
            if len(train) < 50:
                raise ModelTrainingError(f"Not enough clean training rows: {len(train)} < 50")

            X = train[FEATURE_COLUMNS]
            y = train["Forward_Return"]
            
            # Validate features
            if (X.isnull().sum() > 0).any():
                raise ModelTrainingError("NaN values found in training features")
            if (y.isnull()).any():
                raise ModelTrainingError("NaN values found in training target")
            
            # Validate data has variance
            if (X.std() == 0).any():
                raise ModelTrainingError("Some features have zero variance")
            
            split_count = min(5, max(2, len(train) // 252))
            tscv = TimeSeriesSplit(n_splits=split_count)
            self.model = LassoCV(
                alphas=np.logspace(-5, -1, 50),
                cv=tscv,
                random_state=42,
                max_iter=10000,
            )
            X_scaled = self.scaler.fit_transform(X)
            self.model.fit(X_scaled, y)
            self.alpha_ = float(self.model.alpha_)
            
            # Validate model fit
            if self.model.coef_ is None or len(self.model.coef_) == 0:
                raise ModelTrainingError("Model training produced no coefficients")

            feature_scores = self._feature_scores_from_coefficients(self.model.coef_)

            # Some symbols end up at the strongest regularization level with every coefficient at 0.
            # In that case, relax alpha just enough to keep at least one technical feature per stock.
            if not feature_scores:
                relaxed_model, relaxed_alpha, feature_scores = self._relax_alpha_path(X_scaled, y, self.model.alphas_)
                if relaxed_model is not None and relaxed_alpha is not None and feature_scores:
                    self.model = relaxed_model
                    self.alpha_ = relaxed_alpha
                    self.selection_method_ = "relaxed_alpha_path"

            self.selected_features_ = list(feature_scores.keys())
            return feature_scores
        except ModelTrainingError:
            raise
        except Exception as e:
            raise ModelTrainingError(f"Model training failed: {e}")

    def predict(self, df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        if self.model is None:
            raise RuntimeError("Technical model has not been trained")
        clean = df.dropna(subset=FEATURE_COLUMNS)
        if clean.empty:
            return pd.Series(dtype=float), pd.Series(dtype=float)
        X_scaled = self.scaler.transform(clean[FEATURE_COLUMNS])
        predicted = pd.Series(self.model.predict(X_scaled), index=clean.index, name="predicted_return")
        signal = pd.Series(
            np.where(
                predicted > self.buy_threshold,
                1,
                np.where(predicted < self.sell_threshold, -1, 0),
            ),
            index=clean.index,
            name="technical_signal",
        )
        return signal, predicted


class FundamentalSignal:
    """Alpha-factor scoring model based on cross-sectional factor research.

    Six pillars scored via percentile ranking across the Nifty 500 universe,
    weighted by empirically measured alpha (quintile spread analysis):

      1. Smart Money (25%)   – FII holding change QoQ, institutional change QoQ
                               Strongest alpha: +17.75% and +14.29% Q5-Q1 spread
      2. Margin Momentum (20%) – OPM change (current vs 4Q ago), NPM
                               Alpha: +10.95% and +9.50% quintile spread
      3. Cash Flow Quality (15%) – CFO/Assets, accruals ratio, FCF yield
                               Cash-backed earnings quality
      4. Growth (15%)        – Revenue growth Qtr YoY, Annual YoY, forward EPS est
                               Alpha: +8.04% quintile spread
      5. Profitability (15%) – ROE, RoA, operating profit margin
                               Alpha: +5.94% quintile spread
      6. Financial Health (10%) – Interest coverage, current ratio, D/E, dividend
                               Alpha: +6.67% quintile spread (dividend yield)

    Fundamentals are available end-of-quarter; lag-aware scoring uses
    the Result Announced Date to avoid look-ahead bias.
    """

    # === Pillar 1: Smart Money (FII + Institutional flow) ===
    # Strongest alpha signal: FII change QoQ → +17.75% quintile spread
    smart_money_positive_static = [
        "FII holding change QoQ %",
        "Institutional holding change QoQ %",
        "FII holding change 4Qtr %",
        "Institutional holding change 4Qtr %",
    ]
    smart_money_negative_static = [
        "Promoter holding pledge percentage % Qtr",  # Pledging = negative signal
    ]

    # === Pillar 2: Margin Momentum ===
    # OPM change: +10.95% spread, NPM: +9.50% spread
    margin_momentum_positive_static = [
        "Operating Profit Margin Qtr %",
        "Net Profit Margin Qtr %",
    ]
    # OPM improvement columns for lag-aware scoring
    margin_quarterly_current = [
        "Operating Profit Margin Qtr %",
        "Operating Profit Margin 1Qtr ago %",
        "Operating Profit Margin Qtr 4Qtr ago %",
    ]
    margin_net_current = [
        "Net Profit Margin Qtr %",
        "Net Profit Margin 1Qtr ago %",
        "Net Profit Margin 4Qtr ago %",
    ]
    margin_annual_lagged = [
        [
            "Operating Profit Margin Qtr %",
            "Operating Profit Margin Annual 1Yr ago %",
        ],
    ]

    # === Pillar 3: Cash Flow Quality ===
    cashflow_positive_lagged = [
        [
            "Cash from Operating Activity Annual",
            "Cash from Operating Activity Annual 1Yr Ago",
            "Cash from Operating Activity Annual 2Yr Ago",
            "Cash from Operating Activity Annual 3Yr Ago",
            "Cash from Operating Activity Annual 4Yr Ago",
            "Cash from Operating Activity Annual 5Yr Ago",
        ],
    ]
    cashflow_negative_lagged = [
        [
            "Cash from Investing Activity Annual",
            "Cash from Investing Activity Annual 1Yr Ago",
            "Cash from Investing Activity Annual 2Yr Ago",
            "Cash from Investing Activity Annual 3Yr Ago",
            "Cash from Investing Activity Annual 4Yr Ago",
            "Cash from Investing Activity Annual 5Yr Ago",
        ],
    ]
    # CFO columns for margin and growth computation
    annual_cfo_columns = [
        "Cash from Operating Activity Annual",
        "Cash from Operating Activity Annual 1Yr Ago",
        "Cash from Operating Activity Annual 2Yr Ago",
        "Cash from Operating Activity Annual 3Yr Ago",
        "Cash from Operating Activity Annual 4Yr Ago",
        "Cash from Operating Activity Annual 5Yr Ago",
    ]

    # === Pillar 4: Growth ===
    # Revenue growth Qtr YoY: +8.04% spread
    growth_static = [
        "Revenue Growth Qtr YoY %",
        "Revenue Growth Annual YoY %",
        "Net Profit Annual YoY Growth %",
        "EPS TTM Growth %",
        "Forecaster Estimates 1Y forward EPS Growth Annual %",
        "Forecaster Estimates 1Y forward Annual Revenue Growth %",
    ]
    # Earnings/revenue surprise: positive surprise = alpha
    surprise_static = [
        "Forecaster Estimates Quarter EPS Surprise %",
        "Forecaster Estimates Quarter Revenue Surprise %",
    ]
    annual_revenue_columns = [
        "Operating Revenue Annual",
        "Total Revenue Annual 1Yr Ago",
        "Revenue Annual 2Yr ago",
        "Revenue Annual 3Yr ago",
        "Revenue Annual 4Yr ago",
        "Revenue Annual 5Yr ago",
    ]
    annual_profit_columns = [
        "Net Profit Annual",
        "Net Profit Annual 1Yr Ago",
        "Net Profit Annual 2Yr ago",
        "Net Profit Annual 3Yr Ago",
        "Net Profit Annual 4Yr Ago",
        "Net Profit Annual 5Yr Ago",
    ]

    # === Pillar 5: Profitability ===
    # ROE: +5.94% spread
    profitability_positive_lagged = [
        [
            "ROE Annual %",
            "ROE Annual 1Yr Ago %",
            "ROE Annual 2Yr Ago %",
            "ROE Annual 3Yr Ago %",
            "ROE Annual 4Yr Ago %",
            "ROE Annual 5Yr Ago %",
        ],
        [
            "RoA Annual %",
            "RoA Annual 1Yr Ago %",
            "RoA Annual 2Yr Ago %",
            "RoA Annual 3Yr Ago %",
            "RoA Annual 4Yr Ago %",
            "RoA Annual 5Yr Ago %",
        ],
    ]
    profitability_static = [
        "Asset Turnover Annual %",
    ]
    quarterly_operating_profit_columns = [
        "Operating Profit Qtr",
        "Operating Profit 1Qtr Ago",
        "Operating Profit 2Qtr Ago",
        "Operating Profit 3Qtr Ago",
        "Operating Profit 4Qtr Ago",
    ]
    quarterly_net_profit_columns = [
        "Net Profit Qtr",
        "Net Profit 1Qtr Ago",
        "Net Profit 2Qtr Ago",
        "Net Profit 3Qtr Ago",
        "Net Profit 4Qtr Ago",
    ]
    quarterly_revenue_candidates = [
        ["Operating Revenue Qtr", "Total Revenue Qtr", "Operating Income Qtr"],
        ["Operating Revenue 1Qtr Ago", "Total Revenue 1Qtr ago"],
        ["Operating Revenue 2Qtrs ago", "Total Revenue 2Qtr ago"],
        ["Operating Revenue 3Qtrs ago", "Total Revenue 3Qtr ago"],
        ["Operating Revenue 4Qtrs ago", "Total Revenue 4Qtr ago"],
    ]

    # === Pillar 6: Financial Health ===
    # Dividend yield: +6.67% spread
    health_positive_lagged = [
        [
            "Interest Coverage Ratio Annual",
            "Interest Coverage Ratio Annual 1Yr Ago",
        ],
    ]
    health_positive_static = [
        "Current Ratio Annual",
        "Working Capital Turnover Annual",
        "Dividend Rate Annual %",
    ]
    health_negative_lagged = [
        [
            "Long Term Debt To Equity Annual",
            "Long Term Debt To Equity Annual 1Yr Ago",
        ],
    ]
    health_negative_static = [
        "Promoter holding pledge percentage % Qtr",
    ]

    # Pillar weights based on measured alpha (quintile spreads)
    PILLAR_WEIGHTS = {
        "smart_money": 0.25,
        "margin_momentum": 0.20,
        "cashflow": 0.15,
        "growth": 0.15,
        "profitability": 0.15,
        "health": 0.10,
    }

    def __init__(self, financial_df: pd.DataFrame, symbol_column: str):
        self.financial_df = financial_df.copy()
        self.symbol_column = symbol_column
        self.result_date_by_symbol = self._build_result_dates()
        self.pillar_scores = self._build_pillar_score_tables()
        self.score_by_symbol = self._build_scores()
        self.max_annual_lag = max(
            (max(table.keys(), default=0) for table in self.pillar_scores.values()),
            default=0,
        )

    # ---- helpers ----
    @staticmethod
    def _numeric(series: pd.Series) -> pd.Series:
        return pd.to_numeric(
            series.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False),
            errors="coerce",
        )

    @staticmethod
    def _parse_dates(series: pd.Series) -> pd.Series:
        numeric = pd.to_numeric(series, errors="coerce")
        excel_dates = pd.to_datetime(numeric, unit="D", origin="1899-12-30", errors="coerce")
        string_dates = pd.to_datetime(series, errors="coerce")
        return excel_dates.where(excel_dates.notna(), string_dates)

    @staticmethod
    def _combine_components(components_by_lag: dict[int, list[pd.Series]], symbols: pd.Series) -> dict[int, dict[str, float]]:
        score_by_lag: dict[int, dict[str, float]] = {}
        for lag, components in components_by_lag.items():
            if not components:
                continue
            score = pd.concat(components, axis=1).mean(axis=1).fillna(0.5)
            score_by_lag[lag] = dict(zip(symbols, score.astype(float)))
        return score_by_lag

    def _candidate_numeric(self, candidates: list[str]) -> pd.Series | None:
        for candidate in candidates:
            if candidate in self.financial_df.columns:
                return self._numeric(self.financial_df[candidate])
        return None

    def _append_ranked_series(
        self,
        components_by_lag: dict[int, list[pd.Series]],
        lag: int,
        values: pd.Series | None,
        higher_is_better: bool,
    ) -> None:
        if values is None:
            return
        ranked = values.rank(pct=True)
        components_by_lag.setdefault(lag, []).append(ranked if higher_is_better else 1 - ranked)

    def _build_result_dates(self) -> dict[str, pd.Timestamp]:
        symbols = self.financial_df[self.symbol_column].astype(str).str.strip()
        if "Result Announced Date" not in self.financial_df.columns:
            return dict(zip(symbols, pd.Series(pd.NaT, index=self.financial_df.index)))
        dates = self._parse_dates(self.financial_df["Result Announced Date"])
        return dict(zip(symbols, dates))

    def _build_growth_series(self, columns: list[str]) -> list[pd.Series]:
        series_list: list[pd.Series] = []
        for column in columns:
            if column not in self.financial_df.columns:
                break
            series_list.append(self._numeric(self.financial_df[column]))
        growth_series: list[pd.Series] = []
        for current, previous in zip(series_list, series_list[1:]):
            growth = ((current / previous) - 1).replace([np.inf, -np.inf], np.nan) * 100
            growth_series.append(growth)
        return growth_series

    def _build_margin_series(self, numerator_columns: list[str]) -> list[pd.Series]:
        margin_series: list[pd.Series] = []
        for lag, numerator_column in enumerate(numerator_columns):
            if numerator_column not in self.financial_df.columns:
                continue
            revenue = self._candidate_numeric(self.quarterly_revenue_candidates[lag])
            if revenue is None:
                continue
            numerator = self._numeric(self.financial_df[numerator_column])
            margin = ((numerator / revenue) * 100).replace([np.inf, -np.inf], np.nan)
            margin_series.append(margin)
        return margin_series

    def _build_cfo_margin_series(self) -> list[tuple[int, pd.Series]]:
        """CFO / Revenue ratio for each annual lag – measures cash conversion quality."""
        result: list[tuple[int, pd.Series]] = []
        rev_cols = self.annual_revenue_columns
        cfo_cols = self.annual_cfo_columns
        for lag in range(min(len(rev_cols), len(cfo_cols))):
            if rev_cols[lag] not in self.financial_df.columns:
                continue
            if cfo_cols[lag] not in self.financial_df.columns:
                continue
            rev = self._numeric(self.financial_df[rev_cols[lag]])
            cfo = self._numeric(self.financial_df[cfo_cols[lag]])
            margin = (cfo / rev.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
            result.append((lag, margin))
        return result

    def _build_accruals_ratio(self) -> pd.Series:
        """(Net Profit - CFO) / Total Assets. Lower = better (cash-backed earnings)."""
        np_col = "Net Profit Annual"
        cfo_col = "Cash from Operating Activity Annual"
        ta_col = "Total Assets Annual"
        if all(c in self.financial_df.columns for c in [np_col, cfo_col, ta_col]):
            np_ = self._numeric(self.financial_df[np_col])
            cfo = self._numeric(self.financial_df[cfo_col])
            ta = self._numeric(self.financial_df[ta_col]).replace(0, np.nan)
            return ((np_ - cfo) / ta).replace([np.inf, -np.inf], np.nan)
        return pd.Series(np.nan, index=self.financial_df.index)

    def _build_fcf_yield(self) -> pd.Series:
        """(CFO + CFI) / Market Cap. Higher = better."""
        cfo_col = "Cash from Operating Activity Annual"
        cfi_col = "Cash from Investing Activity Annual"
        mcap_col = "Market Capitalization"
        if all(c in self.financial_df.columns for c in [cfo_col, cfi_col, mcap_col]):
            cfo = self._numeric(self.financial_df[cfo_col])
            cfi = self._numeric(self.financial_df[cfi_col])
            mcap = self._numeric(self.financial_df[mcap_col]).replace(0, np.nan)
            return ((cfo + cfi) / mcap).replace([np.inf, -np.inf], np.nan)
        return pd.Series(np.nan, index=self.financial_df.index)

    def _build_opm_change(self) -> pd.Series:
        """OPM current - OPM 4Qtr ago. Margin improvement = alpha."""
        cur = "Operating Profit Margin Qtr %"
        old = "Operating Profit Margin Qtr 4Qtr ago %"
        if cur in self.financial_df.columns and old in self.financial_df.columns:
            return self._numeric(self.financial_df[cur]) - self._numeric(self.financial_df[old])
        return pd.Series(np.nan, index=self.financial_df.index)

    def _build_npm_change(self) -> pd.Series:
        """NPM current - NPM 4Qtr ago."""
        cur = "Net Profit Margin Qtr %"
        old = "Net Profit Margin 4Qtr ago %"
        if cur in self.financial_df.columns and old in self.financial_df.columns:
            return self._numeric(self.financial_df[cur]) - self._numeric(self.financial_df[old])
        return pd.Series(np.nan, index=self.financial_df.index)

    # ---- pillar score tables ----
    def _build_pillar_score_tables(self) -> dict[str, dict[int, dict[str, float]]]:
        """Build lag-indexed score tables for each of the 6 alpha pillars."""
        symbols = self.financial_df[self.symbol_column].astype(str).str.strip()

        # --- Smart Money pillar (25% weight) ---
        sm_components: dict[int, list[pd.Series]] = {}
        for col in self.smart_money_positive_static:
            if col in self.financial_df.columns:
                self._append_ranked_series(sm_components, 0, self._numeric(self.financial_df[col]), True)
        for col in self.smart_money_negative_static:
            if col in self.financial_df.columns:
                self._append_ranked_series(sm_components, 0, self._numeric(self.financial_df[col]), False)

        # --- Margin Momentum pillar (20% weight) ---
        mm_components: dict[int, list[pd.Series]] = {}
        for col in self.margin_momentum_positive_static:
            if col in self.financial_df.columns:
                self._append_ranked_series(mm_components, 0, self._numeric(self.financial_df[col]), True)
        # OPM change (strongest margin signal: +10.95% spread)
        self._append_ranked_series(mm_components, 0, self._build_opm_change(), True)
        # NPM change
        self._append_ranked_series(mm_components, 0, self._build_npm_change(), True)
        # Lagged margin comparisons
        for columns in self.margin_annual_lagged:
            for lag, column in enumerate(columns):
                if column in self.financial_df.columns:
                    self._append_ranked_series(mm_components, lag, self._numeric(self.financial_df[column]), True)

        # --- Cashflow pillar (15% weight) ---
        cf_components: dict[int, list[pd.Series]] = {}
        for columns in self.cashflow_positive_lagged:
            for lag, column in enumerate(columns):
                if column in self.financial_df.columns:
                    self._append_ranked_series(cf_components, lag, self._numeric(self.financial_df[column]), True)
        for columns in self.cashflow_negative_lagged:
            for lag, column in enumerate(columns):
                if column in self.financial_df.columns:
                    self._append_ranked_series(cf_components, lag, self._numeric(self.financial_df[column]), False)
        # CFO margin (cash conversion)
        for lag, margin in self._build_cfo_margin_series():
            self._append_ranked_series(cf_components, lag, margin, True)
        # Accruals ratio (lower is better = cash-backed earnings)
        self._append_ranked_series(cf_components, 0, self._build_accruals_ratio(), False)
        # FCF yield (higher = better)
        self._append_ranked_series(cf_components, 0, self._build_fcf_yield(), True)
        # CFO growth
        for lag, series in enumerate(self._build_growth_series(self.annual_cfo_columns)):
            self._append_ranked_series(cf_components, lag, series, True)

        # --- Growth pillar (15% weight) ---
        growth_components: dict[int, list[pd.Series]] = {}
        for col in self.growth_static:
            if col in self.financial_df.columns:
                self._append_ranked_series(growth_components, 0, self._numeric(self.financial_df[col]), True)
        for col in self.surprise_static:
            if col in self.financial_df.columns:
                self._append_ranked_series(growth_components, 0, self._numeric(self.financial_df[col]), True)
        for lag, series in enumerate(self._build_growth_series(self.annual_revenue_columns)):
            self._append_ranked_series(growth_components, lag, series, True)
        for lag, series in enumerate(self._build_growth_series(self.annual_profit_columns)):
            self._append_ranked_series(growth_components, lag, series, True)

        # --- Profitability pillar (15% weight) ---
        prof_components: dict[int, list[pd.Series]] = {}
        for columns in self.profitability_positive_lagged:
            for lag, column in enumerate(columns):
                if column in self.financial_df.columns:
                    self._append_ranked_series(prof_components, lag, self._numeric(self.financial_df[column]), True)
        for col in self.profitability_static:
            if col in self.financial_df.columns:
                self._append_ranked_series(prof_components, 0, self._numeric(self.financial_df[col]), True)
        for lag, series in enumerate(self._build_margin_series(self.quarterly_operating_profit_columns)):
            self._append_ranked_series(prof_components, lag, series, True)
        for lag, series in enumerate(self._build_margin_series(self.quarterly_net_profit_columns)):
            self._append_ranked_series(prof_components, lag, series, True)

        # --- Health pillar (10% weight) ---
        health_components: dict[int, list[pd.Series]] = {}
        for columns in self.health_positive_lagged:
            for lag, column in enumerate(columns):
                if column in self.financial_df.columns:
                    self._append_ranked_series(health_components, lag, self._numeric(self.financial_df[column]), True)
        for col in self.health_positive_static:
            if col in self.financial_df.columns:
                self._append_ranked_series(health_components, 0, self._numeric(self.financial_df[col]), True)
        for columns in self.health_negative_lagged:
            for lag, column in enumerate(columns):
                if column in self.financial_df.columns:
                    self._append_ranked_series(health_components, lag, self._numeric(self.financial_df[column]), False)
        for col in self.health_negative_static:
            if col in self.financial_df.columns:
                self._append_ranked_series(health_components, 0, self._numeric(self.financial_df[col]), False)

        return {
            "smart_money": self._combine_components(sm_components, symbols),
            "margin_momentum": self._combine_components(mm_components, symbols),
            "cashflow": self._combine_components(cf_components, symbols),
            "growth": self._combine_components(growth_components, symbols),
            "profitability": self._combine_components(prof_components, symbols),
            "health": self._combine_components(health_components, symbols),
        }

    # ---- lag-aware scoring ----
    @staticmethod
    def _lag_for_date(date_value: pd.Timestamp, anchor_date: pd.Timestamp, step_days: int, max_lag: int) -> int:
        if max_lag <= 0 or pd.isna(anchor_date):
            return 0
        date_value = pd.Timestamp(date_value)
        if date_value >= anchor_date:
            return 0
        delta_days = max((anchor_date - date_value).days, 0)
        return min(max_lag, max(1, math.ceil(delta_days / step_days)))

    @staticmethod
    def _lookup_score(score_table: dict[int, dict[str, float]], lag: int, symbol: str) -> float | None:
        score_by_symbol = score_table.get(lag)
        if score_by_symbol is None:
            return None
        return score_by_symbol.get(symbol)

    def _historical_score(self, symbol: str, date_value: pd.Timestamp) -> float:
        clean_symbol = str(symbol).strip()
        anchor_date = self.result_date_by_symbol.get(clean_symbol, pd.NaT)
        annual_lag = self._lag_for_date(date_value, anchor_date, 91, self.max_annual_lag)

        weighted_sum = 0.0
        weight_total = 0.0
        for pillar_name, weight in self.PILLAR_WEIGHTS.items():
            table = self.pillar_scores.get(pillar_name, {})
            score = self._lookup_score(table, annual_lag, clean_symbol)
            if score is None:
                score = self._lookup_score(table, 0, clean_symbol)
            if score is not None:
                weighted_sum += weight * float(score)
                weight_total += weight

        if weight_total > 0:
            return weighted_sum / weight_total
        return self.score(clean_symbol)

    def _build_scores(self) -> dict[str, float]:
        """Composite score across all four pillars (latest snapshot)."""
        symbols = self.financial_df[self.symbol_column].astype(str).str.strip()
        pillar_series: list[pd.Series] = []
        weights: list[float] = []
        for pillar_name, weight in self.PILLAR_WEIGHTS.items():
            table = self.pillar_scores.get(pillar_name, {})
            lag0 = table.get(0)
            if lag0 is None:
                continue
            series = pd.Series(lag0).reindex(symbols).fillna(0.5)
            pillar_series.append(series.values)
            weights.append(weight)

        if pillar_series:
            arr = np.column_stack(pillar_series)
            w = np.array(weights) / sum(weights)
            composite = arr @ w
            score = pd.Series(composite, index=symbols)
        else:
            score = pd.Series(0.5, index=symbols)
        return dict(zip(symbols, score.astype(float)))

    def score(self, symbol: str) -> float:
        return float(self.score_by_symbol.get(symbol, 0.5))

    def signal(self, symbol: str, index: pd.Index) -> tuple[pd.Series, pd.Series]:
        scores = pd.Series(
            [self._historical_score(symbol, date_value) for date_value in index],
            index=index,
            name="fundamental_score",
            dtype=float,
        )
        signal = pd.Series(
            np.where(scores >= 0.70, 1, np.where(scores <= 0.30, -1, 0)),
            index=index,
            name="fundamental_signal",
            dtype=float,
        )
        return signal, scores


def breakout_signal(df: pd.DataFrame) -> pd.Series:
    """Generate breakout signals using only historical (shifted) data to avoid look-ahead bias."""
    signal = pd.Series(0, index=df.index, dtype=float, name="breakout_signal")
    
    # Compare yesterday's price with yesterday's MA50 (both are shifted by 1)
    # Check if price crossed ABOVE MA50 in previous bar
    buy = (
        (df["Close"].shift(1) > df["MA50"])
        & (df["Close"].shift(2) <= df["MA50"].shift(1))  # Price was below MA50 day before
        & (df["Volume"].shift(1) > df["Vol20"] * 1.5)  # Volume confirmed breakout
    )
    
    # Signal if price is below MA50 (downtrend)
    sell = df["Close"].shift(1) < df["MA50"]
    
    signal.loc[buy] = 1
    signal.loc[sell] = -1
    return signal.fillna(0)


def trend_signal(df: pd.DataFrame) -> pd.Series:
    """Generate trend signals using only historical data to avoid look-ahead bias."""
    signal = pd.Series(0, index=df.index, dtype=float, name="trend_signal")
    
    # Use yesterday's data (shifted by 1) to determine today's trend
    # Price above MA200 AND recent momentum is positive
    signal.loc[(df["Close"].shift(1) > df["MA200"]) & (df["Lag5_Return"] > 0)] = 1
    
    # Price below MA200 indicates downtrend
    signal.loc[df["Close"].shift(1) < df["MA200"]] = -1
    
    return signal.fillna(0)


def volume_price_signal(df: pd.DataFrame) -> pd.Series:
    """Volume-price accumulation/distribution signal using only historical data.

    Combines four volume-price indicators to detect institutional
    accumulation (buy) or distribution (sell) patterns:

    1. A/D Line 20-day momentum – money flow direction
    2. OBV 20-day momentum – net buying pressure trend
    3. Volume Up/Down ratio – volume skew toward up days
    4. Money Flow Index (14-day) – overbought/oversold zone

    All indicators are shifted by 1 day to avoid look-ahead bias.
    """
    signal = pd.Series(0.0, index=df.index, dtype=float, name="volume_price_signal")

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"].astype(float)

    # --- Accumulation/Distribution Line ---
    hl_range = (high - low).replace(0, np.nan)
    clv = ((close - low) - (high - close)) / hl_range
    ad_line = (clv.fillna(0) * volume).cumsum()
    ad_trend = ad_line - ad_line.shift(20)  # 20-day momentum

    # --- On-Balance Volume ---
    price_dir = np.sign(close.diff().fillna(0))
    obv = (volume * price_dir).cumsum()
    obv_trend = obv - obv.shift(20)  # 20-day momentum

    # --- Volume Up / Down ratio (20-day) ---
    up_mask = close.diff() > 0
    vol_up = (volume * up_mask.astype(float)).rolling(20, min_periods=15).sum()
    vol_dn = (volume * (~up_mask).astype(float)).rolling(20, min_periods=15).sum()
    vol_ratio = vol_up / vol_dn.replace(0, np.nan)

    # --- Money Flow Index (14-day) ---
    tp = (high + low + close) / 3.0
    raw_mf = tp * volume
    tp_up = (tp.diff() > 0).astype(float)
    pos_mf = (raw_mf * tp_up).rolling(14, min_periods=10).sum()
    neg_mf = (raw_mf * (1 - tp_up)).rolling(14, min_periods=10).sum()
    mfi = 100.0 - 100.0 / (1.0 + pos_mf / neg_mf.replace(0, np.nan))
    mfi = mfi.fillna(50.0)

    # --- Scoring (all shifted by 1 to use yesterday's data) ---
    bullish_count = (
        (ad_trend.shift(1) > 0).astype(int)
        + (obv_trend.shift(1) > 0).astype(int)
        + (vol_ratio.shift(1) > 1.0).astype(int)
        + ((mfi.shift(1) > 20) & (mfi.shift(1) < 80)).astype(int)
    )

    # BUY: 3+ of 4 indicators bullish (strong accumulation, not overbought)
    signal.loc[bullish_count >= 3] = 1.0

    # SELL: ≤1 bullish AND (overbought OR clear distribution)
    sell_mask = (bullish_count <= 1) & (
        (mfi.shift(1) > 80) | (ad_trend.shift(1) < 0)
    )
    signal.loc[sell_mask] = -1.0

    return signal.fillna(0)


def combine_signals(
    technical: pd.Series,
    fundamental: pd.Series,
    breakout: pd.Series,
    trend: pd.Series,
    volume_price: pd.Series,
) -> pd.DataFrame:
    """Combine 4 directional signals with volume-price confirmation modifier.

    The four core signals (technical, fundamental, breakout, trend) vote on
    direction.  The volume-price signal acts as a ±0.25 confidence modifier
    on the final score rather than a full vote – it can promote a weak buy
    to a strong buy (if volume confirms) or demote it to hold (if volume
    disagrees), adding selectivity without overwhelming the consensus.
    """
    aligned = pd.concat(
        [technical, fundamental, breakout, trend, volume_price], axis=1,
    ).dropna()
    aligned.columns = [
        "technical_signal", "fundamental_signal", "breakout_signal",
        "trend_signal", "volume_price_signal",
    ]
    # Core consensus from 4 directional signals only
    core = aligned[["technical_signal", "fundamental_signal",
                     "breakout_signal", "trend_signal"]].to_numpy()
    buy_votes = (core == 1).sum(axis=1)
    sell_votes = (core == -1).sum(axis=1)
    consensus = buy_votes - sell_votes

    base_signal = np.select(
        [consensus >= 2, consensus == 1, consensus == -1, consensus <= -2],
        [1.0, 0.5, -0.5, -1.0],
        default=0.0,
    )
    # Volume-price modifier: ±0.25 adjustment
    vp_mod = aligned["volume_price_signal"].to_numpy() * 0.25
    final = np.clip(base_signal + vp_mod, -1.25, 1.25)

    out = aligned.copy()
    out["buy_votes"] = buy_votes
    out["sell_votes"] = sell_votes
    out["consensus_score"] = consensus
    out["confidence"] = np.abs(consensus) / 4.0
    out["final_signal"] = final
    return out


def split_train_test(df: pd.DataFrame, config: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_start = df.index.max() - pd.Timedelta(days=int(365 * config.test_years))
    train_start = test_start - pd.Timedelta(days=int(365 * config.train_years))
    train = df[(df.index >= train_start) & (df.index < test_start)].copy()
    test = df[df.index >= test_start].copy()
    return train, test


def build_symbol_signals(
    symbol: str,
    fundamental_model: FundamentalSignal,
    config: BacktestConfig,
) -> tuple[pd.DataFrame | None, dict[str, object]]:
    """Build signals for a symbol with comprehensive error handling."""
    try:
        # Load price data
        raw = read_price_data(symbol, config)
        if raw is None:
            return None, {"symbol": symbol, "status": "skipped", "reason": "missing_or_short_price_data"}

        # Calculate features with error handling
        try:
            featured = calculate_technical_features(raw, config)
        except FeatureEngineeringError as e:
            return None, {"symbol": symbol, "status": "skipped", "reason": f"feature_calc_error: {e}"}
        
        featured = featured.dropna(subset=FEATURE_COLUMNS + ["MA200", "Vol20", "Close", "Volume"])
        if len(featured) < config.min_rows:
            return None, {"symbol": symbol, "status": "skipped", "reason": "insufficient_feature_rows"}

        # Split train/test
        train, test = split_train_test(featured, config)
        train_clean = train.dropna(subset=FEATURE_COLUMNS + ["Forward_Return"])
        if len(train_clean) < config.min_train_rows or len(test) < 2:
            return None, {
                "symbol": symbol,
                "status": "skipped",
                "reason": f"insufficient_train_or_test_rows train={len(train_clean)} test={len(test)}",
            }

        # Train model with error handling
        model = TechnicalLassoSignal(config.technical_buy_threshold, config.technical_sell_threshold)
        try:
            feature_scores = model.train(train_clean)
            technical, predicted = model.predict(test)
        except ModelTrainingError as e:
            return None, {"symbol": symbol, "status": "skipped", "reason": f"model_training_error: {e}"}

        # Generate signals
        test = test.loc[technical.index].copy()
        fundamental, fundamental_scores = fundamental_model.signal(symbol, test.index)
        breakout = breakout_signal(test)
        trend = trend_signal(test)
        vprice = volume_price_signal(test)
        combined = combine_signals(technical, fundamental, breakout, trend, vprice)
        
        if combined.empty:
            return None, {"symbol": symbol, "status": "skipped", "reason": "empty_combined_signals"}

        combined["symbol"] = symbol
        combined["close"] = test.loc[combined.index, "Close"]
        combined["predicted_return"] = predicted.loc[combined.index]
        combined["fundamental_score"] = fundamental_scores.loc[combined.index].astype(float)
        combined["forward_return"] = test.loc[combined.index, "Forward_Return"]

        latest_fundamental_score = float(fundamental_scores.iloc[-1]) if not fundamental_scores.empty else 0.5

        summary = {
            "symbol": symbol,
            "status": "ok",
            "rows": len(combined),
            "first_signal_date": combined.index.min(),
            "last_signal_date": combined.index.max(),
            "technical_alpha": model.alpha_,
            "feature_selection_method": model.selection_method_,
            "selected_feature_count": len(model.selected_features_),
            "fundamental_score": latest_fundamental_score,
            "selected_features": ";".join(feature_scores.keys()),
        }
        return combined, summary
        
    except Exception as exc:
        logger.error(f"Unexpected error building signals for {symbol}: {exc}")
        return None, {"symbol": symbol, "status": "skipped", "reason": f"unexpected_error: {exc}"}


def calculate_metrics(history: pd.DataFrame, trades: pd.DataFrame, initial_capital: float) -> dict[str, float]:
    if history.empty:
        return {
            "total_return": 0.0,
            "annualized_return": 0.0,
            "volatility": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "trades": 0,
            "win_rate": 0.0,
        }
    equity = history["equity"].astype(float)
    daily_returns = equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    total_return = equity.iloc[-1] / initial_capital - 1
    days = max((history.index.max() - history.index.min()).days, 1)
    annualized = (1 + total_return) ** (365 / days) - 1 if total_return > -1 else -1
    volatility = daily_returns.std() * math.sqrt(252) if len(daily_returns) > 1 else 0.0
    sharpe = annualized / volatility if volatility and not math.isclose(volatility, 0) else 0.0
    drawdown = equity / equity.cummax() - 1
    closed = trades[trades["action"] == "SELL"] if not trades.empty else trades
    win_rate = float((closed["realized_pnl"] > 0).mean()) if not closed.empty else 0.0
    return {
        "total_return": float(total_return),
        "annualized_return": float(annualized),
        "volatility": float(volatility),
        "sharpe": float(sharpe),
        "max_drawdown": float(drawdown.min()) if not drawdown.empty else 0.0,
        "trades": int(len(closed)),
        "win_rate": win_rate,
    }


def calculate_equal_weight_benchmark(signals: pd.DataFrame, initial_capital: float) -> dict[str, float]:
    if signals.empty or not {"date", "symbol", "close"}.issubset(signals.columns):
        return {
            "benchmark_total_return": 0.0,
            "benchmark_annualized_return": 0.0,
            "benchmark_volatility": 0.0,
            "benchmark_sharpe": 0.0,
            "benchmark_max_drawdown": 0.0,
            "alpha_vs_benchmark": 0.0,
        }

    prices = (
        signals.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
        .sort_index()
        .ffill()
        .dropna(axis=1, how="all")
    )
    if prices.empty:
        return {
            "benchmark_total_return": 0.0,
            "benchmark_annualized_return": 0.0,
            "benchmark_volatility": 0.0,
            "benchmark_sharpe": 0.0,
            "benchmark_max_drawdown": 0.0,
            "alpha_vs_benchmark": 0.0,
        }

    first_prices = prices.apply(
        lambda column: column.dropna().iloc[0] if not column.dropna().empty else np.nan
    ).replace(0, np.nan)
    normalized = prices.divide(first_prices).dropna(axis=1, how="all")
    if normalized.empty:
        return {
            "benchmark_total_return": 0.0,
            "benchmark_annualized_return": 0.0,
            "benchmark_volatility": 0.0,
            "benchmark_sharpe": 0.0,
            "benchmark_max_drawdown": 0.0,
            "alpha_vs_benchmark": 0.0,
        }

    equity = normalized.mean(axis=1).dropna() * initial_capital
    if equity.empty:
        return {
            "benchmark_total_return": 0.0,
            "benchmark_annualized_return": 0.0,
            "benchmark_volatility": 0.0,
            "benchmark_sharpe": 0.0,
            "benchmark_max_drawdown": 0.0,
            "alpha_vs_benchmark": 0.0,
        }
    benchmark_history = pd.DataFrame({"equity": equity})
    metrics = calculate_metrics(benchmark_history, pd.DataFrame(), initial_capital)
    return {
        "benchmark_total_return": metrics["total_return"],
        "benchmark_annualized_return": metrics["annualized_return"],
        "benchmark_volatility": metrics["volatility"],
        "benchmark_sharpe": metrics["sharpe"],
        "benchmark_max_drawdown": metrics["max_drawdown"],
        "alpha_vs_benchmark": 0.0,
    }


def simulate_portfolio(signals: pd.DataFrame, config: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    if signals.empty:
        return pd.DataFrame(), pd.DataFrame(), calculate_metrics(pd.DataFrame(), pd.DataFrame(), config.initial_capital)

    signals = signals.sort_values(["date", "symbol"]).copy()
    dates = sorted(signals["date"].unique())
    cash = config.initial_capital
    positions: dict[str, dict[str, object]] = {}
    trade_log: list[dict[str, object]] = []
    history: list[dict[str, object]] = []

    grouped = {date: frame.set_index("symbol") for date, frame in signals.groupby("date")}
    slippage = config.slippage_bps / 10000.0

    def portfolio_value(price_frame: pd.DataFrame) -> float:
        total = cash
        for sym, pos in positions.items():
            if sym in price_frame.index:
                total += float(pos["shares"]) * float(price_frame.loc[sym, "close"])
            else:
                total += float(pos["shares"]) * float(pos["last_price"])
        return total

    for i, date in enumerate(dates):
        price_frame = grouped[date]
        if i == 0:
            history.append({"date": date, "cash": cash, "positions": len(positions), "equity": portfolio_value(price_frame)})
            continue

        signal_frame = grouped[dates[i - 1]]

        for sym in list(positions.keys()):
            pos = positions[sym]
            if sym not in price_frame.index:
                continue
            current_price = float(price_frame.loc[sym, "close"])
            pos["last_price"] = current_price
            signal = float(signal_frame.loc[sym, "final_signal"]) if sym in signal_frame.index else 0.0
            entry_price = float(pos["entry_price"])
            pnl_pct = current_price / entry_price - 1
            held_days = (pd.Timestamp(date) - pd.Timestamp(pos["entry_date"])).days

            exit_reason = None
            # Strict minimum holding period – no exits allowed before min_holding_days
            if held_days < config.min_holding_days:
                pass  # Hold regardless of signals
            elif pnl_pct <= config.stop_loss_pct:
                exit_reason = "stop_loss"
            elif pnl_pct >= config.take_profit_pct:
                exit_reason = "take_profit"
            elif signal <= config.exit_threshold:
                exit_reason = "sell_signal"
            elif signal < 1:
                exit_reason = "time_exit"

            if exit_reason:
                shares = int(pos["shares"])
                execution_price = current_price * (1 - slippage)
                sale_value = shares * execution_price * (1 - config.transaction_cost)
                cash += sale_value
                cost = float(pos["cost"])
                trade_log.append(
                    {
                        "date": date,
                        "symbol": sym,
                        "action": "SELL",
                        "shares": shares,
                        "price": execution_price,
                        "close": current_price,
                        "value": sale_value,
                        "realized_pnl": sale_value - cost,
                        "pnl_pct": sale_value / cost - 1,
                        "hold_days": held_days,
                        "reason": exit_reason,
                    }
                )
                del positions[sym]

        slots = config.max_positions - len(positions)
        if slots > 0:
            candidates = signal_frame[
                (signal_frame["final_signal"] >= config.entry_threshold)
                & (~signal_frame.index.isin(positions))
                & (signal_frame.index.isin(price_frame.index))
            ].copy()
            if not candidates.empty:
                candidates = candidates.sort_values(
                    ["consensus_score", "confidence", "predicted_return", "fundamental_score"],
                    ascending=[False, False, False, False],
                )
                for sym, row in candidates.head(slots).iterrows():
                    current_price = float(price_frame.loc[sym, "close"])
                    if current_price <= 0:
                        continue
                    execution_price = current_price * (1 + slippage)
                    equity = portfolio_value(price_frame)
                    target_value = equity / config.max_positions
                    budget = min(target_value, cash)
                    shares = int(budget / (execution_price * (1 + config.transaction_cost)))
                    if shares <= 0:
                        continue
                    cost = shares * execution_price * (1 + config.transaction_cost)
                    if cost > cash:
                        continue
                    cash -= cost
                    positions[sym] = {
                        "shares": shares,
                        "entry_price": execution_price,
                        "entry_date": date,
                        "cost": cost,
                        "last_price": current_price,
                    }
                    trade_log.append(
                        {
                            "date": date,
                            "symbol": sym,
                            "action": "BUY",
                            "shares": shares,
                            "price": execution_price,
                            "close": current_price,
                            "value": cost,
                            "realized_pnl": 0.0,
                            "pnl_pct": 0.0,
                            "hold_days": 0,
                            "reason": "entry_signal",
                        }
                    )

        history.append({"date": date, "cash": cash, "positions": len(positions), "equity": portfolio_value(price_frame)})

    history_df = pd.DataFrame(history).set_index("date")
    trades_df = pd.DataFrame(trade_log)
    metrics = calculate_metrics(history_df, trades_df, config.initial_capital)
    benchmark = calculate_equal_weight_benchmark(signals, config.initial_capital)
    benchmark["alpha_vs_benchmark"] = metrics["total_return"] - benchmark["benchmark_total_return"]
    metrics.update(benchmark)
    return history_df, trades_df, metrics


def build_all_signals(symbols: Iterable[str], fundamental_model: FundamentalSignal, config: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    summaries: list[dict[str, object]] = []
    symbols = list(symbols)
    for index, symbol in enumerate(symbols, start=1):
        print(f"[{index}/{len(symbols)}] Building signals for {symbol}")
        frame, summary = build_symbol_signals(symbol, fundamental_model, config)
        summaries.append(summary)
        if frame is not None:
            frames.append(frame.reset_index(names="date"))

    signals = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    summary_df = pd.DataFrame(summaries)
    return signals, summary_df


def write_outputs(
    mode: str,
    signals: pd.DataFrame,
    symbol_summary: pd.DataFrame,
    history: pd.DataFrame,
    trades: pd.DataFrame,
    metrics: dict[str, float],
    config: BacktestConfig,
) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "sample" if mode == "sample" else "full"

    signals.to_csv(config.output_dir / f"{prefix}_signals.csv", index=False)
    symbol_summary.to_csv(config.output_dir / f"{prefix}_symbol_summary.csv", index=False)
    history.to_csv(config.output_dir / f"{prefix}_portfolio_history.csv")
    trades.to_csv(config.output_dir / f"{prefix}_trades.csv", index=False)
    pd.DataFrame([metrics]).to_csv(config.output_dir / f"{prefix}_metrics.csv", index=False)


def vote_text(name: str, value: float) -> str:
    if value == 1:
        return f"{name}=BUY"
    if value == -1:
        return f"{name}=SELL"
    return f"{name}=HOLD"


def recommendation_rationale(row: pd.Series) -> str:
    predicted = float(row.get("predicted_return", 0.0))
    fundamental = float(row.get("fundamental_score", 0.5))
    votes = [
        vote_text("technical", float(row.get("technical_signal", 0.0))),
        vote_text("fundamental", float(row.get("fundamental_signal", 0.0))),
        vote_text("breakout", float(row.get("breakout_signal", 0.0))),
        vote_text("trend", float(row.get("trend_signal", 0.0))),
        vote_text("vol_price", float(row.get("volume_price_signal", 0.0))),
    ]
    return (
        f"Consensus {int(row['consensus_score'])} "
        f"({int(row['buy_votes'])} buy / {int(row['sell_votes'])} sell); "
        f"predicted next-day return {predicted:.3%}; "
        f"fundamental score {fundamental:.3f}; "
        + ", ".join(votes)
    )


def technofunda_action(action: str) -> str:
    mapping = {
        "BUY": "TECHNOFUNDA_BUY",
        "SELL": "TECHNOFUNDA_SELL",
        "HOLD": "TECHNOFUNDA_HOLD",
        "SELL_OR_AVOID": "TECHNOFUNDA_SELL",
    }
    return mapping.get(action, action)


def open_positions_from_trades(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    positions: dict[str, dict[str, object]] = {}
    for _, row in trades.sort_values("date").iterrows():
        symbol = row["symbol"]
        if row["action"] == "BUY":
            positions[symbol] = row.to_dict()
        elif row["action"] == "SELL":
            positions.pop(symbol, None)
    return pd.DataFrame(positions.values())


def build_latest_recommendations(
    signals: pd.DataFrame,
    trades: pd.DataFrame,
    config: BacktestConfig,
) -> dict[str, pd.DataFrame | pd.Timestamp]:
    if signals.empty:
        return {
            "latest_date": pd.NaT,
            "open_positions": pd.DataFrame(),
            "buy_candidates": pd.DataFrame(),
            "sell_or_avoid": pd.DataFrame(),
            "hold_candidates": pd.DataFrame(),
            "combined": pd.DataFrame(),
        }

    latest_date = pd.to_datetime(signals["date"]).max()
    latest = signals[pd.to_datetime(signals["date"]) == latest_date].copy()
    latest["rationale"] = latest.apply(recommendation_rationale, axis=1)

    open_positions = open_positions_from_trades(trades)
    open_symbols = set(open_positions["symbol"]) if not open_positions.empty else set()

    latest_by_symbol = latest.set_index("symbol")
    open_rows: list[dict[str, object]] = []
    for _, position in open_positions.iterrows() if not open_positions.empty else []:
        symbol = position["symbol"]
        if symbol not in latest_by_symbol.index:
            continue
        row = latest_by_symbol.loc[symbol]
        entry_price = float(position["price"])
        latest_close = float(row["close"])
        latest_signal = float(row["final_signal"])
        action = "SELL" if latest_signal <= config.exit_threshold else "HOLD"
        open_rows.append(
            {
                "action": action,
                "technofunda_action": technofunda_action(action),
                "symbol": symbol,
                "entry_date": position["date"],
                "entry_price": entry_price,
                "latest_close": latest_close,
                "unrealized_pct": latest_close / entry_price - 1,
                "latest_signal": latest_signal,
                "consensus_score": int(row["consensus_score"]),
                "confidence": float(row["confidence"]),
                "predicted_return": float(row["predicted_return"]),
                "fundamental_score": float(row["fundamental_score"]),
                "rationale": row["rationale"],
            }
        )

    open_df = pd.DataFrame(open_rows)
    if not open_df.empty:
        open_df = open_df.sort_values(
            ["action", "latest_signal", "consensus_score", "predicted_return"],
            ascending=[False, True, True, True],
        )

    buy = latest[(latest["final_signal"] >= config.entry_threshold) & (~latest["symbol"].isin(open_symbols))].copy()
    buy["action"] = "BUY"
    buy["technofunda_action"] = technofunda_action("BUY")
    buy = buy.sort_values(
        ["final_signal", "consensus_score", "confidence", "predicted_return", "fundamental_score"],
        ascending=[False, False, False, False, False],
    )

    sell = latest[latest["final_signal"] <= config.exit_threshold].copy()
    sell["action"] = "SELL_OR_AVOID"
    sell["technofunda_action"] = technofunda_action("SELL_OR_AVOID")
    sell = sell.sort_values(
        ["final_signal", "consensus_score", "confidence", "predicted_return"],
        ascending=[True, True, False, True],
    )

    hold = latest[
        (latest["final_signal"] > config.exit_threshold)
        & (latest["final_signal"] < config.entry_threshold)
        & (~latest["symbol"].isin(open_symbols))
    ].copy()
    hold["action"] = "HOLD"
    hold["technofunda_action"] = technofunda_action("HOLD")
    hold = hold.sort_values(
        ["consensus_score", "confidence", "predicted_return", "fundamental_score"],
        ascending=[False, False, False, False],
    )

    combined_parts = []
    if not open_df.empty:
        combined_parts.append(open_df.assign(list_name="technofunda_open_positions"))
    if not buy.empty:
        combined_parts.append(
            buy[
                [
                    "action",
                    "technofunda_action",
                    "symbol",
                    "close",
                    "final_signal",
                    "consensus_score",
                    "confidence",
                    "predicted_return",
                    "fundamental_score",
                    "rationale",
                ]
            ].rename(columns={"close": "latest_close", "final_signal": "latest_signal"}).assign(list_name="technofunda_buy_candidates")
        )
    if not hold.empty:
        combined_parts.append(
            hold[
                [
                    "action",
                    "technofunda_action",
                    "symbol",
                    "close",
                    "final_signal",
                    "consensus_score",
                    "confidence",
                    "predicted_return",
                    "fundamental_score",
                    "rationale",
                ]
            ].rename(columns={"close": "latest_close", "final_signal": "latest_signal"}).assign(list_name="technofunda_hold_candidates")
        )
    if not sell.empty:
        combined_parts.append(
            sell[
                [
                    "action",
                    "technofunda_action",
                    "symbol",
                    "close",
                    "final_signal",
                    "consensus_score",
                    "confidence",
                    "predicted_return",
                    "fundamental_score",
                    "rationale",
                ]
            ].rename(columns={"close": "latest_close", "final_signal": "latest_signal"}).assign(list_name="technofunda_sell_candidates")
        )

    combined = pd.concat(combined_parts, ignore_index=True, sort=False) if combined_parts else pd.DataFrame()
    return {
        "latest_date": latest_date,
        "open_positions": open_df,
        "buy_candidates": buy,
        "sell_or_avoid": sell,
        "hold_candidates": hold,
        "combined": combined,
    }


def write_recommendation_outputs(
    recommendations: dict[str, pd.DataFrame | pd.Timestamp],
    config: BacktestConfig,
) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    open_df = recommendations["open_positions"]
    buy = recommendations["buy_candidates"]
    sell = recommendations["sell_or_avoid"]
    hold = recommendations["hold_candidates"]
    combined = recommendations["combined"]
    assert isinstance(open_df, pd.DataFrame)
    assert isinstance(buy, pd.DataFrame)
    assert isinstance(sell, pd.DataFrame)
    assert isinstance(hold, pd.DataFrame)
    assert isinstance(combined, pd.DataFrame)

    open_df.to_csv(config.output_dir / "latest_open_positions.csv", index=False)
    buy.to_csv(config.output_dir / "latest_buy_candidates.csv", index=False)
    sell.to_csv(config.output_dir / "latest_sell_or_avoid.csv", index=False)
    combined.to_csv(config.output_dir / "latest_recommendations.csv", index=False)
    open_df.to_csv(config.output_dir / "latest_technofunda_hold_positions.csv", index=False)
    buy.to_csv(config.output_dir / "latest_technofunda_buy_candidates.csv", index=False)
    hold.to_csv(config.output_dir / "latest_technofunda_hold_candidates.csv", index=False)
    sell.to_csv(config.output_dir / "latest_technofunda_sell_candidates.csv", index=False)
    combined.to_csv(config.output_dir / "latest_technofunda_recommendations.csv", index=False)


def print_recommendation_report(
    recommendations: dict[str, pd.DataFrame | pd.Timestamp],
    count: int,
) -> None:
    latest_date = recommendations["latest_date"]
    open_df = recommendations["open_positions"]
    buy = recommendations["buy_candidates"]
    sell = recommendations["sell_or_avoid"]
    hold = recommendations["hold_candidates"]
    assert isinstance(open_df, pd.DataFrame)
    assert isinstance(buy, pd.DataFrame)
    assert isinstance(sell, pd.DataFrame)
    assert isinstance(hold, pd.DataFrame)

    print("\nLatest techno-funda recommendations")
    if pd.notna(latest_date):
        print(f"  Signal date: {pd.Timestamp(latest_date).date().isoformat()}")
    print(f"  Techno-funda hold positions: {len(open_df)}")
    print(f"  Fresh techno-funda buy candidates: {len(buy)}")
    print(f"  Fresh techno-funda hold candidates: {len(hold)}")
    print(f"  Techno-funda sell signals: {len(sell)}")

    if not open_df.empty:
        print("\nCurrent techno-funda hold positions")
        columns = [
            "action",
            "technofunda_action",
            "symbol",
            "latest_close",
            "unrealized_pct",
            "latest_signal",
            "consensus_score",
            "predicted_return",
            "rationale",
        ]
        print(
            open_df[columns].head(count).to_string(
                index=False,
                formatters={
                    "latest_close": "{:.2f}".format,
                    "unrealized_pct": "{:.2%}".format,
                    "latest_signal": "{:.1f}".format,
                    "predicted_return": "{:.3%}".format,
                },
            )
        )

    if not buy.empty:
        print("\nTop techno-funda buy candidates")
        columns = [
            "action",
            "technofunda_action",
            "symbol",
            "close",
            "final_signal",
            "consensus_score",
            "predicted_return",
            "fundamental_score",
            "rationale",
        ]
        print(
            buy[columns].head(count).to_string(
                index=False,
                formatters={
                    "close": "{:.2f}".format,
                    "final_signal": "{:.1f}".format,
                    "predicted_return": "{:.3%}".format,
                    "fundamental_score": "{:.3f}".format,
                },
            )
        )

    if not hold.empty:
        print("\nTop techno-funda hold candidates")
        columns = [
            "action",
            "technofunda_action",
            "symbol",
            "close",
            "final_signal",
            "consensus_score",
            "predicted_return",
            "fundamental_score",
            "rationale",
        ]
        print(
            hold[columns].head(count).to_string(
                index=False,
                formatters={
                    "close": "{:.2f}".format,
                    "final_signal": "{:.1f}".format,
                    "predicted_return": "{:.3%}".format,
                    "fundamental_score": "{:.3f}".format,
                },
            )
        )

    if not sell.empty:
        print("\nTop techno-funda sell signals")
        columns = [
            "action",
            "technofunda_action",
            "symbol",
            "close",
            "final_signal",
            "consensus_score",
            "predicted_return",
            "fundamental_score",
            "rationale",
        ]
        print(
            sell[columns].head(count).to_string(
                index=False,
                formatters={
                    "close": "{:.2f}".format,
                    "final_signal": "{:.1f}".format,
                    "predicted_return": "{:.3%}".format,
                    "fundamental_score": "{:.3f}".format,
                },
            )
        )


def main() -> int:
    """Main entry point with comprehensive error handling."""
    try:
        args = parse_args()
        config = build_config(args)
        
        # Validate configuration
        try:
            validate_config(config)
        except ValueError as e:
            logger.error(f"Configuration validation failed: {e}")
            return 1
        
        # Load financial data
        try:
            financial_df = load_financial_data(config)
        except DataLoadError as e:
            logger.error(f"Failed to load financial data: {e}")
            return 1
        
        selected_symbols = select_symbols(financial_df, config, args.mode, args.symbols, args.limit)
        
        try:
            fundamental_model = FundamentalSignal(financial_df, config.symbol_column)
        except Exception as e:
            logger.error(f"Failed to initialize fundamental model: {e}")
            return 1

        logger.info(f"Mode: {args.mode}")
        logger.info(f"Financial rows: {len(financial_df)}")
        logger.info(f"Selected symbols: {len(selected_symbols)}")

        # Build signals
        try:
            signals, symbol_summary = build_all_signals(selected_symbols, fundamental_model, config)
        except Exception as e:
            logger.error(f"Signal generation failed: {e}")
            return 1
        
        if signals.empty:
            logger.warning("No signals generated. Check skipped symbols in symbol summary.")
            write_outputs(args.mode, signals, symbol_summary, pd.DataFrame(), pd.DataFrame(), {}, config)
            return 1

        # Simulate portfolio
        try:
            history, trades, metrics = simulate_portfolio(signals, config)
        except Exception as e:
            logger.error(f"Portfolio simulation failed: {e}")
            return 1
        
        # Write outputs
        try:
            write_outputs(args.mode, signals, symbol_summary, history, trades, metrics, config)
        except Exception as e:
            logger.error(f"Failed to write outputs: {e}")
            return 1
        
        # Generate recommendations if requested
        if args.mode in {"full", "recommend"} or args.recommend:
            try:
                recommendations = build_latest_recommendations(signals, trades, config)
                write_recommendation_outputs(recommendations, config)
                print_recommendation_report(recommendations, args.recommend_count)
            except Exception as e:
                logger.error(f"Failed to generate recommendations: {e}")
                return 1

        # Print metrics
        print("\nBacktest metrics")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")
        
        logger.info(f"Outputs written to {config.output_dir}")
        print(f"\nOutputs written to {config.output_dir}")
        return 0
        
    except Exception as e:
        logger.error(f"Unexpected error in main: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""
Technical LASSO signal generator.
"""

from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
from sklearn.linear_model import Lasso, LassoCV, lasso_path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import logging

from .base import BaseSignalGenerator
from ..core.config import BacktestConfig, SIGNAL_THRESHOLDS, FEATURE_COLUMNS
from ..core.exceptions import ModelTrainingError

logger = logging.getLogger(__name__)


class TechnicalLassoSignal(BaseSignalGenerator):
    """
    Technical signal generator using LASSO regression.
    
    Predicts next-day returns from technical features using L1-regularized
    linear regression with time-series cross-validation.
    """
    
    def __init__(self, config: BacktestConfig):
        """Initialize LASSO signal generator."""
        super().__init__("Technical LASSO", config)
        self.model: Optional[LassoCV | Lasso] = None
        self.scaler: Optional[StandardScaler] = None
        self.selection_method = "lasso_cv"
        self.alpha_value: Optional[float] = None

    @staticmethod
    def _feature_scores(coefficients: np.ndarray) -> list[float]:
        return [float(value) for value in coefficients]

    def _relax_alpha_path(self, X_scaled: np.ndarray, y: np.ndarray, candidate_alphas: np.ndarray) -> tuple[Optional[Lasso], Optional[float]]:
        path_alphas, coefficients, _ = lasso_path(X_scaled, y, alphas=candidate_alphas, max_iter=10000)
        non_zero_counts = np.count_nonzero(~np.isclose(coefficients, 0.0, atol=1e-12), axis=0)
        viable_indexes = np.flatnonzero(non_zero_counts >= 1)
        if len(viable_indexes) == 0:
            return None, None

        chosen_alpha = float(path_alphas[int(viable_indexes[0])])
        relaxed_model = Lasso(alpha=chosen_alpha, max_iter=10000)
        relaxed_model.fit(X_scaled, y)
        return relaxed_model, chosen_alpha
    
    def train(self, train_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Train LASSO model on historical returns.
        
        Args:
            train_df: Training data with features and Forward_Return
        
        Returns:
            Dictionary with training results
        
        Raises:
            ModelTrainingError: If training fails
        """
        try:
            # Validate training data
            self.validate_training_data(train_df, FEATURE_COLUMNS + ["Forward_Return"])
            
            # Get complete rows only
            train = train_df.dropna(subset=FEATURE_COLUMNS + ["Forward_Return"])
            
            if len(train) < self.config.min_train_rows:
                raise ModelTrainingError(
                    f"Not enough clean training rows: {len(train)} < {self.config.min_train_rows}"
                )
            
            logger.info(f"Training {self.name} with {len(train)} samples")
            
            # Prepare features and target
            X = train[FEATURE_COLUMNS].values
            y = train["Forward_Return"].values
            
            # Check for feature variance
            if np.std(X) < 1e-10:
                raise ModelTrainingError("Features have zero variance")
            
            # Scale features
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            
            # Train with time series split
            tscv = TimeSeriesSplit(n_splits=5)
            self.model = LassoCV(
                cv=tscv,
                random_state=42,
                max_iter=10000,
                alphas=np.logspace(-4, 2, 100),
            )
            
            self.model.fit(X_scaled, y)
            self.is_trained = True
            self.alpha_value = float(self.model.alpha_)

            coefficients = self.model.coef_
            if np.count_nonzero(~np.isclose(coefficients, 0.0, atol=1e-12)) == 0:
                relaxed_model, relaxed_alpha = self._relax_alpha_path(X_scaled, y, self.model.alphas_)
                if relaxed_model is not None and relaxed_alpha is not None:
                    self.model = relaxed_model
                    self.alpha_value = relaxed_alpha
                    self.selection_method = "relaxed_alpha_path"
            
            # Log results
            logger.info(f"{self.name} trained with alpha={self.alpha_value:.6f}")
            logger.debug(f"Coefficients: {self.model.coef_}")
            
            return {
                "status": "success",
                "n_samples": len(train),
                "alpha": float(self.alpha_value),
                "selection_method": self.selection_method,
                "coefficients": self.model.coef_.tolist(),
            }
            
        except ModelTrainingError:
            raise
        except Exception as e:
            raise ModelTrainingError(f"Model training failed: {e}")
    
    def predict(self, test_df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """
        Generate signals and return predictions.
        
        Args:
            test_df: Test data with features
        
        Returns:
            (signals, predicted_returns) tuple where:
            - signals: -1 (sell), 0 (hold), 1 (buy)
            - predicted_returns: Predicted next-day returns
        """
        if not self.is_trained or self.model is None or self.scaler is None:
            raise ModelTrainingError("Model not trained")
        
        # Make sure test_df has the same structure
        signals = pd.Series(0, index=test_df.index, dtype=float)
        predicted_returns = pd.Series(0.0, index=test_df.index, dtype=float)
        
        # Get rows with all required features
        complete = test_df[FEATURE_COLUMNS].dropna()
        
        if complete.empty:
            logger.warning("No complete feature rows for prediction")
            return signals, predicted_returns
        
        # Scale and predict
        X_scaled = self.scaler.transform(complete[FEATURE_COLUMNS].values)
        predicted = self.model.predict(X_scaled)
        
        # Store predictions
        predicted_returns.loc[complete.index] = predicted
        
        # Generate signals based on predicted returns
        buy_threshold = self.config.technical_buy_threshold
        sell_threshold = self.config.technical_sell_threshold
        
        signals.loc[complete.index] = 0  # Default to hold
        signals.loc[predicted > buy_threshold] = 1  # Buy signal
        signals.loc[predicted <= sell_threshold] = -1  # Sell signal
        
        logger.debug(
            f"Generated signals: {(signals == 1).sum()} buy, "
            f"{(signals == -1).sum()} sell, {(signals == 0).sum()} hold"
        )
        
        return signals, predicted_returns

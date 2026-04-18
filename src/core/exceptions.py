"""
Custom exception classes for the ensemble trading system.
"""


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


class PortfolioError(Exception):
    """Raised when portfolio simulation fails."""
    pass


class SignalGenerationError(Exception):
    """Raised when signal generation fails."""
    pass

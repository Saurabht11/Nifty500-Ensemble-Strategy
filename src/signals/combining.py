"""
Signal consensus and combination utilities.
"""

from typing import Dict, Any
import pandas as pd
import numpy as np
import logging

from ..core.config import SIGNAL_THRESHOLDS

logger = logging.getLogger(__name__)


def combine_signals(
    technical: pd.Series,
    fundamental: pd.Series,
    breakout: pd.Series,
    trend: pd.Series,
    volume_price: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Combine signal streams into a single consensus score.
    
    Args:
        technical: Technical LASSO signal
        fundamental: Fundamental signal
        breakout: Breakout signal
        trend: Trend signal
        volume_price: Volume-price accumulation/distribution signal (optional)
    
    Returns:
        DataFrame with individual signals and consensus scores
    """
    # Align all signals
    parts = [technical, fundamental, breakout, trend]
    names = ["technical_signal", "fundamental_signal", "breakout_signal", "trend_signal"]
    if volume_price is not None:
        parts.append(volume_price)
        names.append("volume_price_signal")
    aligned = pd.concat(parts, axis=1).dropna()
    aligned.columns = names
    
    # Count votes
    values = aligned.to_numpy()
    buy_votes = (values == 1).sum(axis=1)
    sell_votes = (values == -1).sum(axis=1)
    consensus = buy_votes - sell_votes
    
    # Map consensus to final signal
    final = np.select(
        [
            consensus >= 2,  # 2+ buy votes
            consensus == 1,  # 1 more buy than sell
            consensus == -1,  # 1 more sell than buy
            consensus <= -2,  # 2+ sell votes
        ],
        [1.0, 0.5, -0.5, -1.0],
        default=0.0,
    )
    
    # Build output
    out = aligned.copy()
    out["buy_votes"] = buy_votes
    out["sell_votes"] = sell_votes
    out["consensus_score"] = consensus
    out["final_signal"] = final
    
    logger.debug(
        f"Combined signals: {(final == 1.0).sum()} strong buys, "
        f"{(final == 0.5).sum()} weak buys, {(final == -1.0).sum()} strong sells"
    )
    
    return out


def calculate_confidence(
    combined_df: pd.DataFrame,
    technical_strength: pd.Series | np.ndarray,
    fundamental_score: float,
) -> pd.Series:
    """
    Calculate confidence metric for signals.
    
    Args:
        combined_df: Combined signals DataFrame
        technical_strength: Technical signal strength (0-1), can be Series or array
        fundamental_score: Fundamental score (0-1)
    
    Returns:
        Confidence series (0-1)
    """
    # Convert array to Series if needed
    if isinstance(technical_strength, np.ndarray):
        technical_strength = pd.Series(technical_strength, index=combined_df.index)
    
    # Base confidence from consensus strength
    consensus_confidence = (combined_df["buy_votes"] + combined_df["sell_votes"]) / 4.0
    
    # Boost by technical strength
    tech_component = np.abs(technical_strength) * 0.3
    
    # Boost by fundamental strength
    fund_component = abs(fundamental_score - 0.5) * 0.2
    
    # Combine
    confidence = (consensus_confidence * 0.5) + tech_component + fund_component
    
    return confidence.clip(0, 1)


def generate_signal_summary(combined_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate summary statistics about signals.
    
    Args:
        combined_df: Combined signals DataFrame
    
    Returns:
        Dictionary with signal statistics
    """
    return {
        "total_signals": len(combined_df),
        "buy_signals": (combined_df["final_signal"] >= 0.5).sum(),
        "sell_signals": (combined_df["final_signal"] <= -0.5).sum(),
        "hold_signals": ((combined_df["final_signal"] > -0.5) & (combined_df["final_signal"] < 0.5)).sum(),
        "avg_consensus": combined_df["consensus_score"].mean(),
        "avg_buy_votes": combined_df["buy_votes"].mean(),
        "avg_sell_votes": combined_df["sell_votes"].mean(),
    }

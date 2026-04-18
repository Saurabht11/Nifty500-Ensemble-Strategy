"""
Portfolio simulation and management utilities.
"""

from typing import Dict, Iterable, Tuple, Any
import pandas as pd
import numpy as np
import math
import logging

from ..core.config import BacktestConfig
from ..core.exceptions import PortfolioError

logger = logging.getLogger(__name__)


class PortfolioSimulator:
    """
    Simulates portfolio trading based on signal data.
    
    Manages positions, executes trades, and calculates performance metrics.
    """
    
    def __init__(self, config: BacktestConfig):
        """
        Initialize portfolio simulator.
        
        Args:
            config: BacktestConfig instance
        """
        self.config = config
        self.positions: Dict[str, Dict[str, Any]] = {}
        self.cash = config.initial_capital
        self.trade_log: list[Dict[str, Any]] = []
        self.history: list[Dict[str, Any]] = []
    
    def _portfolio_value(self, price_frame: pd.DataFrame) -> float:
        """Calculate current portfolio value including cash and positions."""
        total = self.cash
        for sym, pos in self.positions.items():
            if sym in price_frame.index:
                total += float(pos["shares"]) * float(price_frame.loc[sym, "close"])
            else:
                total += float(pos["shares"]) * float(pos["last_price"])
        return total
    
    def _execute_exits(
        self,
        date: pd.Timestamp,
        price_frame: pd.DataFrame,
        signal_frame: pd.DataFrame,
    ) -> None:
        """Execute exit orders for open positions."""
        slippage = self.config.slippage_bps / 10000.0
        
        for sym in list(self.positions.keys()):
            pos = self.positions[sym]
            
            if sym not in price_frame.index:
                continue
            
            current_price = float(price_frame.loc[sym, "close"])
            pos["last_price"] = current_price
            signal = float(signal_frame.loc[sym, "final_signal"]) if sym in signal_frame.index else 0.0
            entry_price = float(pos["entry_price"])
            pnl_pct = current_price / entry_price - 1
            held_days = (pd.Timestamp(date) - pd.Timestamp(pos["entry_date"])).days
            
            # Determine exit reason
            exit_reason = None
            if pnl_pct <= self.config.stop_loss_pct:
                exit_reason = "stop_loss"
            elif pnl_pct >= self.config.take_profit_pct:
                exit_reason = "take_profit"
            elif signal <= self.config.exit_threshold:
                exit_reason = "sell_signal"
            elif held_days >= self.config.min_holding_days and signal < 1:
                exit_reason = "time_exit"
            
            if exit_reason:
                shares = int(pos["shares"])
                execution_price = current_price * (1 - slippage)
                sale_value = shares * execution_price * (1 - self.config.transaction_cost)
                self.cash += sale_value
                cost = float(pos["cost"])
                
                self.trade_log.append({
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
                })
                
                del self.positions[sym]
    
    def _execute_entries(
        self,
        date: pd.Timestamp,
        price_frame: pd.DataFrame,
        signal_frame: pd.DataFrame,
    ) -> None:
        """Execute entry orders for new positions."""
        slippage = self.config.slippage_bps / 10000.0
        slots = self.config.max_positions - len(self.positions)
        
        if slots <= 0:
            return
        
        # Find buy candidates
        candidates = signal_frame[
            (signal_frame["final_signal"] >= self.config.entry_threshold)
            & (~signal_frame.index.isin(self.positions))
            & (signal_frame.index.isin(price_frame.index))
        ].copy()
        
        if candidates.empty:
            return
        
        # Sort by signal strength
        candidates = candidates.sort_values(
            ["consensus_score", "confidence", "predicted_return", "fundamental_score"],
            ascending=[False, False, False, False],
        )
        
        # Execute entries
        for sym, row in candidates.head(slots).iterrows():
            current_price = float(price_frame.loc[sym, "close"])
            
            if current_price <= 0:
                continue
            
            execution_price = current_price * (1 + slippage)
            equity = self._portfolio_value(price_frame)
            target_value = equity / self.config.max_positions
            budget = min(target_value, self.cash)
            shares = int(budget / (execution_price * (1 + self.config.transaction_cost)))
            
            if shares <= 0:
                continue
            
            cost = shares * execution_price * (1 + self.config.transaction_cost)
            
            if cost > self.cash:
                continue
            
            self.cash -= cost
            self.positions[sym] = {
                "shares": shares,
                "entry_price": execution_price,
                "entry_date": date,
                "cost": cost,
                "last_price": current_price,
            }
            
            self.trade_log.append({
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
            })
    
    def simulate(self, signals: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
        """
        Simulate portfolio trading.
        
        Args:
            signals: DataFrame with signals indexed by (date, symbol)
        
        Returns:
            (history_df, trades_df, metrics_dict) tuple
        
        Raises:
            PortfolioError: If simulation fails
        """
        try:
            if signals.empty:
                logger.warning("Empty signals DataFrame")
                return (
                    pd.DataFrame(),
                    pd.DataFrame(),
                    calculate_metrics(pd.DataFrame(), pd.DataFrame(), self.config.initial_capital),
                )
            
            signals = signals.sort_values(["date", "symbol"]).copy()
            dates = sorted(signals["date"].unique())
            grouped = {date: frame.set_index("symbol") for date, frame in signals.groupby("date")}
            
            logger.info(f"Simulating portfolio for {len(dates)} trading dates")
            
            for i, date in enumerate(dates):
                price_frame = grouped[date]
                
                if i == 0:
                    self.history.append({
                        "date": date,
                        "cash": self.cash,
                        "positions": len(self.positions),
                        "equity": self._portfolio_value(price_frame),
                    })
                    continue
                
                signal_frame = grouped[dates[i - 1]]
                
                # Execute exits and entries
                self._execute_exits(date, price_frame, signal_frame)
                self._execute_entries(date, price_frame, signal_frame)
                
                # Record history
                self.history.append({
                    "date": date,
                    "cash": self.cash,
                    "positions": len(self.positions),
                    "equity": self._portfolio_value(price_frame),
                })
            
            # Build output DataFrames
            history_df = pd.DataFrame(self.history).set_index("date")
            trades_df = pd.DataFrame(self.trade_log)
            
            # Calculate metrics
            metrics = calculate_metrics(history_df, trades_df, self.config.initial_capital)
            benchmark = calculate_equal_weight_benchmark(signals, self.config.initial_capital)
            benchmark["alpha_vs_benchmark"] = metrics["total_return"] - benchmark["benchmark_total_return"]
            metrics.update(benchmark)
            
            logger.info(f"Portfolio simulation complete: {len(self.trade_log)} trades executed")
            
            return history_df, trades_df, metrics
            
        except Exception as e:
            logger.error(f"Portfolio simulation failed: {e}", exc_info=True)
            raise PortfolioError(f"Simulation failed: {e}")


def simulate_portfolio(
    signals: pd.DataFrame,
    config: BacktestConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """
    Simulate portfolio trading.
    
    Args:
        signals: DataFrame with trade signals
        config: BacktestConfig instance
    
    Returns:
        (history_df, trades_df, metrics_dict) tuple
    """
    simulator = PortfolioSimulator(config)
    return simulator.simulate(signals)


def calculate_metrics(
    history: pd.DataFrame,
    trades: pd.DataFrame,
    initial_capital: float,
) -> Dict[str, float]:
    """
    Calculate portfolio performance metrics.
    
    Args:
        history: Portfolio history DataFrame
        trades: Trade log DataFrame
        initial_capital: Starting capital
    
    Returns:
        Dictionary with performance metrics
    """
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
    
    # Calculate days - handle different index types
    if isinstance(history.index, pd.DatetimeIndex):
        days = max((history.index.max() - history.index.min()).days, 1)
    else:
        # Fallback: assume index contains number of days
        days = max(len(history) - 1, 1)
    
    annualized = (1 + total_return) ** (365 / days) - 1 if total_return > -1 else -1
    
    volatility = daily_returns.std() * math.sqrt(252) if len(daily_returns) > 1 else 0.0
    sharpe = annualized / volatility if volatility and not math.isclose(volatility, 0) else 0.0
    
    drawdown = equity / equity.cummax() - 1
    
    # Calculate win rate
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


def calculate_equal_weight_benchmark(
    signals: pd.DataFrame,
    initial_capital: float,
) -> Dict[str, float]:
    """
    Calculate equal-weight benchmark returns.
    
    Args:
        signals: DataFrame with price data
        initial_capital: Starting capital
    
    Returns:
        Dictionary with benchmark metrics
    """
    if signals.empty or not {"date", "symbol", "close"}.issubset(signals.columns):
        return {
            "benchmark_total_return": 0.0,
            "benchmark_annualized_return": 0.0,
            "benchmark_volatility": 0.0,
            "benchmark_sharpe": 0.0,
            "benchmark_max_drawdown": 0.0,
            "alpha_vs_benchmark": 0.0,
        }
    
    # Create price matrix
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
    
    # Normalize by first price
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
    
    # Calculate equal-weight portfolio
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

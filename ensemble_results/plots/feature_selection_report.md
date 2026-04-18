# Ensemble Strategy — Full Report

---

## Strategy Performance Summary

![KPI Summary](kpi_summary.png)

| Metric | Value |
|--------|-------|
| Total Return | +5.01% |
| Alpha vs Benchmark | +8.27% |
| Annualized Return | +10.30% |
| Sharpe Ratio | 0.496 |
| Max Drawdown | -12.67% |
| Win Rate | 38.3% |
| Total Trades | 60 |
| Benchmark Return | -3.26% |
| Backtest Period | 16 Oct 2025 – 16 Apr 2026 |
| Universe | 450 stocks |

---

## Equity & Returns

### Portfolio Equity vs Benchmark
![Equity Curve](equity_curve.png)

Portfolio (blue) vs equal-weight Nifty 500 benchmark (orange). Green/red shading shows periods above/below starting capital. Buy (▲) and sell (▼) markers on the equity line.

### Cumulative Alpha
![Cumulative Alpha](cumulative_alpha.png)

Running outperformance vs benchmark. The strategy generated consistent positive alpha from January 2026 onward, finishing at +8.0%.

### Drawdown from Peak
![Drawdown](drawdown.png)

Maximum drawdown was -12.67%, occurring during the March 2026 correction. The strategy recovered faster than the benchmark.

### Monthly Returns
![Monthly Returns](monthly_returns.png)

Bar chart of monthly compounded returns showing the distribution of gains and losses across the backtest period.

---

## Risk Analytics

### Daily Returns Distribution
![Returns Distribution](returns_distribution.png)

Histogram of daily portfolio returns. Green bars = positive days, red bars = negative days.

### Rolling 20-Day Sharpe Ratio
![Rolling Sharpe](rolling_sharpe.png)

Rolling risk-adjusted return measure. Dashed line shows the overall Sharpe (0.496). The strategy maintained positive rolling Sharpe for most of the backtest.

---

## Trade Analysis

### Closed Trade P&L
![Trade PnL](trade_pnl.png)

Waterfall chart of realized profit/loss for each closed trade. Top winners and losers are labeled. Overall win rate: 38.3% (23 wins / 60 trades).

### Holding Period vs P&L
![Holding Period](holding_period_vs_pnl.png)

Scatter plot of trade returns against holding duration. Vertical dashed line marks the minimum holding period (31 days).

---

## Signal Analysis

### Daily Signal Distribution
![Signal Distribution](signal_distribution.png)

Daily count of buy signals (green) and sell signals (red) across the universe. The dashed line shows the average consensus score — when it rises, the model is broadly bullish.

### Volume-Price Signal: Accumulation vs Distribution
![Volume-Price Signal](volume_price_signal.png)

The VP modifier tracks how many stocks show institutional accumulation (green) vs distribution (red) based on A/D Line momentum, OBV momentum, volume up/down ratio, and MFI.

### Signal Consensus Heatmap (Traded Stocks)
![Consensus Heatmap](consensus_heatmap.png)

Time-series heatmap of consensus scores for the most-traded stocks. Green = bullish consensus, red = bearish. Shows how signals evolve over time for individual names.

---

## Fundamental & Cross-Sectional

### Fundamental Score vs Predicted Return
![Fundamental vs Return](fundamental_vs_return.png)

Scatter of fundamental score (x) vs LASSO-predicted next-day return (y) for all stocks on the latest day. Color encodes the final signal strength. Top buy candidates labeled.

### Fundamental Score Distribution
![Fundamental Score Distribution](fundamental_score_distribution.png)

Distribution of fundamental scores across the full Nifty 500 universe. The dashed line marks the mean; dotted line marks the neutral 0.5 threshold.

---

## Portfolio Management

### Active Positions & Cash Balance
![Positions & Cash](positions_cash.png)

Number of active positions (blue bars) and available cash (orange line). Shows how the strategy rotates capital over time.

---

## Feature Selection

- Calibrated stocks: 448
- Stocks with zero selected technical features: 0
- Stocks requiring relaxed alpha fallback: 261
- Average selected technical features per stock: 1.81

### Top Selected Features

| Feature | # Stocks |
|---------|----------|
| MA50 | 250 |
| Lag10_Return | 151 |
| Volatility_14 | 118 |
| Lag5_Return | 102 |
| Volume_Change | 101 |
| Lag1_Return | 88 |

### Feature Frequency
![Feature Frequency](feature_frequency.png)

Horizontal bar chart showing how often each technical indicator was selected by the LASSO feature selection process across the stock universe.

### Feature Count Per Stock
![Feature Count Distribution](feature_count_distribution.png)

Distribution of how many features the LASSO model selected per stock. Most stocks use 1–3 features.

### Technical Alpha Distribution
![Technical Alpha](technical_alpha_distribution.png)

Distribution of per-stock technical alpha (LASSO model R² on out-of-sample data). The mean alpha is annotated.

### Feature Selection Method Breakdown
![Selection Methods](feature_selection_methods.png)

Pie chart showing the proportion of stocks calibrated via strict LASSO vs relaxed fallback methods.

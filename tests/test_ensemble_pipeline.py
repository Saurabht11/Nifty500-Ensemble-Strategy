import math
import unittest

import numpy as np
import pandas as pd

from ensemble_pipeline import (
    BacktestConfig,
    calculate_equal_weight_benchmark,
    calculate_technical_features,
    FundamentalSignal,
    simulate_portfolio,
    validate_config,
)


class TechnicalFeatureTests(unittest.TestCase):
    def test_forward_return_is_not_filled(self) -> None:
        dates = pd.date_range("2024-01-01", periods=220, freq="D")
        df = pd.DataFrame(
            {
                "Open": np.arange(1, 221, dtype=float),
                "High": np.arange(2, 222, dtype=float),
                "Low": np.arange(0, 220, dtype=float),
                "Close": np.arange(100, 320, dtype=float),
                "Volume": np.arange(1000, 1220, dtype=float),
            },
            index=dates,
        )

        featured = calculate_technical_features(df)

        self.assertTrue(math.isnan(featured["Forward_Return"].iloc[-1]))
        expected = df["Close"].iloc[-1] / df["Close"].iloc[-2] - 1
        self.assertAlmostEqual(featured["Forward_Return"].iloc[-2], expected)

    def test_moving_average_features_are_lagged(self) -> None:
        dates = pd.date_range("2024-01-01", periods=220, freq="D")
        close = pd.Series(np.arange(1, 221, dtype=float), index=dates)
        df = pd.DataFrame(
            {
                "Open": close,
                "High": close,
                "Low": close,
                "Close": close,
                "Volume": 1000.0,
            },
            index=dates,
        )

        featured = calculate_technical_features(df)

        self.assertAlmostEqual(featured["MA50"].iloc[50], close.iloc[:50].mean())
        self.assertTrue(math.isnan(featured["MA50"].iloc[49]))
        self.assertAlmostEqual(featured["MA200"].iloc[200], close.iloc[:200].mean())


class PortfolioSimulationTests(unittest.TestCase):
    def test_slippage_is_applied_to_buy_and_sell_prices(self) -> None:
        signals = pd.DataFrame(
            [
                {
                    "date": pd.Timestamp("2024-01-01"),
                    "symbol": "AAA",
                    "close": 10.0,
                    "final_signal": 1.0,
                    "consensus_score": 2,
                    "confidence": 0.5,
                    "predicted_return": 0.03,
                    "fundamental_score": 0.8,
                },
                {
                    "date": pd.Timestamp("2024-01-02"),
                    "symbol": "AAA",
                    "close": 10.0,
                    "final_signal": -1.0,
                    "consensus_score": -2,
                    "confidence": 0.5,
                    "predicted_return": -0.03,
                    "fundamental_score": 0.8,
                },
                {
                    "date": pd.Timestamp("2024-01-03"),
                    "symbol": "AAA",
                    "close": 12.0,
                    "final_signal": 0.0,
                    "consensus_score": 0,
                    "confidence": 0.0,
                    "predicted_return": 0.0,
                    "fundamental_score": 0.8,
                },
            ]
        )
        config = BacktestConfig(
            initial_capital=1000.0,
            max_positions=1,
            transaction_cost=0.001,
            slippage_bps=100.0,
            min_holding_days=0,  # No holding constraint so sell happens on day 2
        )

        _, trades, metrics = simulate_portfolio(signals, config)

        self.assertEqual(["BUY", "SELL"], trades["action"].tolist())
        self.assertAlmostEqual(trades.loc[0, "price"], 10.10)
        self.assertAlmostEqual(trades.loc[1, "price"], 11.88)
        self.assertGreater(metrics["total_return"], 0)
        self.assertIn("benchmark_total_return", metrics)
        self.assertIn("alpha_vs_benchmark", metrics)


class BenchmarkAndConfigTests(unittest.TestCase):
    def test_equal_weight_benchmark_uses_available_price_history(self) -> None:
        signals = pd.DataFrame(
            [
                {"date": pd.Timestamp("2024-01-01"), "symbol": "AAA", "close": 100.0},
                {"date": pd.Timestamp("2024-01-02"), "symbol": "AAA", "close": 110.0},
                {"date": pd.Timestamp("2024-01-02"), "symbol": "BBB", "close": 50.0},
                {"date": pd.Timestamp("2024-01-03"), "symbol": "AAA", "close": 121.0},
                {"date": pd.Timestamp("2024-01-03"), "symbol": "BBB", "close": 55.0},
            ]
        )

        metrics = calculate_equal_weight_benchmark(signals, 1000.0)

        self.assertAlmostEqual(metrics["benchmark_total_return"], 0.155)

    def test_config_validation_rejects_invalid_risk_inputs(self) -> None:
        with self.assertRaises(ValueError):
            validate_config(BacktestConfig(transaction_cost=-0.01))
        with self.assertRaises(ValueError):
            validate_config(BacktestConfig(slippage_bps=-1.0))
        with self.assertRaises(ValueError):
            validate_config(BacktestConfig(max_positions=0))


class FundamentalSignalTests(unittest.TestCase):
    def test_fundamental_scores_use_lagged_history_before_result_date(self) -> None:
        financial_df = pd.DataFrame(
            {
                "NSE Code": ["AAA", "BBB", "CCC"],
                "Result Announced Date": [45672, 45672, 45672],
                "ROE Annual %": [30, 15, 5],
                "ROE Annual 1Yr Ago %": [5, 15, 30],
                "RoA Annual %": [15, 8, 3],
                "RoA Annual 1Yr Ago %": [3, 8, 15],
                "ROCE Annual %": [25, 14, 6],
                "ROCE Annual 1Yr Ago %": [6, 14, 25],
                "Long Term Debt To Equity Annual": [0.1, 0.6, 1.2],
                "Long Term Debt To Equity Annual 1Yr Ago": [1.2, 0.6, 0.1],
                "Operating Revenue Annual": [300, 210, 150],
                "Total Revenue Annual 1Yr Ago": [200, 200, 150],
                "Revenue Annual 2Yr ago": [190, 180, 100],
                "Net Profit Annual": [90, 40, 15],
                "Net Profit Annual 1Yr Ago": [40, 35, 20],
                "Net Profit Annual 2Yr ago": [38, 30, 10],
                "Operating Profit Qtr": [30, 20, 10],
                "Operating Profit 1Qtr Ago": [8, 18, 25],
                "Net Profit Qtr": [18, 11, 5],
                "Net Profit 1Qtr Ago": [3, 10, 16],
                "Operating Revenue Qtr": [60, 55, 50],
                "Operating Revenue 1Qtr Ago": [50, 50, 40],
            }
        )

        model = FundamentalSignal(financial_df, "NSE Code")
        index = pd.DatetimeIndex(["2024-12-15", "2025-02-01"])

        signal, scores = model.signal("AAA", index)

        self.assertEqual(len(signal), 2)
        self.assertLess(scores.iloc[0], scores.iloc[1])
        # Pre-result date uses lagged data → lower score; post-result uses current → higher
        self.assertLessEqual(signal.iloc[0], signal.iloc[1])


if __name__ == "__main__":
    unittest.main()

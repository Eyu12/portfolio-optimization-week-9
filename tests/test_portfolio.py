"""
Unit tests for portfolio optimization and backtesting.
"""

import unittest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.portfolio_optimizer import PortfolioOptimizer
from src.backtester import PortfolioBacktester


class TestPortfolioOptimizer(unittest.TestCase):
    """Test cases for PortfolioOptimizer"""
    
    def setUp(self):
        """Set up test data"""
        # Create synthetic returns data
        np.random.seed(42)
        n_days = 252 * 3  # 3 years of daily data
        dates = pd.date_range(start='2020-01-01', periods=n_days, freq='B')
        
        # Create correlated returns for 3 assets
        mean_returns = [0.0005, 0.0002, 0.0003]  # Daily returns
        cov_matrix = np.array([
            [0.0004, 0.0001, 0.0002],
            [0.0001, 0.0001, 0.00005],
            [0.0002, 0.00005, 0.0003]
        ])
        
        # Generate correlated returns
        returns = np.random.multivariate_normal(mean_returns, cov_matrix, n_days)
        
        self.returns_df = pd.DataFrame(returns, index=dates, columns=['TSLA', 'BND', 'SPY'])
        
        # Calculate expected returns and covariance
        self.expected_returns = {
            'TSLA': (1 + self.returns_df['TSLA'].mean()) ** 252 - 1,
            'BND': (1 + self.returns_df['BND'].mean()) ** 252 - 1,
            'SPY': (1 + self.returns_df['SPY'].mean()) ** 252 - 1
        }
        
        self.covariance_matrix = self.returns_df.cov() * 252
        
    def test_portfolio_optimizer_initialization(self):
        """Test portfolio optimizer initialization"""
        optimizer = PortfolioOptimizer(risk_free_rate=0.02)
        optimizer.prepare_inputs(self.expected_returns, self.covariance_matrix)
        
        self.assertEqual(optimizer.risk_free_rate, 0.02)
        self.assertIsNotNone(optimizer.expected_returns)
        self.assertIsNotNone(optimizer.covariance_matrix)
        
    def test_max_sharpe_optimization(self):
        """Test maximum Sharpe ratio optimization"""
        optimizer = PortfolioOptimizer()
        optimizer.prepare_inputs(self.expected_returns, self.covariance_matrix)
        
        result = optimizer.optimize_max_sharpe()
        
        # Check result structure
        required_keys = ['weights', 'expected_return', 'expected_volatility', 'sharpe_ratio']
        for key in required_keys:
            self.assertIn(key, result)
        
        # Check weights sum to 1
        weights_sum = sum(result['weights'].values())
        self.assertAlmostEqual(weights_sum, 1.0, places=6)
        
        # Check all weights are non-negative
        for weight in result['weights'].values():
            self.assertGreaterEqual(weight, 0)
            
    def test_min_volatility_optimization(self):
        """Test minimum volatility optimization"""
        optimizer = PortfolioOptimizer()
        optimizer.prepare_inputs(self.expected_returns, self.covariance_matrix)
        
        result = optimizer.optimize_min_volatility()
        
        # Check result structure
        self.assertIn('expected_volatility', result)
        
        # Volatility should be reasonable
        self.assertGreater(result['expected_volatility'], 0)
        self.assertLess(result['expected_volatility'], 1)  # Less than 100%


class TestPortfolioBacktester(unittest.TestCase):
    """Test cases for PortfolioBacktester"""
    
    def setUp(self):
        """Set up test data"""
        # Create synthetic price data
        np.random.seed(42)
        n_days = 252  # 1 year of daily data
        dates = pd.date_range(start='2025-01-01', periods=n_days, freq='B')
        
        # Generate prices with drift and volatility
        initial_prices = {'TSLA': 200, 'BND': 80, 'SPY': 400}
        returns = np.random.randn(n_days, 3) * 0.01
        
        # Add drift
        returns[:, 0] += 0.0005  # TSLA: higher expected return
        returns[:, 1] += 0.0001  # BND: lower expected return
        returns[:, 2] += 0.0003  # SPY: moderate expected return
        
        # Calculate cumulative returns
        cum_returns = np.cumprod(1 + returns, axis=0)
        
        # Create price DataFrames
        self.prices = {}
        for i, (ticker, initial_price) in enumerate(initial_prices.items()):
            self.prices[ticker] = pd.Series(
                initial_price * cum_returns[:, i],
                index=dates,
                name=ticker
            )
        
    def test_backtester_initialization(self):
        """Test backtester initialization"""
        backtester = PortfolioBacktester(self.prices, initial_capital=100000)
        
        self.assertEqual(backtester.initial_capital, 100000)
        self.assertEqual(len(backtester.prices), 252)
        self.assertEqual(len(backtester.returns), 251)  # One less due to pct_change
        
    def test_backtest_execution(self):
        """Test backtest execution"""
        backtester = PortfolioBacktester(self.prices, initial_capital=100000)
        
        weights = {'TSLA': 0.5, 'BND': 0.3, 'SPY': 0.2}
        
        results = backtester.run_backtest(weights, rebalancing_freq='M')
        
        # Check result structure
        required_keys = ['portfolio_value', 'returns', 'transaction_costs']
        for key in required_keys:
            self.assertIn(key, results)
        
        # Check portfolio value series
        self.assertEqual(len(results['portfolio_value']), 252)
        self.assertGreater(results['portfolio_value'].iloc[-1], 0)
        
    def test_performance_metrics_calculation(self):
        """Test performance metrics calculation"""
        backtester = PortfolioBacktester(self.prices, initial_capital=100000)
        
        # Create simple returns (no backtest, just for testing metrics)
        returns_series = pd.Series(np.random.randn(252) * 0.001, 
                                  index=self.prices['TSLA'].index)
        
        metrics = backtester.calculate_performance_metrics(returns_series)
        
        # Check that key metrics are calculated
        required_metrics = [
            'Total Return', 'Annual Return', 'Annual Volatility',
            'Sharpe Ratio', 'Max Drawdown'
        ]
        
        for metric in required_metrics:
            self.assertIn(metric, metrics)


if __name__ == '__main__':
    unittest.main()
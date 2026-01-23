"""
Unit tests for data preprocessing module.
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocessing import DataPreprocessor


class TestDataPreprocessor(unittest.TestCase):
    """Test cases for DataPreprocessor class"""
    
    def setUp(self):
        """Set up test data"""
        self.preprocessor = DataPreprocessor()
        
        # Create sample data
        dates = pd.date_range(start='2025-01-01', periods=100, freq='D')
        self.sample_data = pd.DataFrame({
            'Open': np.random.randn(100).cumsum() + 100,
            'High': np.random.randn(100).cumsum() + 105,
            'Low': np.random.randn(100).cumsum() + 95,
            'Close': np.random.randn(100).cumsum() + 100,
            'Adj Close': np.random.randn(100).cumsum() + 100,
            'Volume': np.random.randint(1000000, 10000000, 100)
        }, index=dates)
        
        self.sample_data.iloc[10:15] = np.nan  # Add some missing values
        
    def test_clean_data(self):
        """Test data cleaning function"""
        cleaned = self.preprocessor.clean_data(self.sample_data, 'TEST')
        
        # Check that missing values are handled
        self.assertFalse(cleaned.isnull().any().any())
        
        # Check that returns are calculated
        self.assertIn('Daily_Return', cleaned.columns)
        self.assertIn('Log_Return', cleaned.columns)
        
        # Check that time features are added
        self.assertIn('Weekday', cleaned.columns)
        self.assertIn('Month', cleaned.columns)
        
    def test_prepare_time_series_data(self):
        """Test time series data preparation"""
        # Add Adj Close to sample data if not present
        if 'Adj Close' not in self.sample_data.columns:
            self.sample_data['Adj Close'] = self.sample_data['Close']
        
        train, test, full = self.preprocessor.prepare_time_series_data(
            self.sample_data, test_size=0.2
        )
        
        # Check train-test split
        self.assertEqual(len(train) + len(test), len(full))
        
        # Check chronological order
        self.assertTrue(train.index[-1] < test.index[0])
        
    def test_calculate_risk_metrics(self):
        """Test risk metrics calculation"""
        # Clean data first
        cleaned = self.preprocessor.clean_data(self.sample_data, 'TEST')
        
        metrics = self.preprocessor.calculate_risk_metrics(cleaned, 'TEST')
        
        # Check that all metrics are present
        required_metrics = [
            'Ticker', 'Total_Return_%', 'Annual_Return_%',
            'Annual_Volatility_%', 'Sharpe_Ratio', 'VaR_95%_%',
            'VaR_99%_%', 'Max_Drawdown_%'
        ]
        
        for metric in required_metrics:
            self.assertIn(metric, metrics)


if __name__ == '__main__':
    unittest.main()
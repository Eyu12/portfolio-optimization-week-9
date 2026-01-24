"""
Unit tests for forecasting models.
"""

import unittest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.forecasting_models import ARIMAModel, LSTMModel, ModelEvaluator


class TestForecastingModels(unittest.TestCase):
    """Test cases for forecasting models"""
    
    def setUp(self):
        """Set up test data"""
        # Create synthetic time series data
        np.random.seed(42)
        n_points = 500
        time = np.arange(n_points)
        
        # Create trend + seasonality + noise
        trend = 0.05 * time
        seasonal = 10 * np.sin(2 * np.pi * time / 50)
        noise = np.random.randn(n_points) * 2
        
        self.series = pd.Series(100 + trend + seasonal + noise)
        
        # Split into train and test
        self.train = self.series.iloc[:400]
        self.test = self.series.iloc[400:]
        
    def test_arima_model_stationarity(self):
        """Test ARIMA stationarity check"""
        model = ARIMAModel()
        is_stationary, d_value = model.check_stationarity(self.train)
        
        # Check that d_value is non-negative integer
        self.assertIsInstance(d_value, int)
        self.assertGreaterEqual(d_value, 0)
        
    def test_arima_model_training(self):
        """Test ARIMA model training"""
        model = ARIMAModel()
        order = (1, 1, 1)
        
        trained_model = model.train(self.train, order)
        
        # Check that model was trained
        self.assertIsNotNone(trained_model)
        self.assertIsNotNone(model.model)
        
    def test_lstm_model_preparation(self):
        """Test LSTM sequence preparation"""
        model = LSTMModel(window_size=20)
        X, y = model.prepare_sequences(self.series)
        
        # Check shapes
        self.assertEqual(X.shape[0], y.shape[0])
        self.assertEqual(X.shape[1], 20)  # window_size
        self.assertEqual(X.shape[2], 1)   # single feature
        
    def test_model_evaluator(self):
        """Test model evaluation metrics"""
        evaluator = ModelEvaluator()
        
        # Create synthetic predictions
        y_true = np.array([100, 105, 110, 115, 120])
        y_pred = np.array([102, 104, 108, 116, 118])
        
        metrics = evaluator.calculate_metrics(y_true, y_pred, "Test Model")
        
        # Check that all metrics are calculated
        required_metrics = ['Model', 'MAE', 'RMSE', 'MAPE', 'R2', 'Within_5pct']
        
        for metric in required_metrics:
            self.assertIn(metric, metrics)
        
        # Check that metrics are reasonable
        self.assertGreaterEqual(metrics['R2'], -1)
        self.assertLessEqual(metrics['R2'], 1)
        self.assertGreaterEqual(metrics['Within_5pct'], 0)
        self.assertLessEqual(metrics['Within_5pct'], 100)


if __name__ == '__main__':
    unittest.main()
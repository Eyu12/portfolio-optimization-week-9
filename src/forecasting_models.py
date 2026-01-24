"""
Time series forecasting models module.
Implements ARIMA/SARIMA and LSTM models.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
import pmdarima as pm
from pmdarima.arima import auto_arima
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pickle
import warnings
warnings.filterwarnings('ignore')


class ARIMAModel:
    """ARIMA/SARIMA forecasting model"""
    
    def __init__(self):
        self.model = None
        self.order = None
        self.seasonal_order = None
        
    def check_stationarity(self, series, significance_level=0.05):
        """
        Check stationarity using ADF test
        
        Args:
            series (Series): Time series data
            significance_level (float): Significance level for test
            
        Returns:
            tuple: (is_stationary, d_value)
        """
        result = adfuller(series.dropna())
        is_stationary = result[1] < significance_level
        
        if is_stationary:
            return True, 0
        else:
            # Determine differencing order needed
            d = 0
            current_series = series.copy()
            while d < 3:
                d += 1
                diff_series = current_series.diff().dropna()
                result_diff = adfuller(diff_series.dropna())
                if result_diff[1] < significance_level:
                    return False, d
                current_series = diff_series
            return False, d
    
    def find_optimal_params(self, train_data, seasonal=False, m=12):
        """
        Find optimal ARIMA parameters using auto_arima
        
        Args:
            train_data (Series): Training data
            seasonal (bool): Whether to use seasonal model
            m (int): Seasonal period
            
        Returns:
            tuple: (order, seasonal_order)
        """
        print("🔍 Finding optimal ARIMA parameters...")
        
        try:
            auto_model = auto_arima(
                train_data,
                start_p=0, max_p=5,
                start_q=0, max_q=5,
                d=None,
                start_P=0, max_P=2,
                start_Q=0, max_Q=2,
                D=None,
                max_d=2,
                max_D=1,
                m=m if seasonal else 1,
                seasonal=seasonal,
                trace=False,
                error_action='ignore',
                suppress_warnings=True,
                stepwise=True,
                n_fits=50
            )
            
            self.order = auto_model.order
            if seasonal:
                self.seasonal_order = auto_model.seasonal_order
            
            print(f"✅ Optimal parameters found: {self.order}")
            if seasonal:
                print(f"   Seasonal order: {self.seasonal_order}")       
                
            return self.order, self.seasonal_order
            
        except Exception as e:
            print(f"❌ Error in auto_arima: {e}")
            return (1, 1, 1), None
    
    def train(self, train_data, order, seasonal_order=None):
        """
        Train ARIMA/SARIMA model
        
        Args:
            train_data (Series): Training data
            order (tuple): ARIMA order (p, d, q)
            seasonal_order (tuple): Seasonal order (P, D, Q, m)
            
        Returns:
            object: Trained model
        """
        print(f"🏗️ Training {'SARIMA' if seasonal_order else 'ARIMA'} model...")
        
        try:
            if seasonal_order:
                model = SARIMAX(
                    train_data,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=True,
                    enforce_invertibility=True
                )
            else:
                model = ARIMA(train_data, order=order)
            
            self.model = model.fit(method_kwargs={'maxiter': 1000})
            
            print(f"✅ Model trained successfully!")
            print(f"   AIC: {self.model.aic:.2f}")
            print(f"   BIC: {self.model.bic:.2f}")
            
            return self.model
            
        except Exception as e:
            print(f"❌ Error training model: {e}")
            return None
    
    def predict(self, steps):
        """
        Generate predictions
        
        Args:
            steps (int): Number of steps to predict
            
        Returns:
            Series: Predictions
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        predictions = self.model.forecast(steps=steps)
        return predictions
    
    def save(self, filename='arima_model.pkl'):
        """Save model to file"""
        if self.model is None:
            raise ValueError("No model to save")
        
        self.model.save(filename)
        print(f"✅ Model saved to {filename}")
    
    def load(self, filename='arima_model.pkl'):
        """Load model from file"""
        import joblib
        self.model = joblib.load(filename)
        print(f"✅ Model loaded from {filename}")


class LSTMModel:
    """LSTM forecasting model"""
    
    def __init__(self, window_size=60, units=100, dropout_rate=0.2):
        """
        Initialize LSTM model
        
        Args:
            window_size (int): Number of past observations to use
            units (int): Number of LSTM units
            dropout_rate (float): Dropout rate
        """
        self.window_size = window_size
        self.units = units
        self.dropout_rate = dropout_rate
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        
    def prepare_sequences(self, data):
        """
        Prepare sequences for LSTM training
        
        Args:
            data (Series): Time series data
            
        Returns:
            tuple: (X, y) arrays
        """
        # Scale data
        scaled_data = self.scaler.fit_transform(data.values.reshape(-1, 1))
        
        # Create sequences
        X, y = [], []
        for i in range(self.window_size, len(scaled_data)):
            X.append(scaled_data[i-self.window_size:i, 0])
            y.append(scaled_data[i, 0])
        
        X, y = np.array(X), np.array(y)
        X = X.reshape(X.shape[0], X.shape[1], 1)
        
        return X, y
    
    def build_model(self, input_shape):
        """
        Build LSTM model architecture
        
        Args:
            input_shape (tuple): Input shape (window_size, 1)
            
        Returns:
            model: Compiled Keras model
        """
        model = Sequential([
            LSTM(units=self.units, return_sequences=True, input_shape=input_shape),
            Dropout(self.dropout_rate),
            LSTM(units=self.units, return_sequences=False),
            Dropout(self.dropout_rate),
            Dense(units=25, activation='relu'),
            Dropout(self.dropout_rate),
            Dense(units=1)
        ])
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        print(f"✅ LSTM model built with {model.count_params():,} parameters")
        
        self.model = model
        return model
    
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              epochs=50, batch_size=32, patience=10):
        """
        Train LSTM model
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            epochs (int): Number of training epochs
            batch_size (int): Batch size
            patience (int): Early stopping patience
            
        Returns:
            history: Training history
        """
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=0.00001,
                verbose=1
            )
        ]
        
        if X_val is not None:
            history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=1
            )
        else:
            history = self.model.fit(
                X_train, y_train,
                validation_split=0.1,
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=1
            )
        
        print(f"✅ Training completed!")
        return history
    
    def predict(self, X):
        """
        Make predictions
        
        Args:
            X (array): Input sequences
            
        Returns:
            array: Predictions
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        predictions_scaled = self.model.predict(X, verbose=0)
        predictions = self.scaler.inverse_transform(predictions_scaled)
        return predictions.flatten()
    
    def forecast_future(self, last_window, steps):
        """
        Generate multi-step future forecasts
        
        Args:
            last_window (array): Last window of data
            steps (int): Number of steps to forecast
            
        Returns:
            array: Future forecasts
        """
        forecasts = []
        current_window = last_window.copy()
        
        for _ in range(steps):
            # Scale and reshape
            current_scaled = self.scaler.transform(current_window.reshape(-1, 1)).flatten()
            current_input = current_scaled[-self.window_size:].reshape(1, self.window_size, 1)
            
            # Predict
            next_pred_scaled = self.model.predict(current_input, verbose=0)[0, 0]
            forecasts.append(next_pred_scaled)
            
            # Update window
            current_window = np.append(current_window[1:], 
                                      self.scaler.inverse_transform([[next_pred_scaled]])[0, 0])
        
        # Inverse transform forecasts
        forecasts_array = np.array(forecasts).reshape(-1, 1)
        forecasts_original = self.scaler.inverse_transform(forecasts_array).flatten()
        
        return forecasts_original
    
    def save(self, model_filename='lstm_model.h5', scaler_filename='scaler.pkl'):
        """Save model and scaler"""
        if self.model is None:
            raise ValueError("No model to save")
        
        self.model.save(model_filename)
        import joblib
        joblib.dump(self.scaler, scaler_filename)
        print(f"✅ Model saved to {model_filename}")
        print(f"✅ Scaler saved to {scaler_filename}")
    
    def load(self, model_filename='lstm_model.h5', scaler_filename='scaler.pkl'):
        """Load model and scaler"""
        self.model = load_model(model_filename)
        import joblib
        self.scaler = joblib.load(scaler_filename)
        print(f"✅ Model loaded from {model_filename}")
        print(f"✅ Scaler loaded from {scaler_filename}")


class ModelEvaluator:
    """Model evaluation and comparison"""
    
    @staticmethod
    def calculate_metrics(y_true, y_pred, model_name="Model"):
        """
        Calculate performance metrics
        
        Args:
            y_true (array): True values
            y_pred (array): Predicted values
            model_name (str): Model name for reporting
            
        Returns:
            dict: Performance metrics
        """
        # Ensure same length
        min_len = min(len(y_true), len(y_pred))
        y_true = y_true[:min_len]
        y_pred = y_pred[:min_len]
        
        # Calculate metrics
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        # R² score
        r2 = 1 - (np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
        
        # Percentage within 5%
        within_5pct = np.sum(np.abs((y_true - y_pred) / y_true) <= 0.05) / len(y_true) * 100
        
        metrics = {
            'Model': model_name,
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape,
            'R2': r2,
            'Within_5pct': within_5pct
        }
        
        print(f"\n📊 {model_name} Performance:")
        print(f"  MAE: ${mae:.2f}")
        print(f"  RMSE: ${rmse:.2f}")
        print(f"  MAPE: {mape:.2f}%")
        print(f"  R²: {r2:.4f}")
        print(f"  Within 5%: {within_5pct:.1f}%")
        
        return metrics
    
    @staticmethod
    def compare_models(metrics_dict):
        """
        Compare multiple models
        
        Args:
            metrics_dict (dict): Dictionary of metrics for each model
            
        Returns:
            DataFrame: Comparison table
        """
        comparison_df = pd.DataFrame(metrics_dict).T
        return comparison_df
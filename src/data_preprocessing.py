"""
Data preprocessing module for financial time series data.
Handles data fetching, cleaning, and feature engineering.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
import os
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Data preprocessing class for financial data"""
    
    def __init__(self, start_date='2015-01-01', end_date='2026-01-15'):
        """
        Initialize data preprocessor
        
        Args:
            start_date (str): Start date for data fetching
            end_date (str): End date for data fetching
        """
        self.start_date = start_date
        self.end_date = end_date
        self.tickers = ['TSLA', 'BND', 'SPY']
        self.data = {}
        
    def fetch_data(self, tickers=None):
        """
        Fetch data from Yahoo Finance
        
        Args:
            tickers (list): List of ticker symbols
            
        Returns:
            dict: Dictionary of DataFrames for each ticker
        """
        if tickers is None:
            tickers = self.tickers
            
        print(f"📊 Fetching data for {tickers} from {self.start_date} to {self.end_date}")
        
        # Download data
        data = yf.download(tickers, start=self.start_date, end=self.end_date, group_by='ticker')
        
        if data is None or data.empty:
            raise ValueError("❌ Failed to fetch data or returned empty data.")
        
        # Store in dictionary safely
        for ticker in tickers:
            if isinstance(data.columns, pd.MultiIndex):
                # Multi-ticker DataFrame
                if ticker not in data.columns.get_level_values(0):
                    print(f"⚠️ Ticker '{ticker}' not found in downloaded data")
                    continue
                df = data[ticker].copy()
            else:
                # Single ticker
                df = data.copy()
            
            df['Ticker'] = ticker
            self.data[ticker] = df
        
        print(f"✅ Data fetched successfully!")
        return self.data
    
    def clean_data(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """
        Clean and preprocess financial data
        
        Args:
            df (DataFrame): Raw data for a ticker
            ticker (str): Ticker symbol
            
        Returns:
            DataFrame: Cleaned data
        """
        df_clean = df.copy()
        
        # 1. Handle missing values
        for col in ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].ffill().bfill()
        
        # 2. Ensure chronological order
        df_clean = df_clean.sort_index()
        
        # 3. Calculate daily returns
        df_clean['Daily_Return'] = df_clean['Adj Close'].pct_change() * 100
        df_clean['Log_Return'] = np.log(df_clean['Adj Close'] / df_clean['Adj Close'].shift(1)) * 100
        
        # 4. Calculate additional metrics
        df_clean['Daily_Range'] = ((df_clean['High'] - df_clean['Low']) / df_clean['Low']) * 100
        df_clean['Gap'] = ((df_clean['Open'] - df_clean['Close'].shift(1)) / df_clean['Close'].shift(1)) * 100
        

        # 5. Ensure index is a datetime type
        if not isinstance(df_clean.index, pd.DatetimeIndex):
           df_clean.index = pd.to_datetime(df_clean.index)

        # Add time features
        df_clean['Weekday'] = df_clean.index.day_name()
        df_clean['Month'] = df_clean.index.month
        df_clean['Year'] = df_clean.index.year
        df_clean['Quarter'] = df_clean.index.quarter
        
        # 6. Remove the first row (NaN for returns)
        df_clean = df_clean.iloc[1:]
        
        print(f"✅ {ticker} data cleaned successfully!")
        return df_clean
    
    def calculate_risk_metrics(self, df: pd.DataFrame, ticker: str, risk_free_rate=0.02) -> dict:
        """
        Calculate comprehensive risk metrics
        
        Args:
            df (DataFrame): Cleaned data
            ticker (str): Ticker symbol
            risk_free_rate (float): Risk-free rate
            
        Returns:
            dict: Dictionary of risk metrics
        """
        if df is None or df.empty:
            print(f"❌ No data for {ticker}")
            return {}
        
        if 'Adj Close' not in df.columns or 'Daily_Return' not in df.columns:
            print(f"❌ Missing required columns for {ticker}")
            return {}
        
        returns = df['Daily_Return'] / 100  # Convert from percentage
        
        # Calculate metrics
        total_return = (df['Adj Close'].iloc[-1] / df['Adj Close'].iloc[0] - 1) * 100
        annual_return = ((1 + total_return/100) ** (252/len(df)) - 1) * 100
        volatility = returns.std() * np.sqrt(252) * 100
        
        # Sharpe Ratio
        sharpe_ratio = (annual_return - risk_free_rate * 100) / volatility if volatility > 0 else np.nan
        
        # Value at Risk (VaR) - Historical method
        var_95 = np.percentile(returns, 5) * 100 if len(returns) > 0 else np.nan
        var_99 = np.percentile(returns, 1) * 100 if len(returns) > 0 else np.nan
        
        # Maximum Drawdown
        cumulative_returns = (1 + returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max * 100
        max_drawdown = drawdown.min()
        
        return {
            'Ticker': ticker,
            'Total_Return_%': total_return,
            'Annual_Return_%': annual_return,
            'Annual_Volatility_%': volatility,
            'Sharpe_Ratio': sharpe_ratio,
            'VaR_95%_%': var_95,
            'VaR_99%_%': var_99,
            'Max_Drawdown_%': max_drawdown
        }
    
    def prepare_time_series_data(self, df: pd.DataFrame, target_col='Adj Close', test_size=0.2):
        """
        Prepare time series data for modeling
        
        Args:
            df (DataFrame): Cleaned data
            target_col (str): Target column for prediction
            test_size (float): Proportion of data for testing
            
        Returns:
            tuple: (train_series, test_series, full_series)
        """
        series = df[target_col].copy()
        split_idx = int(len(series) * (1 - test_size))
        train = series.iloc[:split_idx]
        test = series.iloc[split_idx:]
        
        print(f"📊 Time series data prepared:")
        print(f"  Train: {len(train)} samples ({train.index.min()} to {train.index.max()})")
        print(f"  Test: {len(test)} samples ({test.index.min()} to {test.index.max()})")
        
        return train, test, series
    
    def save_data(self, output_dir='data/processed'):
        """
        Save processed data to CSV files
        
        Args:
            output_dir (str): Output directory
        """
        os.makedirs(output_dir, exist_ok=True)
        
        for ticker, df in self.data.items():
            filename = f"{output_dir}/{ticker}_processed.csv"
            df.to_csv(filename)
            print(f"✅ {ticker} data saved to {filename}")
            
        print(f"✅ All data saved to {output_dir}/")

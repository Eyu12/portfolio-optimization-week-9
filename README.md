# Time Series Forecasting for Portfolio Management Optimization

## Project Overview
This project focuses on **time series forecasting** for portfolio management optimization. for TSLA, BND, and SPY.

---

## Task 1: Preprocess and Explore the Data

### Objective
- Load, clean, and understand historical financial data.
- Prepare the data for subsequent modeling and portfolio optimization tasks.

### Instructions

#### 1. Extract Historical Financial Data
- Fetch historical data using the **YFinance** Python library for:
  - TSLA (Tesla)
  - BND (Vanguard Total Bond Market ETF)
  - SPY (S&P 500 ETF)
- Time period: **January 1, 2015 – January 15, 2026**
- Organize the data in **DataFrames** for individual assets or a **combined DataFrame** with asset identifiers.

#### 2. Data Cleaning and Understanding
- Check **basic statistics** (mean, median, standard deviation) to understand distributions.
- Ensure all columns have appropriate **data types**.
- Handle **missing values** by filling, interpolating, or removing them.
- Apply **normalization or scaling** if required for machine learning models.

#### 3. Exploratory Data Analysis (EDA)
- Visualize **closing prices over time** to identify trends and patterns.
- Calculate and plot **daily percentage change** to observe volatility.
- Analyze **volatility** using rolling mean and rolling standard deviation.
- Perform **outlier detection**:
  - Identify days with unusually high or low returns.

#### 4. Seasonality and Trend Analysis
- Perform **statistical tests** for stationarity, e.g., **Augmented Dickey-Fuller (ADF) test** on:
  - Closing prices
  - Daily returns
- Interpret the results:
  - Non-stationary series may require **differencing** (`d` in ARIMA) to achieve stationarity.

#### 5. Calculate Risk Metrics
- Compute key risk metrics:
  - **Value at Risk (VaR)**
  - **Sharpe Ratio** (historical risk-adjusted returns)
- Document key insights:
  - Overall trend of Tesla's stock price
  - Fluctuations in daily returns

---

## Deliverables
- **Jupyter Notebook** containing:
  - All preprocessing and EDA code
  - Visualizations and charts
  - Calculations of risk metrics
- Summary of **data quality issues** and handling methods.
- Results of **stationarity tests** with interpretation.
- At least **3 insightful visualizations** capturing key patterns.

---



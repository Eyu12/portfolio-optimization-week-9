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

## Task 2: Build Time Series Forecasting Models

### Objective
Develop, train, and evaluate time series forecasting models to predict **Tesla (TSLA)** future stock prices.  
This task compares **classical statistical models** and **deep learning approaches** to analyze trade-offs between model complexity, interpretability, and predictive performance.

---

## Methodology

### 1. Prepare Data for Modeling
- Use the cleaned TSLA dataset from Task 1.
- Split the data **chronologically** to preserve temporal dependency:
  - **Training set:** 2015 – 2024
  - **Testing set:** 2025 – 2026
- Random shuffling is **not applied**, as it violates time series assumptions.

---

### 2. ARIMA / SARIMA Model Implementation

#### Model Selection
- Analyze **ACF and PACF plots** to estimate ARIMA parameters:
  - `(p, d, q)`
- Use **auto_arima (pmdarima)** to automate parameter selection.
- For seasonal behavior, extend to **SARIMA** with parameters:
  - `(P, D, Q, m)`

#### Model Training and Forecasting
- Fit the selected ARIMA/SARIMA model on the training dataset.
- Generate forecasts for the test period.
- Compare predicted values against actual prices.

---

### 3. LSTM Model Implementation

#### Data Preparation
- Convert the time series into **supervised learning sequences**.
- Use a sliding window approach:
  - Example: last **60 days** → predict the next day’s price.
- Normalize data to improve neural network convergence.

#### Model Architecture
- Input layer matching sequence length
- One or more **LSTM layers**
- Fully connected **Dense output layer**
- Loss function: Mean Squared Error (MSE)
- Optimizer: Adam

#### Training and Forecasting
- Train using selected hyperparameters:
  - Epochs
  - Batch size
  - Learning rate
- Generate predictions for the test period.

---

### 4. Model Optimization

#### ARIMA/SARIMA
- Use:
  - Grid search
  - `auto_arima`
- Optimize based on AIC/BIC and validation performance.

#### LSTM
- Experiment with:
  - Number of layers
  - Number of neurons
  - Epochs and batch size
  - Learning rate
- Select configuration with best generalization on test data.

---

### 5. Model Evaluation and Comparison

#### Performance Metrics
Evaluate all models using:
- **MAE** – Mean Absolute Error
- **RMSE** – Root Mean Squared Error
- **MAPE** – Mean Absolute Percentage Error

#### Comparison
- Create a comparison table summarizing all metrics.
- Discuss:
  - Which model performs better
  - Reasons related to:
    - Non-linearity handling
    - Long-term dependency capture
    - Interpretability vs. accuracy

---

## Deliverables
- Trained **ARIMA/SARIMA model** with documented parameters
- Trained **LSTM model** with documented architecture and hyperparameters
- **Model comparison table** with MAE, RMSE, and MAPE
- Discussion justifying **model selection and performance differences**

---

## Key Takeaways
- Statistical models provide interpretability and efficiency.
- LSTM models capture non-linear patterns and long-term dependencies.
- Model choice depends on forecasting horizon, data complexity, and performance requirements.

---

# Task 3 - Forecast Future Market Trends

## Objective
Use the trained models from Task 2 to forecast Tesla's stock prices for the next 6–12 months and analyze the results to extract actionable business insights. Forecasts are meaningful only if they can be interpreted and inform decisions, so this task emphasizes visualization, trend analysis, and risk assessment.

## Instructions

### 1. Generate Future Forecasts
- Use your best-performing model from Task 2 for multi-step forecasting:
  - **ARIMA/SARIMA**: Use the `forecast()` or `predict()` methods to generate future values.
  - **LSTM**: Perform iterative prediction, feeding each forecasted value back into the model to obtain the next step.
- Forecast horizons should cover **6–12 months**.

### 2. Visualize Forecasts with Confidence Intervals
- Plot the forecast alongside historical data for context.
- Include **confidence intervals** to show the expected range of future prices.
- Clearly differentiate between:
  - Historical data
  - Test predictions
  - Future forecasts
- Use labels, legends, and colors to enhance readability.

### 3. Perform Trend Analysis
- Identify **long-term trends**: upward, downward, or stable.
- Detect patterns or anomalies in the forecasted data.
- Critically evaluate the **confidence intervals**:
  - Observe how their width changes over the forecast horizon.
  - Assess what this implies about the reliability and certainty of long-term predictions.

### 4. Assess Market Opportunities and Risks
- Outline **potential market opportunities**, such as expected price increases or favorable trends.
- Identify **risks**, including high volatility, expected declines, or market uncertainties.
- Discuss the **level of uncertainty** reflected in the confidence intervals and its impact on investment decisions.

## Deliverables
1. **Forecast Visualization**  
   - A graph showing historical data, test predictions, and future forecasts with confidence intervals.

2. **Trend Analysis Summary**  
   - 1–2 paragraphs summarizing observed trends, anomalies, and insights from the forecast.

3. **Opportunities and Risks**  
   - A concise list of potential opportunities and risks based on the forecast.

4. **Forecast Reliability Assessment**  
   - Critical discussion of forecast reliability across different time horizons, informed by confidence interval behavior.

# Task 4 - Optimize Portfolio Based on Forecast

## Objective
Use insights from your Tesla forecast to construct an optimal portfolio using **Modern Portfolio Theory (MPT)**. MPT provides a mathematical framework for assembling a portfolio of assets that maximizes expected return for a given level of risk. In this task, you will combine forecasted data for Tesla with historical data for BND and SPY to build an optimized portfolio.

## Instructions

### 1. Prepare Expected Returns
- **TSLA (Forecasted Asset)**: Use the return forecast generated by your best-performing model from Task 2 as the expected return.
- **BND and SPY (Historical Assets)**: Use their historical average daily returns (annualized) as the expected returns.
- This approach simulates a scenario where an analyst has a specific "view" on one asset while relying on historical data for others.

### 2. Compute Covariance Matrix
- Calculate the covariance matrix based on historical daily returns of all three assets (TSLA, BND, SPY).
- The covariance matrix is essential for understanding how the assets move together and for calculating portfolio risk.

### 3. Generate the Efficient Frontier
- Using the expected returns vector and covariance matrix, run an optimization simulation.
- Generate the **Efficient Frontier** — the set of optimal portfolios that offer the highest expected return for a given level of risk.
- Recommended libraries: `PyPortfolioOpt`, `scipy.optimize`.

### 4. Visualize and Identify Key Portfolios
- Plot the Efficient Frontier with:
  - **X-axis**: Portfolio volatility (risk/standard deviation)
  - **Y-axis**: Portfolio expected return
- Identify and mark two key portfolios:
  - **Maximum Sharpe Ratio Portfolio** (Tangency Portfolio)
  - **Minimum Volatility Portfolio**

### 5. Recommend Optimal Portfolio
- Select and justify an optimal portfolio based on your analysis:
  - Consider whether you prioritize maximum risk-adjusted return or lower risk.
- Summarize the final recommended portfolio including:
  - Optimal weights for TSLA, BND, and SPY
  - Expected annual return
  - Expected volatility
  - Sharpe Ratio

## Deliverables
1. **Efficient Frontier Plot**  
   - Include key portfolios (Maximum Sharpe Ratio and Minimum Volatility) marked.

2. **Covariance Matrix Visualization**  
   - Heatmap showing correlations between TSLA, BND, and SPY.

3. **Final Portfolio Recommendation**  
   - Table of optimal weights and portfolio metrics (expected return, volatility, Sharpe Ratio).

4. **Written Justification**  
   - One paragraph explaining your portfolio selection rationale.

# Task 5 - Strategy Backtesting

## Objective
Validate your portfolio strategy by simulating its performance on historical data and comparing it against a benchmark. While forecasts and optimized portfolios are hypotheses, backtesting serves as the experiment to test their effectiveness. This task evaluates whether your model-driven approach would have outperformed a simple passive strategy.

## Instructions

### 1. Define Backtesting Period
- Use the last year of your dataset (e.g., January 2025 – January 2026) as the backtesting window.
- Ensure this period was **not used for training** your models.

### 2. Define a Benchmark
- Create a simple benchmark portfolio for comparison.
- Suggested benchmark: **Static 60% SPY / 40% BND portfolio**, a commonly used balanced portfolio.

### 3. Simulate Your Strategy
- Start with the **initial optimal weights** identified in Task 4.
- "Hold" this portfolio over a defined period, such as one month.
- Simulation options:
  - **Simple**: Hold the initial weights throughout the backtesting period.
  - **Advanced**: Perform **monthly rebalancing** back to target weights.

### 4. Analyze Performance
- Plot the **cumulative returns** of your strategy portfolio against the benchmark.
- Calculate performance metrics for both portfolios:
  - **Total Return**
  - **Annualized Return**
  - **Sharpe Ratio**
  - **Maximum Drawdown**

### 5. Conclude and Reflect
- Compare your strategy against the benchmark:
  - Did it outperform?
  - What insights does the backtest provide about your model-driven approach?
- Discuss the **limitations** of this backtest, including assumptions, data constraints, and market conditions.

## Deliverables
1. **Cumulative Returns Plot**  
   - Visual comparison of the strategy portfolio vs. the benchmark portfolio.

2. **Performance Metrics Table**  
   - Include total return, annualized return, Sharpe ratio, and maximum drawdown for both portfolios.

3. **Written Conclusion**  
   - 1–2 paragraphs reflecting on the strategy’s performance, viability, and limitations.

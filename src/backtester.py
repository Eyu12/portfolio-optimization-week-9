"""
Portfolio backtesting module.
Implements strategy backtesting and performance evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import empyrical as ep
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class PortfolioBacktester:
    """Portfolio strategy backtesting engine"""
    
    def __init__(self, prices_dict, initial_capital=100000):
        """
        Initialize backtester
        
        Args:
            prices_dict (dict): Dictionary of price DataFrames for each asset
            initial_capital (float): Initial portfolio capital
        """
        self.prices = pd.DataFrame(prices_dict)
        self.initial_capital = initial_capital
        self.returns = self.prices.pct_change().dropna()
        
        print(f"✅ Backtester initialized with {len(self.prices)} trading days")
        print(f"  Initial capital: ${initial_capital:,.2f}")
        print(f"  Assets: {list(prices_dict.keys())}")
    
    def run_backtest(self, weights, rebalancing_freq='M', transaction_cost=0.001):
        """
        Run backtest with given weights
        
        Args:
            weights (dict): Portfolio weights for each asset
            rebalancing_freq (str): Rebalancing frequency ('D', 'W', 'M', 'Q', 'A')
            transaction_cost (float): Transaction cost as percentage
            
        Returns:
            dict: Backtest results
        """
        print(f"\n🚀 Running backtest with {rebalancing_freq} rebalancing...")
        
        capital = self.initial_capital
        dates = self.prices.index
        portfolio_value = [capital]
        daily_returns = [0]
        
        # Initial portfolio allocation
        shares = {}
        for asset in weights.keys():
            price = self.prices[asset].iloc[0]
            target_value = capital * weights[asset]
            shares[asset] = target_value / price
        
        # Define rebalancing dates
        if rebalancing_freq == 'D':
            rebalance_dates = dates
        else:
            freq_map = {'W': 'W-MON', 'M': 'MS', 'Q': 'QS', 'A': 'AS'}
            rebalance_dates = pd.date_range(
                start=dates[0], end=dates[-1], freq=freq_map.get(rebalancing_freq, 'MS')
            )
            rebalance_dates = [d for d in rebalance_dates if d in dates]
        
        print(f"  Total rebalancing events: {len(rebalance_dates)}")
        
        # Main backtesting loop
        transaction_costs_total = 0
        
        for i, date in enumerate(dates[1:], 1):
            # Calculate current portfolio value
            current_value = 0
            for asset in weights.keys():
                current_value += shares[asset] * self.prices[asset].iloc[i]
            
            # Calculate daily return
            daily_return = (current_value / portfolio_value[-1]) - 1
            daily_returns.append(daily_return)
            portfolio_value.append(current_value)
            
            # Rebalance if needed
            if date in rebalance_dates:
                transaction_cost_today = 0
                for asset in weights.keys():
                    current_asset_value = shares[asset] * self.prices[asset].iloc[i]
                    target_value = current_value * weights[asset]
                    
                    # Calculate transaction cost if rebalancing needed
                    if abs(current_asset_value - target_value) / target_value > 0.01:
                        value_change = abs(current_asset_value - target_value)
                        transaction_cost_today += value_change * transaction_cost
                        shares[asset] = target_value / self.prices[asset].iloc[i]
                
                transaction_costs_total += transaction_cost_today
                current_value -= transaction_cost_today
                portfolio_value[-1] = current_value
        
        # Create results series
        portfolio_series = pd.Series(portfolio_value, index=dates)
        returns_series = pd.Series(daily_returns, index=dates)
        
        print(f"✅ Backtest completed")
        print(f"  Final portfolio value: ${portfolio_series.iloc[-1]:,.2f}")
        print(f"  Total return: {(portfolio_series.iloc[-1]/self.initial_capital - 1)*100:.2f}%")
        print(f"  Total transaction costs: ${transaction_costs_total:,.2f}")
        
        return {
            'portfolio_value': portfolio_series,
            'returns': returns_series,
            'transaction_costs': transaction_costs_total,
            'rebalance_dates': rebalance_dates
        }
    
    def calculate_performance_metrics(self, returns_series, benchmark_returns=None, 
                                     risk_free_rate=0.02/252):
        """
        Calculate comprehensive performance metrics
        
        Args:
            returns_series (Series): Portfolio returns
            benchmark_returns (Series): Benchmark returns for comparison
            risk_free_rate (float): Daily risk-free rate
            
        Returns:
            dict: Performance metrics
        """
        returns_array = returns_series.values
        
        # Calculate basic metrics
        total_return = ep.cum_returns_final(returns_array)
        annual_return = ep.annual_return(returns_array, period='daily')
        annual_volatility = ep.annual_volatility(returns_array, period='daily')
        
        # Sharpe ratio
        sharpe_ratio = (annual_return - 0.02) / annual_volatility if annual_volatility > 0 else 0
        
        # Sortino ratio
        sortino_ratio = ep.sortino_ratio(returns_array, period='daily')
        
        # Maximum drawdown
        max_drawdown = ep.max_drawdown(returns_array)
        
        # Calmar ratio
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown < 0 else np.nan
        
        # Value at Risk
        var_95 = np.percentile(returns_array, 5)
        
        # Win rate
        win_rate = (returns_array > 0).sum() / len(returns_array)
        
        # Profit factor
        gross_profits = returns_array[returns_array > 0].sum()
        gross_losses = abs(returns_array[returns_array < 0].sum())
        profit_factor = gross_profits / gross_losses if gross_losses > 0 else np.inf
        
        # Benchmark comparison
        if benchmark_returns is not None:
            benchmark_array = benchmark_returns.values
            alpha = ep.alpha(returns_array, benchmark_array, risk_free=risk_free_rate)
            beta = ep.beta(returns_array, benchmark_array)
            information_ratio = ep.excess_sharpe(returns_array, benchmark_array)
            tracking_error = ep.tracking_error(returns_array, benchmark_array)
        else:
            alpha = beta = information_ratio = tracking_error = np.nan
        
        metrics = {
            'Total Return': total_return,
            'Annual Return': annual_return,
            'Annual Volatility': annual_volatility,
            'Sharpe Ratio': sharpe_ratio,
            'Sortino Ratio': sortino_ratio,
            'Max Drawdown': max_drawdown,
            'Calmar Ratio': calmar_ratio,
            'Win Rate': win_rate,
            'Profit Factor': profit_factor,
            'VaR 95%': var_95,
            'Alpha': alpha,
            'Beta': beta,
            'Information Ratio': information_ratio,
            'Tracking Error': tracking_error
        }
        
        print(f"✅ Performance metrics calculated")
        return metrics
    
    def compare_strategies(self, strategy_results, benchmark_results):
        """
        Compare strategy vs benchmark performance
        
        Args:
            strategy_results (dict): Strategy backtest results
            benchmark_results (dict): Benchmark backtest results
            
        Returns:
            DataFrame: Comparison table
        """
        print("\n📊 Comparing strategy vs benchmark...")
        
        strategy_metrics = self.calculate_performance_metrics(
            strategy_results['returns'], 
            benchmark_results['returns']
        )
        
        benchmark_metrics = self.calculate_performance_metrics(
            benchmark_results['returns']
        )
        
        # Create comparison table
        comparison_data = []
        
        metrics_to_compare = [
            ('Total Return', 'Total Return', 'format_percent'),
            ('Annual Return', 'Annual Return', 'format_percent'),
            ('Annual Volatility', 'Annual Volatility', 'format_percent'),
            ('Sharpe Ratio', 'Sharpe Ratio', 'format_float'),
            ('Max Drawdown', 'Max Drawdown', 'format_percent'),
            ('Win Rate', 'Win Rate', 'format_percent'),
            ('Alpha', 'Alpha', 'format_percent'),
            ('Beta', 'Beta', 'format_float')
        ]
        
        for display_name, metric_key, fmt in metrics_to_compare:
            strategy_val = strategy_metrics.get(metric_key, np.nan)
            benchmark_val = benchmark_metrics.get(metric_key, np.nan)
            
            if fmt == 'format_percent':
                strategy_display = f"{strategy_val*100:.2f}%"
                benchmark_display = f"{benchmark_val*100:.2f}%"
            else:
                strategy_display = f"{strategy_val:.3f}"
                benchmark_display = f"{benchmark_val:.3f}"
            
            # Calculate difference
            if not np.isnan(strategy_val) and not np.isnan(benchmark_val):
                if 'Ratio' in display_name or display_name == 'Alpha':
                    diff = strategy_val - benchmark_val
                    diff_display = f"{diff:+.3f}"
                elif display_name in ['Max Drawdown', 'Annual Volatility']:
                    diff = benchmark_val - strategy_val  # Negative is good
                    diff_display = f"{diff*100:+.2f}%"
                else:
                    diff = strategy_val - benchmark_val
                    diff_display = f"{diff*100:+.2f}%"
            else:
                diff_display = "N/A"
            
            comparison_data.append({
                'Metric': display_name,
                'Strategy': strategy_display,
                'Benchmark': benchmark_display,
                'Difference': diff_display
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Calculate final values comparison
        strategy_final = strategy_results['portfolio_value'].iloc[-1]
        benchmark_final = benchmark_results['portfolio_value'].iloc[-1]
        outperformance = (strategy_final / benchmark_final - 1) * 100
        
        print(f"\n💰 Final Portfolio Values:")
        print(f"  Strategy: ${strategy_final:,.2f}")
        print(f"  Benchmark: ${benchmark_final:,.2f}")
        print(f"  Outperformance: {outperformance:+.2f}%")
        
        return comparison_df, strategy_metrics, benchmark_metrics, outperformance
    
    def plot_backtest_results(self, strategy_results, benchmark_results, 
                            comparison_df, outperformance, save_path=None):
        """
        Plot comprehensive backtest results
        
        Args:
            strategy_results (dict): Strategy backtest results
            benchmark_results (dict): Benchmark backtest results
            comparison_df (DataFrame): Performance comparison
            outperformance (float): Outperformance percentage
            save_path (str): Path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Cumulative Returns
        strategy_cumulative = (1 + strategy_results['returns']).cumprod() - 1
        benchmark_cumulative = (1 + benchmark_results['returns']).cumprod() - 1
        
        axes[0, 0].plot(strategy_cumulative.index, strategy_cumulative.values * 100,
                       color='green', linewidth=2, label='Strategy')
        axes[0, 0].plot(benchmark_cumulative.index, benchmark_cumulative.values * 100,
                       color='blue', linewidth=2, label='Benchmark')
        
        axes[0, 0].fill_between(strategy_cumulative.index,
                               strategy_cumulative.values * 100,
                               benchmark_cumulative.values * 100,
                               where=(strategy_cumulative.values > benchmark_cumulative.values),
                               color='green', alpha=0.3, label='Outperformance')
        
        axes[0, 0].set_title('Cumulative Returns Comparison', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Date', fontsize=12)
        axes[0, 0].set_ylabel('Cumulative Return (%)', fontsize=12)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Portfolio Value
        axes[0, 1].plot(strategy_results['portfolio_value'].index,
                       strategy_results['portfolio_value'].values,
                       color='green', linewidth=2, label='Strategy')
        axes[0, 1].plot(benchmark_results['portfolio_value'].index,
                       benchmark_results['portfolio_value'].values,
                       color='blue', linewidth=2, label='Benchmark')
        
        axes[0, 1].set_title('Portfolio Value Over Time', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Date', fontsize=12)
        axes[0, 1].set_ylabel('Portfolio Value ($)', fontsize=12)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Drawdown Analysis
        def calculate_drawdown(returns_series):
            cumulative = (1 + returns_series).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            return drawdown
        
        strategy_dd = calculate_drawdown(strategy_results['returns'])
        benchmark_dd = calculate_drawdown(benchmark_results['returns'])
        
        axes[1, 0].fill_between(strategy_dd.index, strategy_dd.values * 100, 0,
                               color='green', alpha=0.5, label='Strategy Drawdown')
        axes[1, 0].fill_between(benchmark_dd.index, benchmark_dd.values * 100, 0,
                               color='blue', alpha=0.3, label='Benchmark Drawdown')
        
        axes[1, 0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        axes[1, 0].set_title('Portfolio Drawdown Analysis', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Date', fontsize=12)
        axes[1, 0].set_ylabel('Drawdown (%)', fontsize=12)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Returns Distribution
        axes[1, 1].hist(strategy_results['returns'].values * 100, bins=50,
                       color='green', alpha=0.6, edgecolor='black',
                       label='Strategy Returns')
        axes[1, 1].hist(benchmark_results['returns'].values * 100, bins=50,
                       color='blue', alpha=0.6, edgecolor='black',
                       label='Benchmark Returns')
        
        axes[1, 1].axvline(x=0, color='red', linestyle='--', linewidth=1)
        axes[1, 1].set_title('Daily Returns Distribution', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Daily Return (%)', fontsize=12)
        axes[1, 1].set_ylabel('Frequency', fontsize=12)
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Backtest results plot saved to {save_path}")
        
        plt.show()
        
        # Print summary
        print(f"\n📈 BACKTESTING SUMMARY:")
        print(f"  Strategy Outperformance: {outperformance:+.2f}%")
        print(f"  Initial Capital: ${self.initial_capital:,.2f}")
        print(f"  Final Strategy Value: ${strategy_results['portfolio_value'].iloc[-1]:,.2f}")
        print(f"  Final Benchmark Value: ${benchmark_results['portfolio_value'].iloc[-1]:,.2f}")
    
    def save_results(self, strategy_results, benchmark_results, 
                    strategy_metrics, benchmark_metrics, 
                    comparison_df, output_dir='results'):
        """
        Save backtesting results
        
        Args:
            strategy_results (dict): Strategy backtest results
            benchmark_results (dict): Benchmark backtest results
            strategy_metrics (dict): Strategy performance metrics
            benchmark_metrics (dict): Benchmark performance metrics
            comparison_df (DataFrame): Performance comparison
            output_dir (str): Output directory
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Save portfolio values
        portfolio_values = pd.DataFrame({
            'Date': strategy_results['portfolio_value'].index,
            'Strategy_Value': strategy_results['portfolio_value'].values,
            'Benchmark_Value': benchmark_results['portfolio_value'].values
        })
        portfolio_values.to_csv(f'{output_dir}/backtest_portfolio_values.csv', index=False)
        
        # Save returns
        returns_data = pd.DataFrame({
            'Date': strategy_results['returns'].index,
            'Strategy_Return': strategy_results['returns'].values,
            'Benchmark_Return': benchmark_results['returns'].values
        })
        returns_data.to_csv(f'{output_dir}/backtest_returns.csv', index=False)
        
        # Save metrics
        metrics_data = pd.DataFrame({
            'Strategy': strategy_metrics,
            'Benchmark': benchmark_metrics
        })
        metrics_data.to_csv(f'{output_dir}/backtest_metrics.csv')
        
        # Save comparison
        comparison_df.to_csv(f'{output_dir}/backtest_comparison.csv', index=False)
        
        print(f"✅ Backtesting results saved to {output_dir}/")
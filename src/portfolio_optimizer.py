"""
Portfolio optimization module using Modern Portfolio Theory.
Implements Efficient Frontier calculation and portfolio optimization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from pypfopt import EfficientFrontier
from pypfopt import risk_models
from pypfopt import expected_returns
from pypfopt import plotting
import cvxpy as cp
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class PortfolioOptimizer:
    """Modern Portfolio Theory optimization"""
    
    def __init__(self, risk_free_rate=0.02):
        """
        Initialize portfolio optimizer
        
        Args:
            risk_free_rate (float): Risk-free rate for Sharpe ratio
        """
        self.risk_free_rate = risk_free_rate
        self.expected_returns = None
        self.covariance_matrix = None
        self.tickers = None
        
    def prepare_inputs(self, expected_returns_dict, covariance_matrix, tickers=None):
        """
        Prepare inputs for optimization
        
        Args:
            expected_returns_dict (dict): Expected returns for each asset
            covariance_matrix (DataFrame): Covariance matrix
            tickers (list): List of asset tickers
        """
        self.expected_returns = pd.Series(expected_returns_dict)
        self.covariance_matrix = covariance_matrix
        
        if tickers is None:
            self.tickers = list(expected_returns_dict.keys())
        else:
            self.tickers = tickers
        
        print("✅ Inputs prepared for portfolio optimization")
        print(f"  Assets: {self.tickers}")
        print(f"  Expected Returns: {self.expected_returns.to_dict()}")
    
    def optimize_max_sharpe(self):
        """
        Optimize for maximum Sharpe ratio
        
        Returns:
            dict: Optimal weights and performance metrics
        """
        print("🔍 Optimizing for maximum Sharpe ratio...")
        
        ef = EfficientFrontier(self.expected_returns, self.covariance_matrix)
        ef.add_constraint(lambda x: x >= 0)  # No short selling
        ef.add_constraint(lambda x: cp.sum(x) == 1)  # Fully invested
        
        weights = ef.max_sharpe(risk_free_rate=self.risk_free_rate)
        cleaned_weights = ef.clean_weights()
        expected_return, expected_volatility, sharpe_ratio = ef.portfolio_performance(
            verbose=False, risk_free_rate=self.risk_free_rate
        )
        
        print(f"✅ Maximum Sharpe portfolio found")
        print(f"  Expected Return: {expected_return*100:.2f}%")
        print(f"  Expected Volatility: {expected_volatility*100:.2f}%")
        print(f"  Sharpe Ratio: {sharpe_ratio:.3f}")
        
        return {
            'weights': cleaned_weights,
            'expected_return': expected_return,
            'expected_volatility': expected_volatility,
            'sharpe_ratio': sharpe_ratio,
            'portfolio_type': 'max_sharpe'
        }
    
    def optimize_min_volatility(self):
        """
        Optimize for minimum volatility
        
        Returns:
            dict: Optimal weights and performance metrics
        """
        print("🔍 Optimizing for minimum volatility...")
        
        ef = EfficientFrontier(self.expected_returns, self.covariance_matrix)
        ef.add_constraint(lambda x: x >= 0)
        ef.add_constraint(lambda x: cp.sum(x) == 1)
        
        weights = ef.min_volatility()
        cleaned_weights = ef.clean_weights()
        expected_return, expected_volatility, sharpe_ratio = ef.portfolio_performance(
            verbose=False, risk_free_rate=self.risk_free_rate
        )
        
        print(f"✅ Minimum volatility portfolio found")
        print(f"  Expected Return: {expected_return*100:.2f}%")
        print(f"  Expected Volatility: {expected_volatility*100:.2f}%")
        print(f"  Sharpe Ratio: {sharpe_ratio:.3f}")
        
        return {
            'weights': cleaned_weights,
            'expected_return': expected_return,
            'expected_volatility': expected_volatility,
            'sharpe_ratio': sharpe_ratio,
            'portfolio_type': 'min_vol'
        }
    
    def optimize_target_return(self, target_return):
        """
        Optimize for target return
        
        Args:
            target_return (float): Target annual return
            
        Returns:
            dict: Optimal weights and performance metrics
        """
        print(f"🔍 Optimizing for target return of {target_return*100:.1f}%...")
        
        ef = EfficientFrontier(self.expected_returns, self.covariance_matrix)
        ef.add_constraint(lambda x: x >= 0)
        ef.add_constraint(lambda x: cp.sum(x) == 1)
        
        try:
            ef.efficient_return(target_return=target_return)
            cleaned_weights = ef.clean_weights()
            expected_return, expected_volatility, sharpe_ratio = ef.portfolio_performance(
                verbose=False, risk_free_rate=self.risk_free_rate
            )
            
            print(f"✅ Target return portfolio found")
            print(f"  Expected Return: {expected_return*100:.2f}%")
            print(f"  Expected Volatility: {expected_volatility*100:.2f}%")
            print(f"  Sharpe Ratio: {sharpe_ratio:.3f}")
            
            return {
                'weights': cleaned_weights,
                'expected_return': expected_return,
                'expected_volatility': expected_volatility,
                'sharpe_ratio': sharpe_ratio,
                'portfolio_type': f'target_return_{int(target_return*100)}'
            }
            
        except Exception as e:
            print(f"❌ Could not achieve target return: {e}")
            return None
    
    def generate_efficient_frontier(self, n_portfolios=10000):
        """
        Generate efficient frontier through Monte Carlo simulation
        
        Args:
            n_portfolios (int): Number of random portfolios to generate
            
        Returns:
            dict: Efficient frontier data
        """
        print(f"📈 Generating efficient frontier with {n_portfolios:,} random portfolios...")
        
        n_assets = len(self.tickers)
        mu = np.array([self.expected_returns[t] for t in self.tickers])
        Sigma = self.covariance_matrix.values
        
        portfolio_returns = []
        portfolio_volatilities = []
        portfolio_sharpes = []
        portfolio_weights = []
        
        np.random.seed(42)
        
        for _ in range(n_portfolios):
            # Generate random weights
            weights = np.random.dirichlet(np.ones(n_assets))
            
            # Calculate portfolio statistics
            port_return = np.dot(weights, mu)
            port_volatility = np.sqrt(np.dot(weights.T, np.dot(Sigma, weights)))
            sharpe_ratio = (port_return - self.risk_free_rate) / port_volatility if port_volatility > 0 else 0
            
            portfolio_returns.append(port_return)
            portfolio_volatilities.append(port_volatility)
            portfolio_sharpes.append(sharpe_ratio)
            portfolio_weights.append(weights)
        
        # Find optimal portfolios
        max_sharpe_idx = np.argmax(portfolio_sharpes)
        min_vol_idx = np.argmin(portfolio_volatilities)
        
        print(f"✅ Efficient frontier generated")
        
        return {
            'returns': np.array(portfolio_returns),
            'volatilities': np.array(portfolio_volatilities),
            'sharpes': np.array(portfolio_sharpes),
            'weights': portfolio_weights,
            'max_sharpe_idx': max_sharpe_idx,
            'min_vol_idx': min_vol_idx
        }
    
    def plot_efficient_frontier(self, frontier_data, portfolio_results, save_path=None):
        """
        Plot efficient frontier visualization
        
        Args:
            frontier_data (dict): Efficient frontier data
            portfolio_results (dict): Portfolio optimization results
            save_path (str): Path to save the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Efficient Frontier
        scatter = axes[0].scatter(frontier_data['volatilities'] * 100,
                                 frontier_data['returns'] * 100,
                                 c=frontier_data['sharpes'],
                                 cmap='viridis', alpha=0.6, s=10)
        
        # Mark optimal portfolios
        axes[0].scatter(frontier_data['volatilities'][frontier_data['max_sharpe_idx']] * 100,
                       frontier_data['returns'][frontier_data['max_sharpe_idx']] * 100,
                       color='red', s=200, marker='*', label='Max Sharpe')
        
        axes[0].scatter(frontier_data['volatilities'][frontier_data['min_vol_idx']] * 100,
                       frontier_data['returns'][frontier_data['min_vol_idx']] * 100,
                       color='green', s=200, marker='*', label='Min Volatility')
        
        # Mark individual assets
        for i, ticker in enumerate(self.tickers):
            asset_vol = np.sqrt(self.covariance_matrix.iloc[i, i])
            axes[0].scatter(asset_vol * 100, self.expected_returns[ticker] * 100,
                           color='blue', s=150, marker='o', label=ticker,
                           edgecolors='black', linewidth=2)
        
        axes[0].set_title('Efficient Frontier', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Annual Volatility (%)', fontsize=12)
        axes[0].set_ylabel('Annual Return (%)', fontsize=12)
        axes[0].legend(loc='upper left')
        axes[0].grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=axes[0], label='Sharpe Ratio')
        
        # Plot 2: Portfolio Weights Comparison
        x = np.arange(len(self.tickers))
        width = 0.35
        
        if 'max_sharpe' in portfolio_results:
            max_sharpe_weights = [portfolio_results['max_sharpe']['weights'][t] 
                                 for t in self.tickers]
            axes[1].bar(x - width/2, max_sharpe_weights, width,
                       color='red', alpha=0.7, label='Max Sharpe')
        
        if 'min_vol' in portfolio_results:
            min_vol_weights = [portfolio_results['min_vol']['weights'][t] 
                              for t in self.tickers]
            axes[1].bar(x + width/2, min_vol_weights, width,
                       color='green', alpha=0.7, label='Min Volatility')
        
        axes[1].set_title('Optimal Portfolio Weights', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Asset', fontsize=12)
        axes[1].set_ylabel('Weight', fontsize=12)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(self.tickers)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Efficient frontier plot saved to {save_path}")
        
        plt.show()
    
    def recommend_portfolio(self, portfolio_results, risk_tolerance='moderate'):
        """
        Recommend optimal portfolio based on risk tolerance
        
        Args:
            portfolio_results (dict): Portfolio optimization results
            risk_tolerance (str): 'conservative', 'moderate', or 'aggressive'
            
        Returns:
            dict: Recommended portfolio
        """
        print(f"\n🎯 Portfolio Recommendation for {risk_tolerance.upper()} risk tolerance")
        
        if risk_tolerance.lower() == 'conservative':
            selected_portfolio = 'min_vol'
            reason = "Conservative investors prioritize capital preservation"
        elif risk_tolerance.lower() == 'aggressive':
            selected_portfolio = 'max_sharpe'
            reason = "Aggressive investors seek maximum risk-adjusted returns"
        else:  # moderate
            selected_portfolio = 'max_sharpe'
            reason = "Maximum Sharpe ratio offers optimal risk-return tradeoff"
        
        if selected_portfolio in portfolio_results:
            portfolio = portfolio_results[selected_portfolio]
            
            print(f"\n✅ RECOMMENDED PORTFOLIO: {selected_portfolio.replace('_', ' ').title()}")
            print(f"  Reasoning: {reason}")
            
            print(f"\n📊 Portfolio Composition:")
            for ticker, weight in portfolio['weights'].items():
                print(f"  {ticker}: {weight*100:6.2f}%")
            
            print(f"\n🎯 Expected Performance:")
            print(f"  Expected Annual Return: {portfolio['expected_return']*100:.2f}%")
            print(f"  Expected Annual Volatility: {portfolio['expected_volatility']*100:.2f}%")
            print(f"  Sharpe Ratio: {portfolio['sharpe_ratio']:.3f}")
            
            return portfolio
        else:
            print(f"❌ Selected portfolio type '{selected_portfolio}' not found in results")
            return None
    
    def save_results(self, portfolio_results, frontier_data, output_dir='results'):
        """
        Save portfolio optimization results
        
        Args:
            portfolio_results (dict): Portfolio optimization results
            frontier_data (dict): Efficient frontier data
            output_dir (str): Output directory
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Save portfolio weights
        weights_df = pd.DataFrame({
            portfolio_type: results['weights']
            for portfolio_type, results in portfolio_results.items()
        }).T
        
        weights_df.to_csv(f'{output_dir}/portfolio_weights.csv')
        
        # Save performance metrics
        performance_data = []
        for portfolio_type, results in portfolio_results.items():
            performance_data.append({
                'portfolio': portfolio_type,
                'expected_return': results['expected_return'],
                'expected_volatility': results['expected_volatility'],
                'sharpe_ratio': results['sharpe_ratio']
            })
        
        performance_df = pd.DataFrame(performance_data)
        performance_df.to_csv(f'{output_dir}/portfolio_performance.csv', index=False)
        
        # Save efficient frontier data
        frontier_df = pd.DataFrame({
            'returns': frontier_data['returns'],
            'volatilities': frontier_data['volatilities'],
            'sharpes': frontier_data['sharpes']
        })
        frontier_df.to_csv(f'{output_dir}/efficient_frontier.csv', index=False)
        
        print(f"✅ Portfolio optimization results saved to {output_dir}/")
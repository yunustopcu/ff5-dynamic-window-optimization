#!/usr/bin/env python3
"""
dmh-ff5 multi-horizon comparative analysis
comprehensive comparison of 1-month vs 3-month prediction horizons
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import logging
import sys
from scipy import stats
from scipy.stats import pearsonr, spearmanr
import matplotlib.dates as mdates
from pandas.tseries.offsets import MonthEnd
import warnings
warnings.filterwarnings('ignore')

# publication-quality plot settings
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['savefig.bbox'] = 'tight'
plt.rcParams['savefig.format'] = 'pdf'
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']

# dmh-ff5 publication color palette
DMH_COLORS = {
    'primary_blue': '#2E4A62',
    'primary_red': '#C73E1D',
    'secondary_green': '#4A7C59',
    'secondary_orange': '#D97506',
    'neutral_gray': '#6B7280',
    'light_blue': '#7FB3D3',
    'light_red': '#F87171',
    'light_green': '#86EFAC',
    'dark_gray': '#374151',
    'recession_gray': '#E5E7EB'
}

# color sequences for multiple series
DMH_SEQUENCE = [
    DMH_COLORS['primary_blue'], 
    DMH_COLORS['primary_red'],
    DMH_COLORS['secondary_green'], 
    DMH_COLORS['secondary_orange'],
    DMH_COLORS['neutral_gray'],
    DMH_COLORS['light_blue']
]

# configuration
RESULTS_1MONTH = Path('look_back_analysis_1month')
RESULTS_3MONTH = Path('look_back_analysis_3month')
OUTPUT_DIR = Path('comparative_analysis_results')
OUTPUT_DIR.mkdir(exist_ok=True)

# nber recession dates for visualization
RECESSION_PERIODS = [
    ('1973-11-30', '1975-03-31'),
    ('1980-01-31', '1980-07-31'),
    ('1981-07-31', '1982-11-30'),
    ('1990-07-31', '1991-03-31'),
    ('2001-03-31', '2001-11-30'),
    ('2007-12-31', '2009-06-30')
]

class MultiHorizonComparator:
    def __init__(self):
        self.results_1m = {}
        self.results_3m = {}
        self.comparative_metrics = {}
        self.setup_logging()
        
    def setup_logging(self):
        """setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(OUTPUT_DIR / 'comparative_analysis.log'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def load_all_results(self):
        """load results from both 1-month and 3-month analyses"""
        self.logger.info("loading results from both horizons...")
        try:
            self.results_1m = {
                'complete': pd.read_csv(RESULTS_1MONTH / 'complete_results.csv'),
                'oracle': pd.read_csv(RESULTS_1MONTH / 'oracle_results.csv'),
                'optimal_windows': pd.read_csv(RESULTS_1MONTH / 'optimal_windows_time_series.csv'),
                'window_performance': pd.read_csv(RESULTS_1MONTH / 'window_performance_summary.csv'),
                'portfolio_performance': pd.read_csv(RESULTS_1MONTH / 'portfolio_type_performance.csv'),
                'significance': pd.read_csv(RESULTS_1MONTH / 'statistical_significance.csv')
            }
            
            # Convert dates
            self.results_1m['complete']['date'] = pd.to_datetime(self.results_1m['complete']['date'])
            self.results_1m['oracle']['date'] = pd.to_datetime(self.results_1m['oracle']['date'])
            self.results_1m['optimal_windows']['date'] = pd.to_datetime(self.results_1m['optimal_windows']['date'])
            
            self.logger.info(f"Loaded 1-month results: {len(self.results_1m['complete'])} observations")
            
        except Exception as e:
            self.logger.error(f"Error loading 1-month results: {e}")
            raise
            
        # Load 3-month results
        try:
            self.results_3m = {
                'complete': pd.read_csv(RESULTS_3MONTH / 'complete_results.csv'),
                'oracle': pd.read_csv(RESULTS_3MONTH / 'oracle_results.csv'),
                'optimal_windows': pd.read_csv(RESULTS_3MONTH / 'optimal_windows_time_series.csv'),
                'window_performance': pd.read_csv(RESULTS_3MONTH / 'window_performance_summary.csv'),
                'portfolio_performance': pd.read_csv(RESULTS_3MONTH / 'portfolio_type_performance.csv'),
                'significance': pd.read_csv(RESULTS_3MONTH / 'statistical_significance.csv')
            }
            
            # Convert dates
            self.results_3m['complete']['date'] = pd.to_datetime(self.results_3m['complete']['date'])
            self.results_3m['oracle']['date'] = pd.to_datetime(self.results_3m['oracle']['date'])
            self.results_3m['optimal_windows']['date'] = pd.to_datetime(self.results_3m['optimal_windows']['date'])
            
            self.logger.info(f"Loaded 3-month results: {len(self.results_3m['complete'])} observations")
            
        except Exception as e:
            self.logger.error(f"Error loading 3-month results: {e}")
            raise
            
        self.logger.info("All results loaded successfully")
        
    def calculate_comparative_metrics(self):
        """Calculate key comparative metrics between horizons"""
        self.logger.info("Calculating comparative metrics...")
        
        # 1. Oracle Performance Comparison
        oracle_1m_mae = self.results_1m['oracle']['oracle_abs_error'].mean()
        oracle_3m_mae = self.results_3m['oracle']['oracle_abs_error'].mean()
        
        # 2. Best Fixed Window Comparison
        best_1m_window = self.results_1m['window_performance'].set_index('window')['Mean_MAE'].idxmin()
        best_3m_window = self.results_3m['window_performance'].set_index('window')['Mean_MAE'].idxmin()
        
        best_1m_mae = self.results_1m['window_performance'].set_index('window').loc[best_1m_window, 'Mean_MAE']
        best_3m_mae = self.results_3m['window_performance'].set_index('window').loc[best_3m_window, 'Mean_MAE']
        
        # 3. Oracle Improvement Calculation
        oracle_improvement_1m = ((best_1m_mae - oracle_1m_mae) / best_1m_mae) * 100
        oracle_improvement_3m = ((best_3m_mae - oracle_3m_mae) / best_3m_mae) * 100
        
        # 4. Predictability Metrics
        valid_1m = self.results_1m['complete'].dropna(subset=['abs_error'])
        valid_3m = self.results_3m['complete'].dropna(subset=['abs_error'])
        
        # Calculate prediction accuracy metrics
        predictability_1m = 1 / valid_1m['abs_error'].mean()  # Higher = more predictable
        predictability_3m = 1 / valid_3m['abs_error'].mean()
        
        # 5. Window Preference Analysis
        optimal_counts_1m = valid_1m.loc[
            valid_1m.groupby(['date', 'portfolio'])['abs_error'].idxmin()
        ]['window'].value_counts().sort_index()
        
        optimal_counts_3m = valid_3m.loc[
            valid_3m.groupby(['date', 'portfolio'])['abs_error'].idxmin()
        ]['window'].value_counts().sort_index()
        
        # 6. Factor Loading Stability (R-squared comparison)
        r2_1m_mean = valid_1m['r_squared'].mean()
        r2_3m_mean = valid_3m['r_squared'].mean()
        
        self.comparative_metrics = {
            'oracle_performance': {
                '1month_mae': oracle_1m_mae,
                '3month_mae': oracle_3m_mae,
                'improvement_1m': oracle_improvement_1m,
                'improvement_3m': oracle_improvement_3m
            },
            'best_windows': {
                '1month': best_1m_window,
                '3month': best_3m_window,
                '1month_mae': best_1m_mae,
                '3month_mae': best_3m_mae
            },
            'predictability': {
                '1month': predictability_1m,
                '3month': predictability_3m,
                'ratio': predictability_1m / predictability_3m
            },
            'factor_stability': {
                '1month_r2': r2_1m_mean,
                '3month_r2': r2_3m_mean,
                'stability_improvement': r2_3m_mean - r2_1m_mean
            },
            'window_preferences': {
                '1month': optimal_counts_1m,
                '3month': optimal_counts_3m
            }
        }
        
        self.logger.info("Comparative metrics calculated")
        
    def create_performance_comparison(self):
        """Create individual high-quality PDF performance comparison plots"""
        self.logger.info("Creating individual performance comparison visualizations...")
        
        # Prepare common data
        oracle_1m_monthly = self.results_1m['oracle'].groupby('date')['oracle_abs_error'].mean()
        oracle_3m_monthly = self.results_3m['oracle'].groupby('date')['oracle_abs_error'].mean()
        common_dates = oracle_1m_monthly.index.intersection(oracle_3m_monthly.index)
        
        valid_1m = self.results_1m['complete'].dropna(subset=['abs_error'])
        valid_3m = self.results_3m['complete'].dropna(subset=['abs_error'])
        
        # 1. Oracle Performance Over Time
        fig, ax = plt.subplots(figsize=(14, 8))
        
        ax.plot(common_dates, oracle_1m_monthly.loc[common_dates], 
               label='1-Month Oracle', linewidth=3, alpha=0.9, color=DMH_COLORS['primary_blue'])
        ax.plot(common_dates, oracle_3m_monthly.loc[common_dates], 
               label='3-Month Oracle', linewidth=3, alpha=0.9, color=DMH_COLORS['primary_red'])
        
        # Add recession shading
        for start, end in RECESSION_PERIODS:
            recession_start = pd.to_datetime(start)
            recession_end = pd.to_datetime(end)
            if recession_start >= common_dates.min() and recession_end <= common_dates.max():
                ax.axvspan(recession_start, recession_end, alpha=0.15, color=DMH_COLORS['recession_gray'])
        
        ax.set_title('Oracle Strategy Performance Comparison', fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Mean Absolute Error (%)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'oracle_performance_comparison.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Oracle Improvement Distribution
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Calculate oracle improvements
        best_1m_by_date = valid_1m.groupby('date').apply(
            lambda x: x.groupby('window')['abs_error'].mean().min()
        )
        best_3m_by_date = valid_3m.groupby('date').apply(
            lambda x: x.groupby('window')['abs_error'].mean().min()
        )
        
        oracle_1m_by_date = self.results_1m['oracle'].groupby('date')['oracle_abs_error'].mean()
        oracle_3m_by_date = self.results_3m['oracle'].groupby('date')['oracle_abs_error'].mean()
        
        improvement_1m = ((best_1m_by_date - oracle_1m_by_date) / best_1m_by_date * 100).dropna()
        improvement_3m = ((best_3m_by_date - oracle_3m_by_date) / best_3m_by_date * 100).dropna()
        
        ax.hist(improvement_1m, bins=30, alpha=0.7, label='1-Month', 
               color=DMH_COLORS['primary_blue'], density=True, edgecolor='white', linewidth=0.5)
        ax.hist(improvement_3m, bins=30, alpha=0.7, label='3-Month', 
               color=DMH_COLORS['primary_red'], density=True, edgecolor='white', linewidth=0.5)
        
        ax.axvline(improvement_1m.mean(), color=DMH_COLORS['primary_blue'], linestyle='--', linewidth=2,
                  label=f'1-Month Mean: {improvement_1m.mean():.1f}%')
        ax.axvline(improvement_3m.mean(), color=DMH_COLORS['primary_red'], linestyle='--', linewidth=2,
                  label=f'3-Month Mean: {improvement_3m.mean():.1f}%')
        
        ax.set_title('Distribution of Oracle Improvements', fontweight='bold')
        ax.set_xlabel('Oracle Improvement (%)')
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'oracle_improvement_distribution.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Window Performance Comparison
        fig, ax = plt.subplots(figsize=(12, 8))
        
        windows_1m = self.results_1m['window_performance'].set_index('window')['Mean_MAE']
        windows_3m = self.results_3m['window_performance'].set_index('window')['Mean_MAE']
        common_windows = windows_1m.index.intersection(windows_3m.index)
        
        x = np.arange(len(common_windows))
        width = 0.35
        
        ax.bar(x - width/2, windows_1m.loc[common_windows], width, 
               label='1-Month Horizon', alpha=0.8, color=DMH_COLORS['primary_blue'])
        ax.bar(x + width/2, windows_3m.loc[common_windows], width,
               label='3-Month Horizon', alpha=0.8, color=DMH_COLORS['primary_red'])
        
        ax.set_title('Window Performance Comparison', fontweight='bold')
        ax.set_xlabel('Look-Back Window (Months)')
        ax.set_ylabel('Mean Absolute Error (%)')
        ax.set_xticks(x)
        ax.set_xticklabels(common_windows)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'window_performance_comparison.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Optimal Window Distribution
        fig, ax = plt.subplots(figsize=(12, 8))
        
        optimal_1m = self.comparative_metrics['window_preferences']['1month']
        optimal_3m = self.comparative_metrics['window_preferences']['3month']
        
        optimal_1m_pct = (optimal_1m / optimal_1m.sum() * 100)
        optimal_3m_pct = (optimal_3m / optimal_3m.sum() * 100)
        common_windows_opt = optimal_1m_pct.index.intersection(optimal_3m_pct.index)
        
        x = np.arange(len(common_windows_opt))
        width = 0.35
        
        ax.bar(x - width/2, optimal_1m_pct.loc[common_windows_opt], width,
               label='1-Month Horizon', alpha=0.8, color=DMH_COLORS['primary_blue'])
        ax.bar(x + width/2, optimal_3m_pct.loc[common_windows_opt], width,
               label='3-Month Horizon', alpha=0.8, color=DMH_COLORS['primary_red'])
        
        ax.set_title('Optimal Window Distribution Comparison', fontweight='bold')
        ax.set_xlabel('Look-Back Window (Months)')
        ax.set_ylabel('Percentage Optimal (%)')
        ax.set_xticks(x)
        ax.set_xticklabels(common_windows_opt)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'optimal_window_distribution.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 5. Optimal Windows Over Time
        fig, ax = plt.subplots(figsize=(16, 8))
        
        opt_windows_1m = self.results_1m['optimal_windows'].set_index('date')['optimal_window']
        opt_windows_3m = self.results_3m['optimal_windows'].set_index('date')['optimal_window']
        common_dates_opt = opt_windows_1m.index.intersection(opt_windows_3m.index)
        
        ax.plot(common_dates_opt, opt_windows_1m.loc[common_dates_opt], 
               label='1-Month Horizon', linewidth=3, alpha=0.9, color=DMH_COLORS['primary_blue'])
        ax.plot(common_dates_opt, opt_windows_3m.loc[common_dates_opt],
               label='3-Month Horizon', linewidth=3, alpha=0.9, color=DMH_COLORS['primary_red'])
        
        # Add recession shading
        for start, end in RECESSION_PERIODS:
            recession_start = pd.to_datetime(start)
            recession_end = pd.to_datetime(end)
            if recession_start >= common_dates_opt.min() and recession_end <= common_dates_opt.max():
                ax.axvspan(recession_start, recession_end, alpha=0.15, color=DMH_COLORS['recession_gray'])
        
        ax.set_title('Optimal Window Evolution Comparison', fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Optimal Window (Months)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'optimal_windows_over_time.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 6. Rolling Correlation Between Horizons
        fig, ax = plt.subplots(figsize=(16, 8))
        
        window_correlation = []
        window_dates = []
        
        for i in range(24, len(common_dates_opt)):  # 2-year rolling window
            subset_dates = common_dates_opt[i-24:i]
            corr, _ = pearsonr(opt_windows_1m.loc[subset_dates], opt_windows_3m.loc[subset_dates])
            window_correlation.append(corr)
            window_dates.append(subset_dates[-1])
        
        ax.plot(window_dates, window_correlation, linewidth=3, color=DMH_COLORS['secondary_green'])
        ax.axhline(y=0, color=DMH_COLORS['dark_gray'], linestyle='--', alpha=0.7, linewidth=2)
        ax.axhline(y=0.5, color=DMH_COLORS['secondary_orange'], linestyle='--', alpha=0.7, 
                  linewidth=2, label='Moderate Correlation')
        
        ax.set_title('Rolling Correlation of Optimal Windows (24-Month Window)', fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Correlation')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'rolling_correlation_optimal_windows.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 7. Performance Gap Over Time
        fig, ax = plt.subplots(figsize=(16, 8))
        
        oracle_gap = oracle_3m_monthly.loc[common_dates] - oracle_1m_monthly.loc[common_dates]
        
        ax.plot(common_dates, oracle_gap, linewidth=3, color=DMH_COLORS['secondary_green'])
        ax.axhline(y=0, color=DMH_COLORS['dark_gray'], linestyle='--', alpha=0.7, linewidth=2)
        ax.fill_between(common_dates, 0, oracle_gap, alpha=0.3, color=DMH_COLORS['secondary_green'])
        
        # Add recession shading
        for start, end in RECESSION_PERIODS:
            recession_start = pd.to_datetime(start)
            recession_end = pd.to_datetime(end)
            if recession_start >= common_dates.min() and recession_end <= common_dates.max():
                ax.axvspan(recession_start, recession_end, alpha=0.15, color=DMH_COLORS['recession_gray'])
        
        ax.set_title('Oracle Performance Gap (3-Month - 1-Month MAE)', fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('MAE Difference (%)')
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'oracle_performance_gap.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info("Individual performance comparison PDFs created:")
        self.logger.info("  • oracle_performance_comparison.pdf")
        self.logger.info("  • oracle_improvement_distribution.pdf")
        self.logger.info("  • window_performance_comparison.pdf")
        self.logger.info("  • optimal_window_distribution.pdf")
        self.logger.info("  • optimal_windows_over_time.pdf")
        self.logger.info("  • rolling_correlation_optimal_windows.pdf")
        self.logger.info("  • oracle_performance_gap.pdf")
        
    def analyze_regime_dependence(self):
        """Analyze how performance varies across market regimes"""
        self.logger.info("Analyzing regime-dependent performance...")
        
        # Load factor data to calculate market volatility regimes
        try:
            factors_1m = pd.read_csv(Path('ff5_data') / 'ff5_factors.csv')
            factors_1m['Date'] = pd.to_datetime(factors_1m['Date'])
            factors_1m = factors_1m.set_index('Date')
        except:
            self.logger.warning("Could not load factor data for regime analysis")
            return
        
        # Calculate rolling market volatility
        rolling_vol = factors_1m['Mkt-RF'].rolling(window=12).std() * np.sqrt(12)
        vol_median = rolling_vol.median()
        
        # Classify dates into regimes
        high_vol_dates = rolling_vol[rolling_vol > vol_median].index
        low_vol_dates = rolling_vol[rolling_vol <= vol_median].index
        
        # Recession dates
        recession_dates = []
        for start, end in RECESSION_PERIODS:
            recession_dates.extend(pd.date_range(start, end, freq='M'))
        recession_dates = set(recession_dates)
        
        # Analyze performance by regime
        regime_analysis = {}
        
        for horizon, results in [('1month', self.results_1m), ('3month', self.results_3m)]:
            oracle_data = results['oracle'].set_index('date')
            
            regime_performance = {}
            
            # High volatility regime
            high_vol_performance = oracle_data[oracle_data.index.isin(high_vol_dates)]['oracle_abs_error']
            regime_performance['high_volatility'] = {
                'mean_mae': high_vol_performance.mean(),
                'median_mae': high_vol_performance.median(),
                'std_mae': high_vol_performance.std(),
                'count': len(high_vol_performance)
            }
            
            # Low volatility regime
            low_vol_performance = oracle_data[oracle_data.index.isin(low_vol_dates)]['oracle_abs_error']
            regime_performance['low_volatility'] = {
                'mean_mae': low_vol_performance.mean(),
                'median_mae': low_vol_performance.median(),
                'std_mae': low_vol_performance.std(),
                'count': len(low_vol_performance)
            }
            
            # Recession regime
            recession_performance = oracle_data[oracle_data.index.isin(recession_dates)]['oracle_abs_error']
            if len(recession_performance) > 0:
                regime_performance['recession'] = {
                    'mean_mae': recession_performance.mean(),
                    'median_mae': recession_performance.median(),
                    'std_mae': recession_performance.std(),
                    'count': len(recession_performance)
                }
            
            regime_analysis[horizon] = regime_performance
        
        # Create individual regime analysis plots
        regimes = ['high_volatility', 'low_volatility']
        regime_labels = ['High Volatility', 'Low Volatility']
        
        mae_1m = [regime_analysis['1month'][r]['mean_mae'] for r in regimes]
        mae_3m = [regime_analysis['3month'][r]['mean_mae'] for r in regimes]
        
        x = np.arange(len(regimes))
        width = 0.35
        
        # 1. Performance by Volatility Regime
        fig, ax = plt.subplots(figsize=(12, 8))
        
        ax.bar(x - width/2, mae_1m, width, label='1-Month', alpha=0.8, color=DMH_COLORS['primary_blue'])
        ax.bar(x + width/2, mae_3m, width, label='3-Month', alpha=0.8, color=DMH_COLORS['primary_red'])
        
        ax.set_title('Oracle Performance by Volatility Regime', fontweight='bold')
        ax.set_ylabel('Mean Absolute Error (%)')
        ax.set_xticks(x)
        ax.set_xticklabels(regime_labels)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'regime_oracle_performance.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Window Preference by Regime  
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Calculate average optimal window by regime
        valid_1m = self.results_1m['complete'].dropna(subset=['abs_error'])
        valid_3m = self.results_3m['complete'].dropna(subset=['abs_error'])
        
        optimal_1m_high_vol = valid_1m[valid_1m['date'].isin(high_vol_dates)].loc[
            valid_1m[valid_1m['date'].isin(high_vol_dates)].groupby(['date', 'portfolio'])['abs_error'].idxmin()
        ]['window'].mean()
        
        optimal_1m_low_vol = valid_1m[valid_1m['date'].isin(low_vol_dates)].loc[
            valid_1m[valid_1m['date'].isin(low_vol_dates)].groupby(['date', 'portfolio'])['abs_error'].idxmin()
        ]['window'].mean()
        
        optimal_3m_high_vol = valid_3m[valid_3m['date'].isin(high_vol_dates)].loc[
            valid_3m[valid_3m['date'].isin(high_vol_dates)].groupby(['date', 'portfolio'])['abs_error'].idxmin()
        ]['window'].mean()
        
        optimal_3m_low_vol = valid_3m[valid_3m['date'].isin(low_vol_dates)].loc[
            valid_3m[valid_3m['date'].isin(low_vol_dates)].groupby(['date', 'portfolio'])['abs_error'].idxmin()
        ]['window'].mean()
        
        window_means_1m = [optimal_1m_high_vol, optimal_1m_low_vol]
        window_means_3m = [optimal_3m_high_vol, optimal_3m_low_vol]
        
        ax.bar(x - width/2, window_means_1m, width, label='1-Month', alpha=0.8, color=DMH_COLORS['primary_blue'])
        ax.bar(x + width/2, window_means_3m, width, label='3-Month', alpha=0.8, color=DMH_COLORS['primary_red'])
        
        ax.set_title('Average Optimal Window by Volatility Regime', fontweight='bold')
        ax.set_ylabel('Average Optimal Window (Months)')
        ax.set_xticks(x)
        ax.set_xticklabels(regime_labels)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'regime_optimal_windows.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Performance Stability
        fig, ax = plt.subplots(figsize=(12, 8))
        
        stability_1m = [regime_analysis['1month'][r]['std_mae'] for r in regimes]
        stability_3m = [regime_analysis['3month'][r]['std_mae'] for r in regimes]
        
        ax.bar(x - width/2, stability_1m, width, label='1-Month', alpha=0.8, color=DMH_COLORS['primary_blue'])
        ax.bar(x + width/2, stability_3m, width, label='3-Month', alpha=0.8, color=DMH_COLORS['primary_red'])
        
        ax.set_title('Performance Volatility by Regime', fontweight='bold')
        ax.set_ylabel('Standard Deviation of MAE (%)')
        ax.set_xticks(x)
        ax.set_xticklabels(regime_labels)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'regime_performance_volatility.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Regime Performance Advantage
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Calculate which horizon performs better in each regime
        advantage_1m = []
        advantage_3m = []
        
        for regime in regimes:
            mae_1m_regime = regime_analysis['1month'][regime]['mean_mae']
            mae_3m_regime = regime_analysis['3month'][regime]['mean_mae']
            
            if mae_1m_regime < mae_3m_regime:
                advantage_1m.append(((mae_3m_regime - mae_1m_regime) / mae_3m_regime) * 100)
                advantage_3m.append(0)
            else:
                advantage_1m.append(0)
                advantage_3m.append(((mae_1m_regime - mae_3m_regime) / mae_1m_regime) * 100)
        
        bars1 = ax.bar(x, advantage_1m, width, label='1-Month Advantage', alpha=0.8, color=DMH_COLORS['primary_blue'])
        bars2 = ax.bar(x, advantage_3m, width, bottom=advantage_1m, label='3-Month Advantage', alpha=0.8, color=DMH_COLORS['primary_red'])
        
        ax.set_title('Relative Performance Advantage by Regime', fontweight='bold')
        ax.set_ylabel('Performance Advantage (%)')
        ax.set_xticks(x)
        ax.set_xticklabels(regime_labels)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'regime_performance_advantage.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info("Individual regime analysis PDFs created:")
        self.logger.info("  • regime_oracle_performance.pdf")
        self.logger.info("  • regime_optimal_windows.pdf")
        self.logger.info("  • regime_performance_volatility.pdf")
        self.logger.info("  • regime_performance_advantage.pdf")
        
        # Save regime analysis results
        regime_df = pd.DataFrame()
        for horizon in ['1month', '3month']:
            for regime in regime_analysis[horizon].keys():
                for metric in regime_analysis[horizon][regime].keys():
                    regime_df.loc[f"{horizon}_{regime}", metric] = regime_analysis[horizon][regime][metric]
        
        regime_df.to_csv(OUTPUT_DIR / 'regime_analysis_summary.csv')
        
        self.logger.info("Regime-dependent analysis completed")
        
    def analyze_factor_loading_persistence(self):
        """Analyze factor loading persistence across horizons"""
        self.logger.info("Analyzing factor loading persistence...")
        
        # Compare R-squared distributions
        valid_1m = self.results_1m['complete'].dropna(subset=['r_squared'])
        valid_3m = self.results_3m['complete'].dropna(subset=['r_squared'])
        
        # Create individual factor loading analysis plots
        
        # 1. R-squared Distribution Comparison
        fig, ax = plt.subplots(figsize=(12, 8))
        
        ax.hist(valid_1m['r_squared'], bins=50, alpha=0.7, label='1-Month', 
               color=DMH_COLORS['primary_blue'], density=True, edgecolor='white', linewidth=0.5)
        ax.hist(valid_3m['r_squared'], bins=50, alpha=0.7, label='3-Month', 
               color=DMH_COLORS['primary_red'], density=True, edgecolor='white', linewidth=0.5)
        
        ax.axvline(valid_1m['r_squared'].mean(), color=DMH_COLORS['primary_blue'], linestyle='--', linewidth=2,
                  label=f'1-Month Mean: {valid_1m["r_squared"].mean():.3f}')
        ax.axvline(valid_3m['r_squared'].mean(), color=DMH_COLORS['primary_red'], linestyle='--', linewidth=2,
                  label=f'3-Month Mean: {valid_3m["r_squared"].mean():.3f}')
        
        ax.set_title('R-squared Distribution Comparison', fontweight='bold')
        ax.set_xlabel('R-squared')
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'factor_r_squared_distribution.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Factor Loading Stability by Window
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Calculate average R-squared by window
        r2_by_window_1m = valid_1m.groupby('window')['r_squared'].mean()
        r2_by_window_3m = valid_3m.groupby('window')['r_squared'].mean()
        
        common_windows = r2_by_window_1m.index.intersection(r2_by_window_3m.index)
        
        ax.plot(common_windows, r2_by_window_1m.loc[common_windows], 
               'o-', label='1-Month', linewidth=3, markersize=8, color=DMH_COLORS['primary_blue'])
        ax.plot(common_windows, r2_by_window_3m.loc[common_windows],
               's-', label='3-Month', linewidth=3, markersize=8, color=DMH_COLORS['primary_red'])
        
        ax.set_title('Factor Model Fit by Look-Back Window', fontweight='bold')
        ax.set_xlabel('Look-Back Window (Months)')
        ax.set_ylabel('Average R-squared')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'factor_model_fit_by_window.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Prediction Error vs R-squared
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Sample data for scatter plot (to avoid overplotting)
        sample_1m = valid_1m.sample(n=min(5000, len(valid_1m)), random_state=42)
        sample_3m = valid_3m.sample(n=min(5000, len(valid_3m)), random_state=42)
        
        ax.scatter(sample_1m['r_squared'], sample_1m['abs_error'], 
                  alpha=0.6, s=2, color=DMH_COLORS['primary_blue'], label='1-Month')
        ax.scatter(sample_3m['r_squared'], sample_3m['abs_error'],
                  alpha=0.6, s=2, color=DMH_COLORS['primary_red'], label='3-Month')
        
        # Add trend lines
        z1 = np.polyfit(sample_1m['r_squared'], sample_1m['abs_error'], 1)
        z3 = np.polyfit(sample_3m['r_squared'], sample_3m['abs_error'], 1)
        
        x_trend = np.linspace(0, 1, 100)
        ax.plot(x_trend, np.poly1d(z1)(x_trend), '--', color=DMH_COLORS['primary_blue'], linewidth=3)
        ax.plot(x_trend, np.poly1d(z3)(x_trend), '--', color=DMH_COLORS['primary_red'], linewidth=3)
        
        ax.set_title('Prediction Error vs Model Fit', fontweight='bold')
        ax.set_xlabel('R-squared')
        ax.set_ylabel('Absolute Error (%)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'prediction_error_vs_r_squared.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Average Factor Loadings Comparison
        fig, ax = plt.subplots(figsize=(12, 8))
        
        factor_cols = ['beta_mkt', 'beta_smb', 'beta_hml', 'beta_rmw', 'beta_cma']
        factor_labels = ['Market', 'Size', 'Value', 'Profitability', 'Investment']
        
        avg_betas_1m = valid_1m[factor_cols].mean().abs()
        avg_betas_3m = valid_3m[factor_cols].mean().abs()
        
        x = np.arange(len(factor_labels))
        width = 0.35
        
        ax.bar(x - width/2, avg_betas_1m, width, label='1-Month', alpha=0.8, color=DMH_COLORS['primary_blue'])
        ax.bar(x + width/2, avg_betas_3m, width, label='3-Month', alpha=0.8, color=DMH_COLORS['primary_red'])
        
        ax.set_title('Average Factor Loading Magnitudes', fontweight='bold')
        ax.set_ylabel('Average |Beta|')
        ax.set_xticks(x)
        ax.set_xticklabels(factor_labels, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'factor_loading_magnitudes.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 5. Factor Loading Volatility
        fig, ax = plt.subplots(figsize=(12, 8))
        
        std_betas_1m = valid_1m[factor_cols].std()
        std_betas_3m = valid_3m[factor_cols].std()
        
        x = np.arange(len(factor_labels))
        
        ax.bar(x - width/2, std_betas_1m, width, label='1-Month', alpha=0.8, color=DMH_COLORS['primary_blue'])
        ax.bar(x + width/2, std_betas_3m, width, label='3-Month', alpha=0.8, color=DMH_COLORS['primary_red'])
        
        ax.set_title('Factor Loading Volatility', fontweight='bold')
        ax.set_ylabel('Standard Deviation of Beta')
        ax.set_xticks(x)
        ax.set_xticklabels(factor_labels, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'factor_loading_volatility.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 6. Alpha Distribution
        fig, ax = plt.subplots(figsize=(12, 8))
        
        ax.hist(valid_1m['alpha'], bins=50, alpha=0.7, label='1-Month',
               color=DMH_COLORS['primary_blue'], density=True, edgecolor='white', linewidth=0.5)
        ax.hist(valid_3m['alpha'], bins=50, alpha=0.7, label='3-Month',
               color=DMH_COLORS['primary_red'], density=True, edgecolor='white', linewidth=0.5)
        
        ax.axvline(valid_1m['alpha'].mean(), color=DMH_COLORS['primary_blue'], linestyle='--', linewidth=2,
                  label=f'1-Month Mean: {valid_1m["alpha"].mean():.3f}')
        ax.axvline(valid_3m['alpha'].mean(), color=DMH_COLORS['primary_red'], linestyle='--', linewidth=2,
                  label=f'3-Month Mean: {valid_3m["alpha"].mean():.3f}')
        
        ax.set_title('Alpha Distribution Comparison', fontweight='bold')
        ax.set_xlabel('Alpha')
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'alpha_distribution_comparison.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info("Individual factor loading analysis PDFs created:")
        self.logger.info("  • factor_r_squared_distribution.pdf")
        self.logger.info("  • factor_model_fit_by_window.pdf")
        self.logger.info("  • prediction_error_vs_r_squared.pdf")
        self.logger.info("  • factor_loading_magnitudes.pdf")
        self.logger.info("  • factor_loading_volatility.pdf")
        self.logger.info("  • alpha_distribution_comparison.pdf")
        
        # Calculate factor loading correlations between horizons
        # Merge on common dates and portfolios
        merged_data = pd.merge(
            valid_1m[['date', 'portfolio', 'window'] + factor_cols + ['alpha', 'r_squared']],
            valid_3m[['date', 'portfolio', 'window'] + factor_cols + ['alpha', 'r_squared']],
            on=['date', 'portfolio', 'window'],
            suffixes=('_1m', '_3m')
        )
        
        # Calculate correlations
        factor_correlations = {}
        for factor in factor_cols + ['alpha']:
            corr, p_val = pearsonr(merged_data[f'{factor}_1m'].dropna(), 
                                 merged_data[f'{factor}_3m'].dropna())
            factor_correlations[factor] = {'correlation': corr, 'p_value': p_val}
        
        # Save factor analysis summary
        factor_summary = pd.DataFrame({
            'Metric': ['Mean_R2', 'Std_R2', 'Mean_Alpha', 'Std_Alpha'] + 
                     [f'Mean_{col}' for col in factor_cols] +
                     [f'Std_{col}' for col in factor_cols],
            '1Month': [valid_1m['r_squared'].mean(), valid_1m['r_squared'].std(),
                      valid_1m['alpha'].mean(), valid_1m['alpha'].std()] +
                     valid_1m[factor_cols].mean().tolist() +
                     valid_1m[factor_cols].std().tolist(),
            '3Month': [valid_3m['r_squared'].mean(), valid_3m['r_squared'].std(),
                      valid_3m['alpha'].mean(), valid_3m['alpha'].std()] +
                     valid_3m[factor_cols].mean().tolist() +
                     valid_3m[factor_cols].std().tolist()
        })
        
        factor_summary.to_csv(OUTPUT_DIR / 'factor_loading_summary.csv', index=False)
        
        # Save correlation results
        corr_df = pd.DataFrame(factor_correlations).T
        corr_df.to_csv(OUTPUT_DIR / 'factor_correlations_between_horizons.csv')
        
        self.logger.info("Factor loading persistence analysis completed")
        
    def create_research_summary(self):
        """Create comprehensive research summary report"""
        self.logger.info("Creating research summary report...")
        
        # Calculate key statistics
        oracle_improvement_1m = self.comparative_metrics['oracle_performance']['improvement_1m']
        oracle_improvement_3m = self.comparative_metrics['oracle_performance']['improvement_3m']
        
        best_1m_window = self.comparative_metrics['best_windows']['1month']
        best_3m_window = self.comparative_metrics['best_windows']['3month']
        
        predictability_ratio = self.comparative_metrics['predictability']['ratio']
        stability_improvement = self.comparative_metrics['factor_stability']['stability_improvement']
        
        # Create summary report
        report_lines = [
            "DMH-FF5 MULTI-HORIZON COMPARATIVE ANALYSIS REPORT",
            "=" * 65,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "EXECUTIVE SUMMARY:",
            f"This analysis compares dynamic window selection performance across 1-month and 3-month",
            f"prediction horizons using {len(self.results_1m['complete'])} and {len(self.results_3m['complete'])} observations respectively.",
            "",
            "KEY FINDINGS:",
            "",
            "1. ORACLE PERFORMANCE COMPARISON:",
            f"   • 1-Month Oracle Improvement: {oracle_improvement_1m:.2f}%",
            f"   • 3-Month Oracle Improvement: {oracle_improvement_3m:.2f}%",
            f"   • Oracle Advantage: {'1-Month' if oracle_improvement_1m > oracle_improvement_3m else '3-Month'} horizon shows {abs(oracle_improvement_1m - oracle_improvement_3m):.2f}% higher improvement",
            "",
            "2. OPTIMAL WINDOW PREFERENCES:",
            f"   • Best 1-Month Fixed Window: {best_1m_window} months",
            f"   • Best 3-Month Fixed Window: {best_3m_window} months",
            f"   • Window Shift: {best_3m_window - best_1m_window:+d} month shift toward {'longer' if best_3m_window > best_1m_window else 'shorter'} windows for 3-month horizon",
            "",
            "3. PREDICTABILITY ANALYSIS:",
            f"   • Predictability Ratio (1M/3M): {predictability_ratio:.3f}",
            f"   • Interpretation: {'1-Month' if predictability_ratio > 1 else '3-Month'} horizon is {abs(predictability_ratio - 1)*100:.1f}% more predictable",
            "",
            "4. FACTOR LOADING STABILITY:",
            f"   • R-squared Improvement (3M - 1M): {stability_improvement:+.4f}",
            f"   • Factor Model Fit: {'3-Month shows better' if stability_improvement > 0 else '1-Month shows better'} factor model stability",
            "",
            "5. ECONOMIC SIGNIFICANCE:",
        ]
        
        # Add economic interpretation
        if oracle_improvement_1m > oracle_improvement_3m:
            report_lines.extend([
                f"   • SHORT-TERM ADVANTAGE: 1-month horizon provides {oracle_improvement_1m - oracle_improvement_3m:.2f}% additional",
                f"     improvement, suggesting higher value for tactical factor timing strategies.",
                f"   • TACTICAL IMPLICATIONS: Dynamic window selection most valuable for active managers",
                f"     with monthly rebalancing capabilities."
            ])
        else:
            report_lines.extend([
                f"   • MEDIUM-TERM ADVANTAGE: 3-month horizon provides {oracle_improvement_3m - oracle_improvement_1m:.2f}% additional",
                f"     improvement, suggesting stable factor relationships over quarters.",
                f"   • STRATEGIC IMPLICATIONS: Dynamic window selection valuable for institutional",
                f"     investors with quarterly rebalancing cycles."
            ])
        
        report_lines.extend([
            "",
            "6. WINDOW PREFERENCE PATTERNS:",
        ])
        
        # Analyze window distributions
        optimal_1m = self.comparative_metrics['window_preferences']['1month']
        optimal_3m = self.comparative_metrics['window_preferences']['3month']
        
        # Find most and least preferred windows
        most_pref_1m = optimal_1m.idxmax()
        most_pref_3m = optimal_3m.idxmax()
        
        report_lines.extend([
            f"   • Most Preferred 1-Month Window: {most_pref_1m} months ({optimal_1m[most_pref_1m]/optimal_1m.sum()*100:.1f}%)",
            f"   • Most Preferred 3-Month Window: {most_pref_3m} months ({optimal_3m[most_pref_3m]/optimal_3m.sum()*100:.1f}%)",
            ""
        ])
        
        # Calculate window concentration
        window_concentration_1m = (optimal_1m / optimal_1m.sum()).max()
        window_concentration_3m = (optimal_3m / optimal_3m.sum()).max()
        
        report_lines.extend([
            "7. WINDOW DIVERSITY ANALYSIS:",
            f"   • 1-Month Window Concentration: {window_concentration_1m:.3f} (lower = more diverse)",
            f"   • 3-Month Window Concentration: {window_concentration_3m:.3f}",
            f"   • Interpretation: {'3-Month' if window_concentration_3m < window_concentration_1m else '1-Month'} horizon shows more diverse window preferences",
            "",
            "8. RESEARCH IMPLICATIONS:",
            "",
            "   ACADEMIC CONTRIBUTION:",
            f"   • First multi-horizon dynamic FF5 study demonstrating {oracle_improvement_1m:.1f}% and {oracle_improvement_3m:.1f}% improvements",
            f"   • Evidence that optimal windows vary significantly across prediction horizons",
            f"   • Factor loading persistence differs meaningfully between tactical and strategic horizons",
            "",
            "   PRACTICAL APPLICATIONS:",
            f"   • Active managers: Focus on {'1-month' if oracle_improvement_1m > oracle_improvement_3m else '3-month'} horizon optimization",
            f"   • Institutional investors: {'3-month' if oracle_improvement_3m > oracle_improvement_1m else '1-month'} horizon provides better quarterly rebalancing guidance",
            f"   • Risk managers: Horizon-specific factor loading estimation improves portfolio risk models",
            "",
            "9. STATISTICAL ROBUSTNESS:",
        ])
        
        # Add sample sizes and coverage
        total_calcs_1m = len(self.results_1m['complete'])
        valid_calcs_1m = len(self.results_1m['complete'].dropna(subset=['abs_error']))
        
        total_calcs_3m = len(self.results_3m['complete'])
        valid_calcs_3m = len(self.results_3m['complete'].dropna(subset=['abs_error']))
        
        report_lines.extend([
            f"   • 1-Month Analysis: {valid_calcs_1m:,}/{total_calcs_1m:,} valid predictions ({valid_calcs_1m/total_calcs_1m*100:.1f}%)",
            f"   • 3-Month Analysis: {valid_calcs_3m:,}/{total_calcs_3m:,} valid predictions ({valid_calcs_3m/total_calcs_3m*100:.1f}%)",
            f"   • Time Period: {min(self.results_1m['complete']['date']).strftime('%Y-%m')} to {max(self.results_1m['complete']['date']).strftime('%Y-%m')}",
            f"   • Portfolio Coverage: {self.results_1m['complete']['portfolio'].nunique()} portfolios across 6 portfolio types",
            "",
            "CONCLUSION:",
            "",
            f"The analysis provides strong evidence that dynamic window selection significantly improves",
            f"FF5 factor loading estimation across both horizons, with {oracle_improvement_1m:.1f}% and {oracle_improvement_3m:.1f}%",
            f"improvements over static approaches. The {'difference' if abs(oracle_improvement_1m - oracle_improvement_3m) > 5 else 'similarity'} in performance",
            f"across horizons {'suggests horizon-specific optimization strategies' if abs(oracle_improvement_1m - oracle_improvement_3m) > 5 else 'validates the robustness of the methodology'}.",
            "",
            "NEXT STEPS FOR ML IMPLEMENTATION:",
            f"• Use {max(len(self.results_1m['optimal_windows']), len(self.results_3m['optimal_windows']))} months of optimal window observations as ground truth",
            "• Develop horizon-specific macro feature sets for ML prediction models",
            "• Test whether ML models can capture the economic intuition behind optimal window selection",
            "",
            "GENERATED FILES:",
            f"  Main Results: {OUTPUT_DIR}/",
            "  - performance_comparison_overview.png",
            "  - time_series_comparison.png",
            "  - regime_analysis.png",
            "  - factor_loading_analysis.png",
            "  - regime_analysis_summary.csv",
            "  - factor_loading_summary.csv",
            "  - factor_correlations_between_horizons.csv",
            "  - comparative_analysis_summary.csv",
        ])
        
        report_text = "\n".join(report_lines)
        
        # Save report
        with open(OUTPUT_DIR / 'comparative_analysis_report.txt', 'w') as f:
            f.write(report_text)
        
        # Save numerical summary
        summary_metrics = pd.DataFrame([
            ['Oracle_Improvement_1Month', oracle_improvement_1m],
            ['Oracle_Improvement_3Month', oracle_improvement_3m],
            ['Best_Window_1Month', best_1m_window],
            ['Best_Window_3Month', best_3m_window],
            ['Predictability_Ratio_1M_3M', predictability_ratio],
            ['Factor_Stability_Improvement_3M', stability_improvement],
            ['Window_Concentration_1Month', window_concentration_1m],
            ['Window_Concentration_3Month', window_concentration_3m],
            ['Valid_Predictions_1Month', valid_calcs_1m],
            ['Valid_Predictions_3Month', valid_calcs_3m]
        ], columns=['Metric', 'Value'])
        
        summary_metrics.to_csv(OUTPUT_DIR / 'comparative_analysis_summary.csv', index=False)
        
        print("\n" + "="*70)
        print("multi-horizon comparative analysis complete")
        print("="*70)
        print(report_text)
        
        self.logger.info(f"comparative analysis complete. all outputs saved to: {OUTPUT_DIR}")
        
    def run_complete_analysis(self):
        """execute the complete comparative analysis pipeline"""
        
        try:
            self.load_all_results()
            
            self.calculate_comparative_metrics()
            
            self.create_performance_comparison()
            
            self.analyze_regime_dependence()
            
            self.analyze_factor_loading_persistence()
            
            self.create_research_summary()
            
        except Exception as e:
            self.logger.error(f"comparative analysis failed: {e}")
            import traceback
            traceback.print_exc()
            raise

if __name__ == "__main__":
    comparator = MultiHorizonComparator()
    comparator.run_complete_analysis()
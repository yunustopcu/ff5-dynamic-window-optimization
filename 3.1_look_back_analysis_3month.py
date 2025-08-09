#!/usr/bin/env python3
"""
dynamic multi-horizon ff5 (dmh-ff5) - phase 1: dynamic look-back window optimization
complete implementation for rolling window factor sensitivity estimation
3-month prediction horizon
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import logging
import sys
from tqdm import tqdm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
from typing import Dict, List, Tuple, Optional
import pickle
from scipy import stats
import matplotlib.dates as mdates
from pandas.tseries.offsets import MonthEnd
import multiprocessing as mp
from functools import partial
import time

warnings.filterwarnings('ignore')

# configuration
DATA_DIR = Path('ff5_data')
VALIDATION_DIR = Path('ff5_validation')
OUTPUT_DIR = Path('look_back_analysis_3month')
OUTPUT_DIR.mkdir(exist_ok=True)

# analysis parameters
LOOKBACK_WINDOWS = [9, 12, 18, 24, 36, 48, 60, 72, 84, 96, 108, 120] 
EVALUATION_START = '1973-07-31'
EVALUATION_END = '2023-10-31'
OUTLIER_PERCENTILES = [1, 99]
N_PROCESSES = max(1, mp.cpu_count() - 2)

# nber recession dates for visualization (month-end dates)
RECESSION_PERIODS = [
    ('1973-11-30', '1975-03-31'),
    ('1980-01-31', '1980-07-31'),
    ('1981-07-31', '1982-11-30'),
    ('1990-07-31', '1991-03-31'),
    ('2001-03-31', '2001-11-30'),
    ('2007-12-31', '2009-06-30')
]

class DMH_FF5_Analyzer:
    def __init__(self):
        self.factors = None
        self.portfolios = None
        self.results = []
        self.optimal_windows = None
        self.oracle_results = None
        self.setup_logging()
        
    def setup_logging(self):
        """setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(OUTPUT_DIR / 'dmh_ff5_phase1.log'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def load_data(self):
        """load and prepare all datasets"""
        self.logger.info("loading datasets for 3-month prediction analysis...")
        self.factors = pd.read_csv(DATA_DIR / 'ff5_factors.csv')
        self.factors['Date'] = pd.to_datetime(self.factors['Date'])
        self.factors = self.factors.set_index('Date')

        portfolio_files = {
            'size_bm': 'size_bm_returns.csv',
            'size_op': 'size_op_returns.csv', 
            'size_inv': 'size_inv_returns.csv',
            'size_bm_op': 'size_bm_op_returns.csv',
            'size_bm_inv': 'size_bm_inv_returns.csv',
            'size_op_inv': 'size_op_inv_returns.csv'
        }
        
        portfolio_dfs = []
        for portfolio_type, filename in portfolio_files.items():
            df = pd.read_csv(VALIDATION_DIR / filename)
            df['date'] = pd.to_datetime(df['date'])
            df['portfolio_type'] = portfolio_type
            portfolio_dfs.append(df)
        
        self.portfolios = pd.concat(portfolio_dfs, ignore_index=True)
        self.portfolios = self.portfolios.set_index('date')
        
        # Data validation
        self.validate_data()
        
        self.logger.info(f"Loaded data: {len(self.factors)} factor months, "
                        f"{len(self.portfolios)} portfolio-month observations")
        self.logger.info(f"Date range: {self.factors.index.min()} to {self.factors.index.max()}")
        self.logger.info(f"Unique portfolios: {self.portfolios['portfolio'].nunique()}")
        
    def validate_data(self):
        """validate data integrity and alignment"""
        factor_dates = set(self.factors.index)
        portfolio_dates = set(self.portfolios.index)
        
        # Find missing dates
        missing_factors = portfolio_dates - factor_dates
        missing_portfolios = factor_dates - portfolio_dates
        
        if missing_factors:
            self.logger.warning(f"Portfolio dates missing from factors: {len(missing_factors)}")
        if missing_portfolios:
            self.logger.warning(f"Factor dates missing from portfolios: {len(missing_portfolios)}")
        
        # Winsorize extreme returns
        self.portfolios['excess_return_pct'] = self.portfolios.groupby('portfolio')['excess_return_pct'].transform(
            lambda x: np.clip(x, 
                            np.percentile(x.dropna(), OUTLIER_PERCENTILES[0]),
                            np.percentile(x.dropna(), OUTLIER_PERCENTILES[1]))
        )
        
        self.logger.info("Data validation completed")
        
    def get_evaluation_dates(self) -> List[pd.Timestamp]:
        """Generate list of evaluation dates for 3-month prediction"""
        start_date = pd.to_datetime(EVALUATION_START)
        end_date = pd.to_datetime(EVALUATION_END)
        
        # Get all month-end dates in range that exist in both datasets
        factor_dates = self.factors.index
        portfolio_dates = self.portfolios.index.unique()
        
        valid_dates = sorted(list(set(factor_dates) & set(portfolio_dates)))
        evaluation_dates = [d for d in valid_dates if start_date <= d <= end_date]
        
        self.logger.info(f"Generated {len(evaluation_dates)} evaluation dates for 3-month predictions: "
                        f"{evaluation_dates[0]} to {evaluation_dates[-1]}")
        
        return evaluation_dates
        
    def get_historical_data(self, portfolio: str, start_date: pd.Timestamp, 
                          end_date: pd.Timestamp) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Extract historical data for regression"""
        
        # Get portfolio returns
        portfolio_data = self.portfolios[
            (self.portfolios['portfolio'] == portfolio) &
            (self.portfolios.index >= start_date) &
            (self.portfolios.index <= end_date)
        ]['excess_return_pct'].copy()
        
        if len(portfolio_data) == 0:
            return None, None
            
        # Get factor returns for same dates
        factor_data = self.factors.loc[portfolio_data.index, 
                                     ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']].copy()
        
        # Remove rows with missing data
        combined_data = pd.concat([portfolio_data, factor_data], axis=1).dropna()
        
        if len(combined_data) == 0:
            return None, None
            
        y = combined_data['excess_return_pct'].values
        X = combined_data[['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']].values
        
        return y, X
        
    def run_regression(self, y: np.ndarray, X: np.ndarray) -> Tuple[np.ndarray, float]:
        """Run FF5 regression and return coefficients"""
        if len(y) < 9:  # Minimum observations (need at least as many as parameters + 1)
            return None, np.nan
            
        model = LinearRegression(fit_intercept=True)
        model.fit(X, y)
        
        # Return [intercept, beta1, beta2, beta3, beta4, beta5]
        coefficients = np.concatenate([[model.intercept_], model.coef_])
        
        # Calculate R-squared
        y_pred = model.predict(X)
        r_squared = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)
        
        return coefficients, r_squared
        
    def predict_return(self, coefficients: np.ndarray, factors: np.ndarray) -> float:
        """Predict return using estimated coefficients"""
        if coefficients is None or len(factors) != 5:
            return np.nan
            
        # predicted_return = alpha + beta1*Mkt-RF + beta2*SMB + ... + beta5*CMA
        predicted = coefficients[0] + np.dot(coefficients[1:], factors)
        return predicted
        
    def calculate_errors(self, predicted: float, actual: float) -> Dict[str, float]:
        """Calculate prediction error metrics"""
        if np.isnan(predicted) or np.isnan(actual):
            return {
                'error': np.nan,
                'abs_error': np.nan,
                'squared_error': np.nan
            }
            
        error = predicted - actual
        return {
            'error': error,
            'abs_error': abs(error),
            'squared_error': error ** 2
        }

    def process_date_chunk(self, date_chunk: List[pd.Timestamp]) -> List[Dict]:
        """Process a chunk of evaluation dates - for parallel processing with 3-month prediction horizon"""
        chunk_results = []
        unique_portfolios = sorted(self.portfolios['portfolio'].unique())
        
        for eval_date in date_chunk:
            # Get current month's factor returns for 3-month prediction
            if eval_date not in self.factors.index:
                continue
                
            current_factors = self.factors.loc[eval_date, ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']].values
            
            for portfolio in unique_portfolios:
                # Get actual return for this portfolio-date
                portfolio_actual = self.portfolios[
                    (self.portfolios['portfolio'] == portfolio) &
                    (self.portfolios.index == eval_date)
                ]
                
                if portfolio_actual.empty:
                    continue
                    
                actual_return = portfolio_actual['excess_return_pct'].iloc[0]
                
                for window in LOOKBACK_WINDOWS:
                    # Define estimation period - 3-month gap for 3-month predictions
                    end_estimation = eval_date - pd.DateOffset(months=3)
                    start_estimation = eval_date - pd.DateOffset(months=window + 3)
                    
                    # Get historical data
                    y_hist, X_hist = self.get_historical_data(portfolio, start_estimation, end_estimation)
                    
                    if y_hist is None:
                        # Insufficient data
                        result = {
                            'date': eval_date,
                            'portfolio': portfolio,
                            'portfolio_type': self.portfolios[
                                self.portfolios['portfolio'] == portfolio
                            ]['portfolio_type'].iloc[0],
                            'window': window,
                            'predicted_return': np.nan,
                            'actual_return': actual_return,
                            'error': np.nan,
                            'abs_error': np.nan,
                            'squared_error': np.nan,
                            'r_squared': np.nan,
                            'n_observations': 0,
                            'alpha': np.nan,
                            'beta_mkt': np.nan,
                            'beta_smb': np.nan,
                            'beta_hml': np.nan,
                            'beta_rmw': np.nan,
                            'beta_cma': np.nan
                        }
                    else:
                        # Run regression
                        coefficients, r_squared = self.run_regression(y_hist, X_hist)
                        
                        # Predict return
                        predicted_return = self.predict_return(coefficients, current_factors)
                        
                        # Calculate errors
                        error_metrics = self.calculate_errors(predicted_return, actual_return)
                        
                        # Store results
                        result = {
                            'date': eval_date,
                            'portfolio': portfolio,
                            'portfolio_type': self.portfolios[
                                self.portfolios['portfolio'] == portfolio
                            ]['portfolio_type'].iloc[0],
                            'window': window,
                            'predicted_return': predicted_return,
                            'actual_return': actual_return,
                            'error': error_metrics['error'],
                            'abs_error': error_metrics['abs_error'],
                            'squared_error': error_metrics['squared_error'],
                            'r_squared': r_squared,
                            'n_observations': len(y_hist),
                            'alpha': coefficients[0] if coefficients is not None else np.nan,
                            'beta_mkt': coefficients[1] if coefficients is not None else np.nan,
                            'beta_smb': coefficients[2] if coefficients is not None else np.nan,
                            'beta_hml': coefficients[3] if coefficients is not None else np.nan,
                            'beta_rmw': coefficients[4] if coefficients is not None else np.nan,
                            'beta_cma': coefficients[5] if coefficients is not None else np.nan
                        }
                    
                    chunk_results.append(result)
        
        return chunk_results
        
    def run_analysis(self):
        """Main analysis loop with parallel processing for 3-month predictions"""
        self.logger.info("Starting dynamic window analysis with parallel processing (3-month prediction horizon)...")
        
        evaluation_dates = self.get_evaluation_dates()
        unique_portfolios = sorted(self.portfolios['portfolio'].unique())
        
        self.logger.info(f"3-month prediction analysis scope: {len(evaluation_dates)} dates × "
                        f"{len(unique_portfolios)} portfolios × "
                        f"{len(LOOKBACK_WINDOWS)} windows = "
                        f"{len(evaluation_dates) * len(unique_portfolios) * len(LOOKBACK_WINDOWS):,} calculations")
        
        self.logger.info(f"Using {N_PROCESSES} parallel processes")
        
        # Split evaluation dates into chunks for parallel processing
        chunk_size = max(1, len(evaluation_dates) // N_PROCESSES)
        date_chunks = [evaluation_dates[i:i + chunk_size] for i in range(0, len(evaluation_dates), chunk_size)]
        
        start_time = time.time()
        
        # Process chunks in parallel
        with mp.Pool(processes=N_PROCESSES) as pool:
            # Create partial function with self methods
            process_func = partial(self._process_chunk_wrapper)
            
            # Process all chunks
            chunk_results = list(tqdm(
                pool.imap(process_func, date_chunks),
                total=len(date_chunks),
                desc="Processing Date Chunks (3-month predictions)"
            ))
        
        # Combine results from all chunks
        self.results = []
        for chunk_result in chunk_results:
            self.results.extend(chunk_result)
        
        end_time = time.time()
        self.logger.info(f"3-month prediction analysis completed in {end_time - start_time:.2f} seconds")
        self.logger.info(f"Generated {len(self.results):,} results")

    def _process_chunk_wrapper(self, date_chunk: List[pd.Timestamp]) -> List[Dict]:
        """Wrapper for multiprocessing - recreates necessary data structures"""
        # Re-create data access for this process
        return self.process_date_chunk(date_chunk)
        
    def identify_optimal_windows(self):
        """Identify optimal windows and create oracle results for 3-month predictions"""
        self.logger.info("Identifying optimal windows and creating oracle model for 3-month predictions...")
        
        results_df = pd.DataFrame(self.results)
        
        # Remove rows with missing predictions
        valid_results = results_df.dropna(subset=['abs_error']).copy()
        
        # 1. Portfolio-specific optimal windows (across all time)
        portfolio_optimal = valid_results.groupby(['portfolio', 'window'])['abs_error'].mean().reset_index()
        portfolio_optimal = portfolio_optimal.loc[portfolio_optimal.groupby('portfolio')['abs_error'].idxmin()]
        portfolio_optimal = portfolio_optimal[['portfolio', 'window']].rename(columns={'window': 'optimal_window'})
        
        # 2. Time-varying optimal windows (across all portfolios)
        time_optimal = valid_results.groupby(['date', 'window'])['abs_error'].mean().reset_index()
        time_optimal = time_optimal.loc[time_optimal.groupby('date')['abs_error'].idxmin()]
        time_optimal = time_optimal[['date', 'window']].rename(columns={'window': 'optimal_window'})
        
        # 3. Portfolio-type specific optimal windows over time
        type_time_optimal = valid_results.groupby(['date', 'portfolio_type', 'window'])['abs_error'].mean().reset_index()
        type_time_optimal = type_time_optimal.loc[type_time_optimal.groupby(['date', 'portfolio_type'])['abs_error'].idxmin()]
        
        # Pivot to get optimal window by portfolio type
        type_time_pivot = type_time_optimal.pivot(index='date', columns='portfolio_type', values='window')
        type_time_pivot.columns = [f'optimal_window_{col}' for col in type_time_pivot.columns]
        
        # 4. Create Oracle Results - detailed oracle performance for each portfolio and date
        oracle_portfolio_results = []
        for date in time_optimal['date']:
            date_data = valid_results[valid_results['date'] == date]
            for portfolio in date_data['portfolio'].unique():
                portfolio_date_data = date_data[date_data['portfolio'] == portfolio]
                if len(portfolio_date_data) > 0:
                    best_row = portfolio_date_data.loc[portfolio_date_data['abs_error'].idxmin()]
                    oracle_portfolio_results.append({
                        'date': date,
                        'portfolio': portfolio,
                        'portfolio_type': best_row['portfolio_type'],
                        'optimal_window': best_row['window'],
                        'oracle_abs_error': best_row['abs_error'],
                        'oracle_predicted_return': best_row['predicted_return'],
                        'actual_return': best_row['actual_return']
                    })
        
        self.oracle_results = pd.DataFrame(oracle_portfolio_results)
        
        # Combine time-varying results (for ML ground truth)
        self.optimal_windows = pd.merge(
            time_optimal.set_index('date'),
            type_time_pivot,
            left_index=True,
            right_index=True,
            how='outer'
        )
        
        self.logger.info(f"Optimal windows identified for {len(self.optimal_windows)} dates (3-month prediction)")
        self.logger.info(f"Oracle results created for {len(self.oracle_results)} portfolio-date combinations")
        
        # Save optimal windows and oracle results
        self.optimal_windows.to_csv(OUTPUT_DIR / 'optimal_windows_time_series.csv')
        portfolio_optimal.to_csv(OUTPUT_DIR / 'optimal_windows_by_portfolio.csv', index=False)
        self.oracle_results.to_csv(OUTPUT_DIR / 'oracle_results.csv', index=False)
        
        return portfolio_optimal, time_optimal
        
    def generate_performance_summary(self):
        """Generate comprehensive performance comparison with console output for 3-month predictions"""
        self.logger.info("Generating performance summary for 3-month predictions...")
        
        results_df = pd.DataFrame(self.results)
        valid_results = results_df.dropna(subset=['abs_error']).copy()
        
        # Overall performance by window
        window_performance = valid_results.groupby('window').agg({
            'abs_error': ['mean', 'std', 'count'],
            'squared_error': 'mean',
            'r_squared': 'mean'
        }).round(6)
        
        window_performance.columns = ['Mean_MAE', 'Std_MAE', 'Count', 'Mean_MSE', 'Mean_R2']
        window_performance['RMSE'] = np.sqrt(window_performance['Mean_MSE'])
        
        # Count how often each window is optimal
        optimal_counts = valid_results.loc[
            valid_results.groupby(['date', 'portfolio'])['abs_error'].idxmin()
        ].groupby('window').size()
        
        window_performance['Optimal_Count'] = optimal_counts
        window_performance['Optimal_Count'] = window_performance['Optimal_Count'].fillna(0).astype(int)
        window_performance['Optimal_Percentage'] = (window_performance['Optimal_Count'] / optimal_counts.sum() * 100).round(2)
        
        # Console output - Performance table
        print("\n" + "="*80)
        print("3-MONTH PREDICTION LOOKBACK WINDOW PERFORMANCE SUMMARY")
        print("="*80)
        print(f"{'Window':<8} {'MAE (%)':<10} {'RMSE (%)':<11} {'R²':<8} {'Optimal':<8} {'Opt %':<8}")
        print("-"*80)
        
        for window in LOOKBACK_WINDOWS:
            if window in window_performance.index:
                row = window_performance.loc[window]
                print(f"{window:<8} {row['Mean_MAE']:<10.4f} {row['RMSE']:<11.4f} "
                      f"{row['Mean_R2']:<8.4f} {row['Optimal_Count']:<8} {row['Optimal_Percentage']:<8.2f}")
        
        # Best performing window
        best_window = window_performance['Mean_MAE'].idxmin()
        best_mae = window_performance.loc[best_window, 'Mean_MAE']
        worst_window = window_performance['Mean_MAE'].idxmax()
        worst_mae = window_performance.loc[worst_window, 'Mean_MAE']
        
        print(f"\nBest Window (3-month prediction): {best_window} months (MAE: {best_mae:.4f}%)")
        print(f"Worst Window (3-month prediction): {worst_window} months (MAE: {worst_mae:.4f}%)")
        print(f"Performance Range: {((worst_mae - best_mae) / best_mae * 100):.2f}% difference")
        
        # Oracle performance
        if self.oracle_results is not None:
            oracle_mae = self.oracle_results['oracle_abs_error'].mean()
            print(f"Oracle Strategy MAE (3-month): {oracle_mae:.4f}%")
            oracle_improvement = ((best_mae - oracle_mae) / best_mae * 100)
            print(f"Oracle vs Best Fixed Window: {oracle_improvement:.2f}% improvement")
        
        # Portfolio type performance
        type_performance = valid_results.groupby(['portfolio_type', 'window'])['abs_error'].mean().unstack()
        
        # Statistical significance testing between windows
        significance_results = []
        for i, window1 in enumerate(LOOKBACK_WINDOWS):
            for window2 in LOOKBACK_WINDOWS[i+1:]:
                # Get errors for both windows
                errors1_data = valid_results[valid_results['window'] == window1][['date', 'portfolio', 'abs_error']]
                errors2_data = valid_results[valid_results['window'] == window2][['date', 'portfolio', 'abs_error']]
                
                if len(errors1_data) > 0 and len(errors2_data) > 0:
                    # Merge on date-portfolio to get paired observations
                    merged = pd.merge(
                        errors1_data, 
                        errors2_data, 
                        on=['date', 'portfolio'], 
                        suffixes=('_w1', '_w2')
                    )
                    
                    if len(merged) > 100:  # Sufficient sample size for paired t-test
                        errors1_paired = merged['abs_error_w1']
                        errors2_paired = merged['abs_error_w2']
                        
                        stat, p_value = stats.ttest_rel(errors1_paired, errors2_paired)
                        
                        significance_results.append({
                            'window1': window1,
                            'window2': window2,
                            'n_pairs': len(merged),
                            'mean_error_w1': errors1_paired.mean(),
                            'mean_error_w2': errors2_paired.mean(),
                            't_statistic': stat,
                            'p_value': p_value,
                            'significant': p_value < 0.05
                        })
        
        significance_df = pd.DataFrame(significance_results)
        
        # Save results
        window_performance.to_csv(OUTPUT_DIR / 'window_performance_summary.csv')
        type_performance.to_csv(OUTPUT_DIR / 'portfolio_type_performance.csv')
        significance_df.to_csv(OUTPUT_DIR / 'statistical_significance.csv', index=False)
        
        self.logger.info("3-month prediction performance summary completed")
        print("="*80)
        
        return window_performance, type_performance, significance_df
        
    def create_visualizations(self):
        """Generate all required visualizations for 3-month predictions"""
        self.logger.info("Creating visualizations for 3-month predictions...")
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        results_df = pd.DataFrame(self.results)
        valid_results = results_df.dropna(subset=['abs_error']).copy()
        
        # 1. Optimal Window Time Series (Overall)
        fig, ax = plt.subplots(figsize=(15, 8))
        
        dates = self.optimal_windows.index
        optimal_windows = self.optimal_windows['optimal_window']
        
        ax.plot(dates, optimal_windows, linewidth=2, alpha=0.8, color='navy')
        ax.fill_between(dates, optimal_windows, alpha=0.3, color='lightblue')
        
        # Add recession shading
        for start, end in RECESSION_PERIODS:
            recession_start = pd.to_datetime(start)
            recession_end = pd.to_datetime(end)
            if recession_start >= dates.min() and recession_end <= dates.max():
                ax.axvspan(recession_start, recession_end, alpha=0.2, color='red', label='NBER Recession')
        
        ax.set_title('Average Optimal Look-Back Window Over Time\n(3-Month Prediction Horizon)', fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Optimal Window (Months)', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Format x-axis
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'optimal_window_time_series.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Portfolio-Type Specific Trends
        fig, ax = plt.subplots(figsize=(15, 8))
        
        portfolio_types = ['size_bm', 'size_op', 'size_inv', 'size_bm_op', 'size_bm_inv', 'size_op_inv']
        colors = sns.color_palette("husl", len(portfolio_types))
        
        for i, ptype in enumerate(portfolio_types):
            col_name = f'optimal_window_{ptype}'
            if col_name in self.optimal_windows.columns:
                data = self.optimal_windows[col_name].dropna()
                ax.plot(data.index, data.values, label=ptype.replace('_', '-').upper(), 
                       linewidth=2, alpha=0.8, color=colors[i])
        
        # Add recession shading
        for start, end in RECESSION_PERIODS:
            recession_start = pd.to_datetime(start)
            recession_end = pd.to_datetime(end)
            if recession_start >= dates.min() and recession_end <= dates.max():
                ax.axvspan(recession_start, recession_end, alpha=0.1, color='red')
        
        ax.set_title('Optimal Windows by Portfolio Type\n(3-Month Prediction Horizon)', fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Optimal Window (Months)', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Format x-axis
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'optimal_windows_by_portfolio_type.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Individual Window Performance Over Time
        fig, ax = plt.subplots(figsize=(15, 10))
        
        # Calculate rolling MAE for each window
        window_colors = plt.cm.tab10(np.linspace(0, 1, len(LOOKBACK_WINDOWS)))
        
        for i, window in enumerate(LOOKBACK_WINDOWS):
            window_data = valid_results[valid_results['window'] == window]
            if len(window_data) > 0:
                # Calculate rolling 12-month MAE
                rolling_mae = window_data.groupby('date')['abs_error'].mean().rolling(window=12, min_periods=6).mean()
                ax.plot(rolling_mae.index, rolling_mae.values, 
                       label=f'{window}mo', linewidth=2, alpha=0.8, color=window_colors[i])
        
        # Add recession shading
        for start, end in RECESSION_PERIODS:
            recession_start = pd.to_datetime(start)
            recession_end = pd.to_datetime(end)
            ax.axvspan(recession_start, recession_end, alpha=0.1, color='red')
        
        ax.set_title('Performance of Each Look-Back Window Over Time\n(12-Month Rolling MAE, 3-Month Predictions)', 
                    fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Mean Absolute Error (%)', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2)
        
        # Format x-axis
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'window_performance_time_series.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Performance Heatmap by Decades
        decades = [(1973, 1982), (1983, 1992), (1993, 2002), (2003, 2023)]
        decade_labels = ['1973-1982', '1983-1992', '1993-2002', '2003-2023']
        
        decade_performance = []
        for start_year, end_year in decades:
            decade_data = valid_results[
                (valid_results['date'].dt.year >= start_year) &
                (valid_results['date'].dt.year <= end_year)
            ]
            if len(decade_data) > 0:
                decade_mae = decade_data.groupby('window')['abs_error'].mean()
                decade_performance.append(decade_mae)
            else:
                decade_performance.append(pd.Series(index=LOOKBACK_WINDOWS, dtype=float))
        
        performance_matrix = pd.DataFrame(decade_performance, index=decade_labels).T
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        sns.heatmap(performance_matrix, 
                   cmap='RdYlGn_r',
                   annot=True, 
                   fmt='.3f',
                   cbar_kws={'label': 'Mean Absolute Error (%)'},
                   ax=ax)
        
        ax.set_title('Look-Back Window Performance by Decade\n(3-Month Prediction Horizon)', fontsize=16, fontweight='bold')
        ax.set_xlabel('Decade', fontsize=12)
        ax.set_ylabel('Look-Back Window (Months)', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'performance_heatmap_decades.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 5. Distribution of Optimal Windows
        optimal_window_counts = valid_results.loc[
            valid_results.groupby(['date', 'portfolio'])['abs_error'].idxmin()
        ]['window'].value_counts().sort_index()
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        # Overall distribution
        optimal_window_counts.plot(kind='bar', ax=axes[0], color='skyblue', alpha=0.8)
        axes[0].set_title('Overall Distribution of Optimal Windows\n(3-Month Predictions)', fontweight='bold')
        axes[0].set_xlabel('Window (Months)')
        axes[0].set_ylabel('Frequency')
        axes[0].tick_params(axis='x', rotation=0)
        
        # By decade
        decade_ranges = [(1970, 1979), (1980, 1989), (1990, 1999), (2000, 2023)]
        decade_names = ['1970s', '1980s', '1990s', '2000s']
        
        for i, ((start_year, end_year), decade_name) in enumerate(zip(decade_ranges, decade_names)):
            if i >= 3:  # Only plot first 3 decades in subplots
                break
                
            decade_data = valid_results[
                (valid_results['date'].dt.year >= start_year) &
                (valid_results['date'].dt.year <= end_year)
            ]
            
            if len(decade_data) > 0:
                decade_optimal = decade_data.loc[
                    decade_data.groupby(['date', 'portfolio'])['abs_error'].idxmin()
                ]['window'].value_counts().sort_index()
                
                decade_optimal.plot(kind='bar', ax=axes[i+1], alpha=0.8)
                axes[i+1].set_title(f'{decade_name}', fontweight='bold')
                axes[i+1].set_xlabel('Window (Months)')
                axes[i+1].set_ylabel('Frequency')
                axes[i+1].tick_params(axis='x', rotation=0)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'optimal_window_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 6. Oracle vs Fixed Window Performance
        if self.oracle_results is not None:
            fig, ax = plt.subplots(figsize=(15, 8))
            
            # Calculate oracle performance over time
            oracle_monthly = self.oracle_results.groupby('date')['oracle_abs_error'].mean()
            
            # Calculate best fixed window performance over time
            best_window = valid_results.groupby('window')['abs_error'].mean().idxmin()
            best_fixed_monthly = valid_results[valid_results['window'] == best_window].groupby('date')['abs_error'].mean()
            
            ax.plot(oracle_monthly.index, oracle_monthly.values, 
                   label='Oracle Strategy', linewidth=2, alpha=0.8, color='green')
            ax.plot(best_fixed_monthly.index, best_fixed_monthly.values, 
                   label=f'Best Fixed Window ({best_window}mo)', linewidth=2, alpha=0.8, color='blue')
            
            # Add recession shading
            for start, end in RECESSION_PERIODS:
                recession_start = pd.to_datetime(start)
                recession_end = pd.to_datetime(end)
                ax.axvspan(recession_start, recession_end, alpha=0.1, color='red')
            
            ax.set_title('Oracle Strategy vs Best Fixed Window Performance\n(3-Month Prediction Horizon)', fontsize=16, fontweight='bold')
            ax.set_xlabel('Date', fontsize=12)
            ax.set_ylabel('Mean Absolute Error (%)', fontsize=12)
            ax.grid(True, alpha=0.3)
            ax.legend()
            
            # Format x-axis
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
            ax.xaxis.set_major_locator(mdates.YearLocator(5))
            plt.xticks(rotation=45)
            
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / 'oracle_vs_fixed_performance.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        self.logger.info("All 3-month prediction visualizations created")
        
    def run_robustness_checks(self):
        """Run comprehensive robustness checks for 3-month predictions"""
        self.logger.info("Running robustness checks for 3-month predictions...")
        
        results_df = pd.DataFrame(self.results)
        valid_results = results_df.dropna(subset=['abs_error']).copy()
        
        robustness_results = {}
        
        # 1. Subsample Analysis
        decades = {
            '1980s': (1980, 1989),
            '1990s': (1990, 1999), 
            '2000s': (2000, 2009),
            '2010s': (2010, 2023)
        }
        
        subsample_performance = {}
        for decade_name, (start_year, end_year) in decades.items():
            decade_data = valid_results[
                (valid_results['date'].dt.year >= start_year) &
                (valid_results['date'].dt.year <= end_year)
            ]
            
            if len(decade_data) > 0:
                decade_perf = decade_data.groupby('window')['abs_error'].mean()
                subsample_performance[decade_name] = decade_perf
        
        subsample_df = pd.DataFrame(subsample_performance)
        robustness_results['subsample_analysis'] = subsample_df
        
        # 2. Alternative Metrics (RMSE)
        rmse_performance = valid_results.groupby('window').apply(
            lambda x: np.sqrt(x['squared_error'].mean())
        )
        robustness_results['rmse_performance'] = rmse_performance
        
        # 3. Portfolio Type Robustness
        type_robustness = {}
        for ptype in valid_results['portfolio_type'].unique():
            type_data = valid_results[valid_results['portfolio_type'] == ptype]
            type_perf = type_data.groupby('window')['abs_error'].mean()
            type_robustness[ptype] = type_perf
        
        type_robustness_df = pd.DataFrame(type_robustness)
        robustness_results['portfolio_type_robustness'] = type_robustness_df
        
        # 4. Missing Data Sensitivity
        # Calculate data availability by window
        data_availability = valid_results.groupby('window')['n_observations'].agg(['mean', 'std', 'min'])
        robustness_results['data_availability'] = data_availability
        
        # 5. Volatility Regime Analysis
        # Calculate rolling volatility
        market_returns = self.factors['Mkt-RF']
        rolling_vol = market_returns.rolling(window=12).std() * np.sqrt(12)  # Annualized
        
        # Define high/low volatility periods
        vol_median = rolling_vol.median()
        high_vol_dates = rolling_vol[rolling_vol > vol_median].index
        low_vol_dates = rolling_vol[rolling_vol <= vol_median].index
        
        high_vol_results = valid_results[valid_results['date'].isin(high_vol_dates)]
        low_vol_results = valid_results[valid_results['date'].isin(low_vol_dates)]
        
        if len(high_vol_results) > 0 and len(low_vol_results) > 0:
            vol_regime_performance = pd.DataFrame({
                'high_volatility': high_vol_results.groupby('window')['abs_error'].mean(),
                'low_volatility': low_vol_results.groupby('window')['abs_error'].mean()
            })
            robustness_results['volatility_regime_analysis'] = vol_regime_performance
        
        # Save all robustness results
        for check_name, result in robustness_results.items():
            if isinstance(result, pd.DataFrame):
                result.to_csv(OUTPUT_DIR / f'robustness_{check_name}.csv')
            elif isinstance(result, pd.Series):
                result.to_csv(OUTPUT_DIR / f'robustness_{check_name}.csv', header=True)
        
        self.logger.info("3-month prediction robustness checks completed")
        
        return robustness_results
        
    def save_final_results(self):
        """Save all final results and create summary report for 3-month predictions"""
        self.logger.info("Saving final results for 3-month predictions...")
        
        # Save complete results
        results_df = pd.DataFrame(self.results)
        results_df.to_csv(OUTPUT_DIR / 'complete_results.csv', index=False)
        results_df.to_pickle(OUTPUT_DIR / 'complete_results.pkl')
        
        # Create summary report
        report_lines = [
            "DMH-FF5 PHASE 1 ANALYSIS REPORT - 3-MONTH PREDICTION HORIZON",
            "=" * 65,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Evaluation Period: {EVALUATION_START} to {EVALUATION_END}",
            f"Prediction Horizon: 3 months",
            "",
            "ANALYSIS SCOPE:",
            f"  Look-back Windows: {LOOKBACK_WINDOWS}",
            f"  Total Portfolios: {len(results_df['portfolio'].unique())}",
            f"  Evaluation Dates: {len(results_df['date'].unique())}",
            f"  Total Calculations: {len(results_df):,}",
            f"  Valid Predictions: {len(results_df.dropna(subset=['abs_error'])):,}",
            f"  Parallel Processes: {N_PROCESSES}",
            "",
            "KEY FINDINGS (3-MONTH PREDICTIONS):",
        ]
        
        # Add performance summary
        window_performance = pd.read_csv(OUTPUT_DIR / 'window_performance_summary.csv', index_col=0)
        best_window = window_performance['Mean_MAE'].idxmin()
        best_mae = window_performance.loc[best_window, 'Mean_MAE']
        worst_window = window_performance['Mean_MAE'].idxmax()
        worst_mae = window_performance.loc[worst_window, 'Mean_MAE']
        
        report_lines.extend([
            f"  Best Fixed Window: {best_window} months (MAE: {best_mae:.4f}%)",
            f"  Worst Fixed Window: {worst_window} months (MAE: {worst_mae:.4f}%)",
            f"  Performance Range: {((worst_mae - best_mae) / best_mae * 100):.2f}% difference",
            ""
        ])
        
        # Oracle performance
        if self.oracle_results is not None:
            oracle_mae = self.oracle_results['oracle_abs_error'].mean()
            oracle_improvement = ((best_mae - oracle_mae) / best_mae * 100)
            report_lines.extend([
                f"  Oracle Strategy MAE: {oracle_mae:.4f}%",
                f"  Oracle vs Best Fixed: {oracle_improvement:.2f}% improvement",
                ""
            ])
        
        # Add optimal window statistics
        optimal_counts = results_df.dropna(subset=['abs_error']).loc[
            results_df.dropna(subset=['abs_error']).groupby(['date', 'portfolio'])['abs_error'].idxmin()
        ]['window'].value_counts().sort_index()
        
        report_lines.extend([
            "OPTIMAL WINDOW DISTRIBUTION (3-MONTH PREDICTIONS):",
        ])
        
        for window in LOOKBACK_WINDOWS:
            count = optimal_counts.get(window, 0)
            pct = count / optimal_counts.sum() * 100 if optimal_counts.sum() > 0 else 0
            report_lines.append(f"  {window:3d} months: {count:6d} times ({pct:5.1f}%)")
        
        report_lines.extend([
            "",
            "GENERATED FILES:",
            f"  Main Results: {OUTPUT_DIR}/",
            "  - complete_results.csv (detailed results)",
            "  - oracle_results.csv (oracle strategy performance)",
            "  - optimal_windows_time_series.csv (ground truth for ML)",
            "  - window_performance_summary.csv",
            "  - statistical_significance.csv",
            "  - robustness_*.csv (robustness checks)",
            "  - *.png (visualizations)",
            "",
            "READY FOR PHASE 2:",
            "  Ground truth target variable: optimal_windows_time_series.csv",
            "  Oracle performance benchmark: oracle_results.csv",
            "  Feature engineering period: July 1973 - December 2023",
            f"  ML training samples: {len(self.optimal_windows)} months"
        ])
        
        report_text = "\n".join(report_lines)
        
        # Save report
        with open(OUTPUT_DIR / 'phase1_analysis_report.txt', 'w') as f:
            f.write(report_text)
        
        self.logger.info(f"phase 1 3-month prediction analysis complete. all outputs saved to: {OUTPUT_DIR}")
        self.logger.info(f"generated {len(self.results):,} predictions across {len(results_df['date'].unique())} months")
        self.logger.info(f"ground truth for ml model: {len(self.optimal_windows)} optimal window observations")
        
        print("\n" + "="*70)
        print("dmh-ff5 phase 1 complete - 3-month prediction horizon")
        print("="*70)
        print(report_text)
        
    def run_complete_analysis(self):
        """execute the complete phase 1 analysis pipeline for 3-month predictions"""
        
        try:
            self.load_data()
            
            # Run main analysis
            self.run_analysis()
            
            # Identify optimal windows
            self.identify_optimal_windows()
            
            # Generate performance summaries
            self.generate_performance_summary()
            
            # Create visualizations
            self.create_visualizations()
            
            # Run robustness checks
            self.run_robustness_checks()
            
            # Save final results
            self.save_final_results()
            
        except Exception as e:
            self.logger.error(f"3-month prediction analysis failed: {e}")
            import traceback
            traceback.print_exc()
            raise

if __name__ == "__main__":
    analyzer = DMH_FF5_Analyzer()
    analyzer.run_complete_analysis()
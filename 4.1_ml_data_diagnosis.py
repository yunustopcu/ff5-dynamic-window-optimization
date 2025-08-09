#!/usr/bin/env python3
"""
ml training pipeline comprehensive diagnostics
validates all data sources, alignment, completeness, and pipeline integrity
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Set
from pandas.tseries.offsets import MonthEnd
import pickle

warnings.filterwarnings('ignore')

class MLPipelineDiagnostics:
    def __init__(self):
        self.ML_DATA_DIR = Path('ml_data')
        self.LOOKBACK_RESULTS_1M = Path('look_back_analysis_1month')
        self.FF5_DATA = Path('ff5_data')
        self.VALIDATION_DIR = Path('ff5_validation')
        

        self.macro_dataset = None
        self.portfolio_aware_dataset = None
        self.factors = None
        self.portfolios = None
        self.overall_oracle = None
        self.portfolio_oracle = None
        

        self.ANALYSIS_START = '1973-07-01'
        self.END_DATE = '2023-12-31'
        self.EXPANDING_START = '1989-01-01'
        

        self.validation_results = {}
        self.critical_issues = []
        self.warnings = []
        
    def log_issue(self, severity: str, category: str, message: str):
        """log validation issues"""
        issue = {
            'severity': severity,
            'category': category,
            'message': message,
            'timestamp': datetime.now()
        }
        
        if severity == 'CRITICAL':
            self.critical_issues.append(issue)
        else:
            self.warnings.append(issue)
        
        prefix = "critical" if severity == 'CRITICAL' else "warning"
        print(f"{prefix} [{category}]: {message}")
    
    def validate_file_existence(self) -> Dict:
        """validate all required files exist"""
        print("\n" + "="*80)
        print("file existence validation")
        print("="*80)
        
        required_files = {
            'ML Datasets': {
                'macro_model_dataset.csv': self.ML_DATA_DIR / 'macro_model_dataset.csv',
                'portfolio_aware_dataset.csv': self.ML_DATA_DIR / 'portfolio_aware_dataset.csv',
                'market_relative_characteristics.csv': self.ML_DATA_DIR / 'market_relative_characteristics.csv'
            },
            'FF5 Data': {
                'ff5_factors.csv': self.FF5_DATA / 'ff5_factors.csv',
                'stock_universe.csv': self.FF5_DATA / 'stock_universe.csv'
            },
            'Portfolio Returns': {
                'size_bm_returns.csv': self.VALIDATION_DIR / 'size_bm_returns.csv',
                'size_op_returns.csv': self.VALIDATION_DIR / 'size_op_returns.csv',
                'size_inv_returns.csv': self.VALIDATION_DIR / 'size_inv_returns.csv'
            },
            'Oracle Results': {
                'optimal_windows_overall.csv': self.LOOKBACK_RESULTS_1M / 'optimal_windows_overall.csv',
                'oracle_results_portfolio_specific.csv': self.LOOKBACK_RESULTS_1M / 'oracle_results_portfolio_specific.csv',
                'window_performance_summary.csv': self.LOOKBACK_RESULTS_1M / 'window_performance_summary.csv'
            }
        }
        
        file_status = {}
        
        for category, files in required_files.items():
            print(f"\n{category}:")
            category_status = {}
            
            for file_name, file_path in files.items():
                exists = file_path.exists()
                size = file_path.stat().st_size if exists else 0
                
                status = "✓" if exists else "✗"
                size_mb = size / (1024 * 1024)
                
                print(f"  {status} {file_name:<35} ({size_mb:.1f} MB)")
                
                category_status[file_name] = {
                    'exists': exists,
                    'path': str(file_path),
                    'size_mb': size_mb
                }
                
                if not exists:
                    self.log_issue('CRITICAL', 'FILE_MISSING', f"Required file missing: {file_path}")
            
            file_status[category] = category_status
        
        return file_status
    
    def load_and_validate_datasets(self) -> Dict:
        """load all datasets and perform basic validation"""
        print("\n" + "="*80)
        print("dataset loading and basic validation")
        print("="*80)
        
        loading_results = {}
        

        try:
            print("\nloading macro model dataset...")
            self.macro_dataset = pd.read_csv(self.ML_DATA_DIR / 'macro_model_dataset.csv')
            self.macro_dataset['date'] = pd.to_datetime(self.macro_dataset['date'])
            self.macro_dataset = self.macro_dataset.set_index('date')
            
            loading_results['macro'] = {
                'loaded': True,
                'shape': self.macro_dataset.shape,
                'date_range': (self.macro_dataset.index.min(), self.macro_dataset.index.max()),
                'columns': list(self.macro_dataset.columns),
                'missing_values': self.macro_dataset.isnull().sum().sum()
            }
            
            print(f"  shape: {self.macro_dataset.shape}")
            print(f"  date range: {self.macro_dataset.index.min()} to {self.macro_dataset.index.max()}")
            print(f"  missing values: {loading_results['macro']['missing_values']}")
            
            if loading_results['macro']['missing_values'] > 0:
                self.log_issue('WARNING', 'DATA_QUALITY', 
                             f"Macro dataset has {loading_results['macro']['missing_values']} missing values")
            
        except Exception as e:
            self.log_issue('CRITICAL', 'LOADING_ERROR', f"Failed to load macro dataset: {e}")
            loading_results['macro'] = {'loaded': False, 'error': str(e)}
        

        try:
            print("\nloading portfolio-aware dataset...")
            self.portfolio_aware_dataset = pd.read_csv(self.ML_DATA_DIR / 'portfolio_aware_dataset.csv')
            self.portfolio_aware_dataset['date'] = pd.to_datetime(self.portfolio_aware_dataset['date'])
            self.portfolio_aware_dataset = self.portfolio_aware_dataset.set_index('date')
            
            loading_results['portfolio_aware'] = {
                'loaded': True,
                'shape': self.portfolio_aware_dataset.shape,
                'date_range': (self.portfolio_aware_dataset.index.min(), self.portfolio_aware_dataset.index.max()),
                'columns': list(self.portfolio_aware_dataset.columns),
                'missing_values': self.portfolio_aware_dataset.isnull().sum().sum(),
                'unique_portfolios': len(self.portfolio_aware_dataset['portfolio'].unique()) if 'portfolio' in self.portfolio_aware_dataset.columns else 0
            }
            
            print(f"  shape: {self.portfolio_aware_dataset.shape}")
            print(f"  date range: {self.portfolio_aware_dataset.index.min()} to {self.portfolio_aware_dataset.index.max()}")
            print(f"  unique portfolios: {loading_results['portfolio_aware']['unique_portfolios']}")
            print(f"  missing values: {loading_results['portfolio_aware']['missing_values']}")
            
            if loading_results['portfolio_aware']['missing_values'] > 0:
                self.log_issue('WARNING', 'DATA_QUALITY', 
                             f"Portfolio-aware dataset has {loading_results['portfolio_aware']['missing_values']} missing values")
            
        except Exception as e:
            self.log_issue('CRITICAL', 'LOADING_ERROR', f"Failed to load portfolio-aware dataset: {e}")
            loading_results['portfolio_aware'] = {'loaded': False, 'error': str(e)}
        
        # Load FF5 factors
        try:
            print("\n Loading FF5 Factors...")
            self.factors = pd.read_csv(self.FF5_DATA / 'ff5_factors.csv')
            self.factors['Date'] = pd.to_datetime(self.factors['Date'])
            self.factors = self.factors.set_index('Date')
            
            loading_results['factors'] = {
                'loaded': True,
                'shape': self.factors.shape,
                'date_range': (self.factors.index.min(), self.factors.index.max()),
                'columns': list(self.factors.columns),
                'missing_values': self.factors.isnull().sum().sum()
            }
            
            print(f"   Shape: {self.factors.shape}")
            print(f"   Date range: {self.factors.index.min()} to {self.factors.index.max()}")
            print(f"   Factor columns: {list(self.factors.columns)}")
            print(f"   Missing values: {loading_results['factors']['missing_values']}")
            
        except Exception as e:
            self.log_issue('CRITICAL', 'LOADING_ERROR', f"Failed to load FF5 factors: {e}")
            loading_results['factors'] = {'loaded': False, 'error': str(e)}
        
        # Load portfolio returns
        try:
            print("\n Loading Portfolio Returns...")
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
                df = pd.read_csv(self.VALIDATION_DIR / filename)
                df['date'] = pd.to_datetime(df['date'])
                df['portfolio_type'] = portfolio_type
                portfolio_dfs.append(df)
                print(f"   Loaded {filename}: {df.shape}")
            
            self.portfolios = pd.concat(portfolio_dfs, ignore_index=True)
            self.portfolios = self.portfolios.set_index('date')
            
            loading_results['portfolios'] = {
                'loaded': True,
                'shape': self.portfolios.shape,
                'date_range': (self.portfolios.index.min(), self.portfolios.index.max()),
                'portfolio_types': list(self.portfolios['portfolio_type'].unique()) if 'portfolio_type' in self.portfolios.columns else [],
                'unique_portfolios': len(self.portfolios['portfolio'].unique()) if 'portfolio' in self.portfolios.columns else 0,
                'missing_values': self.portfolios.isnull().sum().sum()
            }
            
            print(f"   Combined shape: {self.portfolios.shape}")
            print(f"   Portfolio types: {loading_results['portfolios']['portfolio_types']}")
            print(f"   Unique portfolios: {loading_results['portfolios']['unique_portfolios']}")
            
        except Exception as e:
            self.log_issue('CRITICAL', 'LOADING_ERROR', f"Failed to load portfolio returns: {e}")
            loading_results['portfolios'] = {'loaded': False, 'error': str(e)}
        
        # Load oracle results
        try:
            print("\n Loading Oracle Results...")
            
            # Overall oracle
            self.overall_oracle = pd.read_csv(self.LOOKBACK_RESULTS_1M / 'optimal_windows_overall.csv')
            self.overall_oracle['date'] = pd.to_datetime(self.overall_oracle['date'])
            self.overall_oracle = self.overall_oracle.set_index('date')
            
            # Portfolio-specific oracle
            self.portfolio_oracle = pd.read_csv(self.LOOKBACK_RESULTS_1M / 'oracle_results_portfolio_specific.csv')
            self.portfolio_oracle['date'] = pd.to_datetime(self.portfolio_oracle['date'])
            
            loading_results['oracle'] = {
                'loaded': True,
                'overall_shape': self.overall_oracle.shape,
                'portfolio_shape': self.portfolio_oracle.shape,
                'overall_date_range': (self.overall_oracle.index.min(), self.overall_oracle.index.max()),
                'portfolio_date_range': (self.portfolio_oracle['date'].min(), self.portfolio_oracle['date'].max()),
                'overall_missing': self.overall_oracle.isnull().sum().sum(),
                'portfolio_missing': self.portfolio_oracle.isnull().sum().sum(),
                'oracle_portfolios': len(self.portfolio_oracle['portfolio'].unique()) if 'portfolio' in self.portfolio_oracle.columns else 0
            }
            
            print(f"   Overall oracle shape: {loading_results['oracle']['overall_shape']}")
            print(f"   Portfolio oracle shape: {loading_results['oracle']['portfolio_shape']}")
            print(f"   Oracle portfolios: {loading_results['oracle']['oracle_portfolios']}")
            
        except Exception as e:
            self.log_issue('CRITICAL', 'LOADING_ERROR', f"Failed to load oracle results: {e}")
            loading_results['oracle'] = {'loaded': False, 'error': str(e)}
        
        return loading_results
    
    def validate_date_alignment(self) -> Dict:
        """Validate date alignment across all datasets"""
        print("\n" + "="*80)
        print("DATE ALIGNMENT VALIDATION")
        print("="*80)
        
        if not all([self.macro_dataset is not None, self.portfolio_aware_dataset is not None, 
                   self.factors is not None, self.portfolios is not None]):
            self.log_issue('CRITICAL', 'DATE_ALIGNMENT', "Cannot validate alignment - some datasets failed to load")
            return {'validation_possible': False}
        
        # Get date ranges for each dataset
        datasets = {
            'macro': self.macro_dataset.index,
            'portfolio_aware': self.portfolio_aware_dataset.index,
            'factors': self.factors.index,
            'portfolios': self.portfolios.index,
            'overall_oracle': self.overall_oracle.index,
            'portfolio_oracle': pd.to_datetime(self.portfolio_oracle['date'])
        }
        
        print("\nDate Range Analysis:")
        date_info = {}
        
        for name, dates in datasets.items():
            unique_dates = dates.unique()
            date_info[name] = {
                'start': dates.min(),
                'end': dates.max(),
                'unique_count': len(unique_dates),
                'total_count': len(dates),
                'frequency': 'monthly' if len(unique_dates) == len(dates) else 'duplicated'
            }
            
            print(f"  {name:<20}: {date_info[name]['start']} to {date_info[name]['end']} "
                  f"({date_info[name]['unique_count']} unique dates)")
        
        # Check overlap between critical datasets
        print("\nDate Overlap Analysis:")
        
        # ML datasets should have same dates
        ml_dates_macro = set(self.macro_dataset.index)
        ml_dates_portfolio = set(self.portfolio_aware_dataset.index.unique())
        
        ml_overlap = ml_dates_macro & ml_dates_portfolio
        ml_only_macro = ml_dates_macro - ml_dates_portfolio
        ml_only_portfolio = ml_dates_portfolio - ml_dates_macro
        
        print(f"  ML Datasets Common Dates: {len(ml_overlap)}")
        print(f"  Macro-only dates: {len(ml_only_macro)}")
        print(f"  Portfolio-only dates: {len(ml_only_portfolio)}")
        
        if ml_only_macro or ml_only_portfolio:
            self.log_issue('CRITICAL', 'DATE_ALIGNMENT', 
                         f"ML datasets have mismatched dates: {len(ml_only_macro)} macro-only, {len(ml_only_portfolio)} portfolio-only")
        
        # Check factor data coverage
        factor_dates = set(self.factors.index)
        ml_factor_overlap = ml_dates_macro & factor_dates
        missing_factors = ml_dates_macro - factor_dates
        
        print(f"  ML-Factor overlap: {len(ml_factor_overlap)}/{len(ml_dates_macro)} ({len(ml_factor_overlap)/len(ml_dates_macro)*100:.1f}%)")
        if missing_factors:
            print(f"  Missing factor dates: {len(missing_factors)}")
            self.log_issue('CRITICAL', 'DATE_ALIGNMENT', 
                         f"Factor data missing for {len(missing_factors)} ML dataset dates")
        
        # Check portfolio return coverage
        portfolio_dates = set(self.portfolios.index.unique())
        ml_portfolio_overlap = ml_dates_macro & portfolio_dates
        missing_portfolio_returns = ml_dates_macro - portfolio_dates
        
        print(f"  ML-Portfolio Returns overlap: {len(ml_portfolio_overlap)}/{len(ml_dates_macro)} ({len(ml_portfolio_overlap)/len(ml_dates_macro)*100:.1f}%)")
        if missing_portfolio_returns:
            print(f"  Missing portfolio return dates: {len(missing_portfolio_returns)}")
            self.log_issue('CRITICAL', 'DATE_ALIGNMENT', 
                         f"Portfolio return data missing for {len(missing_portfolio_returns)} ML dataset dates")
        
        # Check oracle coverage
        oracle_dates = set(self.overall_oracle.index)
        ml_oracle_overlap = ml_dates_macro & oracle_dates
        missing_oracle = ml_dates_macro - oracle_dates
        
        print(f"  ML-Oracle overlap: {len(ml_oracle_overlap)}/{len(ml_dates_macro)} ({len(ml_oracle_overlap)/len(ml_dates_macro)*100:.1f}%)")
        if missing_oracle:
            print(f"  Missing oracle dates: {len(missing_oracle)}")
            self.log_issue('WARNING', 'DATE_ALIGNMENT', 
                         f"Oracle data missing for {len(missing_oracle)} ML dataset dates")
        
        alignment_results = {
            'validation_possible': True,
            'date_info': date_info,
            'ml_common_dates': len(ml_overlap),
            'ml_macro_only': len(ml_only_macro),
            'ml_portfolio_only': len(ml_only_portfolio),
            'factor_coverage_pct': len(ml_factor_overlap)/len(ml_dates_macro)*100 if ml_dates_macro else 0,
            'portfolio_coverage_pct': len(ml_portfolio_overlap)/len(ml_dates_macro)*100 if ml_dates_macro else 0,
            'oracle_coverage_pct': len(ml_oracle_overlap)/len(ml_dates_macro)*100 if ml_dates_macro else 0
        }
        
        return alignment_results
    
    def validate_portfolio_consistency(self) -> Dict:
        """Validate portfolio consistency across datasets"""
        print("\n" + "="*80)
        print("PORTFOLIO CONSISTENCY VALIDATION")
        print("="*80)
        
        if not all([self.portfolio_aware_dataset is not None, self.portfolios is not None, 
                   self.portfolio_oracle is not None]):
            self.log_issue('CRITICAL', 'PORTFOLIO_CONSISTENCY', "Cannot validate portfolios - some datasets failed to load")
            return {'validation_possible': False}
        
        consistency_results = {}
        
        # Get portfolio lists from each dataset
        print("\nPortfolio Inventory by Dataset:")
        
        portfolio_sets = {}
        
        # Portfolio-aware ML dataset
        if 'portfolio' in self.portfolio_aware_dataset.columns:
            ml_portfolios = set(self.portfolio_aware_dataset['portfolio'].unique())
            portfolio_sets['ml_dataset'] = ml_portfolios
            print(f"  ML Dataset: {len(ml_portfolios)} portfolios")
            print(f"    Sample: {list(sorted(ml_portfolios))[:5]}...")
        else:
            self.log_issue('CRITICAL', 'PORTFOLIO_CONSISTENCY', "Portfolio column missing from ML dataset")
            ml_portfolios = set()
        
        # Portfolio returns dataset
        if 'portfolio' in self.portfolios.columns:
            return_portfolios = set(self.portfolios['portfolio'].unique())
            portfolio_sets['returns'] = return_portfolios
            print(f"  Portfolio Returns: {len(return_portfolios)} portfolios")
            print(f"    Sample: {list(sorted(return_portfolios))[:5]}...")
        else:
            self.log_issue('CRITICAL', 'PORTFOLIO_CONSISTENCY', "Portfolio column missing from returns dataset")
            return_portfolios = set()
        
        # Oracle dataset
        if 'portfolio' in self.portfolio_oracle.columns:
            oracle_portfolios = set(self.portfolio_oracle['portfolio'].unique())
            portfolio_sets['oracle'] = oracle_portfolios
            print(f"  Oracle Results: {len(oracle_portfolios)} portfolios")
            print(f"    Sample: {list(sorted(oracle_portfolios))[:5]}...")
        else:
            self.log_issue('CRITICAL', 'PORTFOLIO_CONSISTENCY', "Portfolio column missing from oracle dataset")
            oracle_portfolios = set()
        
        # Check consistency
        print("\nPortfolio Consistency Analysis:")
        
        # Find common portfolios
        all_sets = [s for s in portfolio_sets.values() if s]
        if all_sets:
            common_portfolios = set.intersection(*all_sets)
            all_portfolios = set.union(*all_sets)
            
            print(f"  Common across all datasets: {len(common_portfolios)}")
            print(f"  Total unique portfolios: {len(all_portfolios)}")
            
            # Check for missing portfolios in each dataset
            for dataset_name, portfolio_set in portfolio_sets.items():
                missing = all_portfolios - portfolio_set
                if missing:
                    print(f"  Missing from {dataset_name}: {len(missing)} portfolios")
                    self.log_issue('WARNING', 'PORTFOLIO_CONSISTENCY', 
                                 f"{dataset_name} missing {len(missing)} portfolios: {list(missing)[:5]}...")
                else:
                    print(f"   {dataset_name}: Complete coverage")
            
            consistency_results = {
                'validation_possible': True,
                'portfolio_sets': {k: list(v) for k, v in portfolio_sets.items()},
                'common_portfolios': len(common_portfolios),
                'total_portfolios': len(all_portfolios),
                'consistency_pct': len(common_portfolios) / len(all_portfolios) * 100 if all_portfolios else 0
            }
        else:
            self.log_issue('CRITICAL', 'PORTFOLIO_CONSISTENCY', "No valid portfolio sets found")
            consistency_results = {'validation_possible': False}
        
        return consistency_results
    
    def validate_feature_engineering(self) -> Dict:
        """Validate feature engineering and data preparation"""
        print("\n" + "="*80)
        print("FEATURE ENGINEERING VALIDATION")
        print("="*80)
        
        if not all([self.macro_dataset is not None, self.portfolio_aware_dataset is not None]):
            self.log_issue('CRITICAL', 'FEATURE_ENGINEERING', "Cannot validate features - ML datasets failed to load")
            return {'validation_possible': False}
        
        feature_results = {}
        
        # Analyze macro dataset features
        print("\n Macro Dataset Feature Analysis:")
        macro_features = [col for col in self.macro_dataset.columns if col.endswith('_lag1')]
        macro_non_features = [col for col in self.macro_dataset.columns if not col.endswith('_lag1')]
        
        # Separate macro and oracle time series features
        oracle_ts_features = [col for col in macro_features if col.startswith('oracle_window_')]
        pure_macro_features = [col for col in macro_features if not col.startswith('oracle_window_')]
        
        print(f"  Total lagged features: {len(macro_features)}")
        print(f"  Macro economic features: {len(pure_macro_features)}")
        print(f"  Oracle time series features: {len(oracle_ts_features)}")
        print(f"  Non-feature columns: {len(macro_non_features)} - {macro_non_features}")
        
        feature_results['macro'] = {
            'total_features': len(macro_features),
            'macro_features': len(pure_macro_features),
            'oracle_ts_features': len(oracle_ts_features),
            'feature_names': macro_features,
            'oracle_ts_names': oracle_ts_features,
            'non_feature_columns': macro_non_features,
            'expected_features': 20,  
            'expected_macro_features': 16,
            'expected_oracle_features': 4,
            'feature_count_correct': len(macro_features) == 20 and len(oracle_ts_features) == 4
        }
        
        if len(macro_features) != 20:
            self.log_issue('WARNING', 'FEATURE_ENGINEERING', 
                         f"Macro dataset has {len(macro_features)} features, expected 20 (16 macro + 4 oracle time series)")
        
        if len(oracle_ts_features) != 4:
            self.log_issue('WARNING', 'FEATURE_ENGINEERING', 
                         f"Macro dataset has {len(oracle_ts_features)} oracle time series features, expected 4")
        
        # Check for required target variable
        if 'optimal_window' not in self.macro_dataset.columns:
            self.log_issue('CRITICAL', 'FEATURE_ENGINEERING', "optimal_window target missing from macro dataset")
        else:
            print(f"   Target variable present: optimal_window")
            target_stats = self.macro_dataset['optimal_window'].describe()
            print(f"    Range: {target_stats['min']:.0f} - {target_stats['max']:.0f} months")
            print(f"    Mean: {target_stats['mean']:.1f} months")
        
        # Analyze portfolio-aware dataset features
        print("\n Portfolio-Aware Dataset Feature Analysis:")
        portfolio_features = [col for col in self.portfolio_aware_dataset.columns if col.endswith('_lag1')]
        portfolio_non_features = [col for col in self.portfolio_aware_dataset.columns if not col.endswith('_lag1')]
        
        # Separate macro, portfolio characteristics, and oracle time series features
        oracle_ts_features_portfolio = [col for col in portfolio_features if col.startswith('oracle_window_')]
        portfolio_char_features = [col for col in portfolio_features if col.endswith('_percentile_lag1')]
        pure_macro_features_portfolio = [col for col in portfolio_features 
                                       if not col.endswith('_percentile_lag1') and not col.startswith('oracle_window_')]
        
        print(f"  Total lagged features: {len(portfolio_features)}")
        print(f"  Macro economic features: {len(pure_macro_features_portfolio)}")
        print(f"  Portfolio characteristics: {len(portfolio_char_features)}")
        print(f"  Oracle time series features: {len(oracle_ts_features_portfolio)}")
        print(f"  Non-feature columns: {len(portfolio_non_features)} - {portfolio_non_features}")
        
        feature_results['portfolio_aware'] = {
            'total_features': len(portfolio_features),
            'macro_features': len(pure_macro_features_portfolio),
            'portfolio_features': len(portfolio_char_features),
            'oracle_ts_features': len(oracle_ts_features_portfolio),
            'feature_names': portfolio_features,
            'portfolio_char_names': portfolio_char_features,
            'oracle_ts_names': oracle_ts_features_portfolio,
            'non_feature_columns': portfolio_non_features,
            'expected_total_features': 26,  
            'expected_macro_features': 16,
            'expected_portfolio_features': 6,
            'expected_oracle_features': 4,
            'feature_count_correct': (len(portfolio_features) == 26 and 
                                    len(portfolio_char_features) == 6 and 
                                    len(oracle_ts_features_portfolio) == 4)
        }
        
        if len(portfolio_features) != 26:
            self.log_issue('WARNING', 'FEATURE_ENGINEERING', 
                         f"Portfolio dataset has {len(portfolio_features)} features, expected 26 (16 macro + 6 portfolio + 4 oracle time series)")
        
        if len(portfolio_char_features) != 6:
            self.log_issue('WARNING', 'FEATURE_ENGINEERING', 
                         f"Portfolio dataset has {len(portfolio_char_features)} portfolio characteristics, expected 6")
        
        if len(oracle_ts_features_portfolio) != 4:
            self.log_issue('WARNING', 'FEATURE_ENGINEERING', 
                         f"Portfolio dataset has {len(oracle_ts_features_portfolio)} oracle time series features, expected 4")
        
        print("\n Portfolio Characteristics Validation:")
        for char in portfolio_char_features:
            if char in self.portfolio_aware_dataset.columns:
                values = self.portfolio_aware_dataset[char].dropna()
                if len(values) > 0:
                    min_val, max_val = values.min(), values.max()
                    mean_val = values.mean()
                    
                    print(f"  {char.replace('_lag1', ''):<30}: [{min_val:6.1f}, {max_val:6.1f}] (mean: {mean_val:5.1f})")
                    
                    if min_val < 0 or max_val > 100:
                        self.log_issue('CRITICAL', 'FEATURE_ENGINEERING', 
                                     f"{char} has values outside [0,100] range: [{min_val:.1f}, {max_val:.1f}]")
                    
                    if mean_val < 25 or mean_val > 75:
                        self.log_issue('WARNING', 'FEATURE_ENGINEERING', 
                                     f"{char} has unusual mean {mean_val:.1f} (expected ~50 for percentiles)")
        
        # Validate Oracle Time Series Features
        print("\n Oracle Time Series Features Validation:")
        
        expected_oracle_features = [
            'oracle_window_lag1',
            'oracle_window_3ma_lag1', 
            'oracle_window_change_lag1',
            'oracle_window_volatility_6m_lag1'
        ]
        
        # Check both macro and portfolio-aware datasets
        for dataset_name, oracle_features in [
            ('macro', oracle_ts_features),
            ('portfolio_aware', oracle_ts_features_portfolio)
        ]:
            print(f"\n  {dataset_name.title()} Dataset Oracle Features:")
            dataset = self.macro_dataset if dataset_name == 'macro' else self.portfolio_aware_dataset
            
            for expected_feature in expected_oracle_features:
                if expected_feature in oracle_features:
                    values = dataset[expected_feature].dropna()
                    if len(values) > 0:
                        min_val, max_val = values.min(), values.max()
                        mean_val = values.mean()
                        std_val = values.std()
                        
                        print(f"    {expected_feature:<35}: [{min_val:6.1f}, {max_val:6.1f}] "
                              f"(μ={mean_val:6.1f}, σ={std_val:5.1f})")
                        
                        # Validate oracle window values are in reasonable range
                        if 'oracle_window_lag1' in expected_feature or 'oracle_window_3ma_lag1' in expected_feature:
                            if min_val < 9 or max_val > 120:
                                self.log_issue('WARNING', 'FEATURE_ENGINEERING', 
                                             f"{expected_feature} has values outside expected window range [9,120]: [{min_val:.1f}, {max_val:.1f}]")
                        
                        # Check for excessive missing values
                        missing_pct = (len(dataset) - len(values)) / len(dataset) * 100
                        if missing_pct > 50:
                            self.log_issue('CRITICAL', 'FEATURE_ENGINEERING', 
                                         f"{expected_feature} has {missing_pct:.1f}% missing values (too high for oracle features)")
                        elif missing_pct > 20:
                            self.log_issue('WARNING', 'FEATURE_ENGINEERING', 
                                         f"{expected_feature} has {missing_pct:.1f}% missing values (expected ~10-15% for lag features)")
                    else:
                        self.log_issue('CRITICAL', 'FEATURE_ENGINEERING', 
                                     f"{expected_feature} has no valid values in {dataset_name} dataset")
                else:
                    self.log_issue('CRITICAL', 'FEATURE_ENGINEERING', 
                                 f"Missing required oracle feature: {expected_feature} in {dataset_name} dataset")
        
        # Check for missing values in features
        print("\n Missing Value Analysis:")
        
        macro_missing = self.macro_dataset[macro_features].isnull().sum()
        macro_total_missing = macro_missing.sum()
        
        portfolio_missing = self.portfolio_aware_dataset[portfolio_features].isnull().sum()
        portfolio_total_missing = portfolio_missing.sum()
        
        print(f"  Macro features missing values: {macro_total_missing}")
        print(f"  Portfolio features missing values: {portfolio_total_missing}")
        
        if macro_total_missing > 0:
            self.log_issue('CRITICAL', 'FEATURE_ENGINEERING', 
                         f"Macro dataset has {macro_total_missing} missing feature values")
        
        if portfolio_total_missing > 0:
            self.log_issue('CRITICAL', 'FEATURE_ENGINEERING', 
                         f"Portfolio dataset has {portfolio_total_missing} missing feature values")
        
        return feature_results
    
    def validate_expanding_window_feasibility(self) -> Dict:
        """Validate expanding window validation is feasible"""
        print("\n" + "="*80)
        print("EXPANDING WINDOW VALIDATION FEASIBILITY")
        print("="*80)
        
        if not all([self.macro_dataset is not None, self.portfolio_aware_dataset is not None]):
            self.log_issue('CRITICAL', 'EXPANDING_WINDOW', "Cannot validate expanding window - ML datasets failed to load")
            return {'validation_possible': False}
        
        expanding_results = {}
        
        expanding_periods = []
        for test_year in range(1989, 2024):
            expanding_periods.append({
                'name': f'Year_{test_year}',
                'train_start': '1973-07-01',
                'train_end': f'{test_year-1}-12-31',
                'test_start': f'{test_year}-01-01',
                'test_end': f'{test_year}-12-31'
            })
        
        print(f"Evaluating {len(expanding_periods)} expanding window periods...")
        
        # Check data availability for each period
        period_feasibility = []
        
        for i, period in enumerate(expanding_periods[:5]):  # Check first 5 periods as sample
            period_name = period['name']
            train_start = pd.to_datetime(period['train_start'])
            train_end = pd.to_datetime(period['train_end'])
            test_start = pd.to_datetime(period['test_start'])
            test_end = pd.to_datetime(period['test_end'])
            
            # Check macro data availability
            macro_train = self.macro_dataset[
                (self.macro_dataset.index >= train_start) & 
                (self.macro_dataset.index <= train_end)
            ]
            
            macro_test = self.macro_dataset[
                (self.macro_dataset.index >= test_start) & 
                (self.macro_dataset.index <= test_end)
            ]
            
            # Check portfolio-aware data availability
            portfolio_train = self.portfolio_aware_dataset[
                (self.portfolio_aware_dataset.index >= train_start) & 
                (self.portfolio_aware_dataset.index <= train_end)
            ]
            
            portfolio_test = self.portfolio_aware_dataset[
                (self.portfolio_aware_dataset.index >= test_start) & 
                (self.portfolio_aware_dataset.index <= test_end)
            ]
            
            # Assess feasibility
            macro_feasible = len(macro_train) >= 60 and len(macro_test) >= 6
            portfolio_feasible = len(portfolio_train) >= 500 and len(portfolio_test) >= 50
            
            period_result = {
                'period_name': period_name,
                'macro_train_obs': len(macro_train),
                'macro_test_obs': len(macro_test),
                'portfolio_train_obs': len(portfolio_train),
                'portfolio_test_obs': len(portfolio_test),
                'macro_feasible': macro_feasible,
                'portfolio_feasible': portfolio_feasible,
                'overall_feasible': macro_feasible and portfolio_feasible
            }
            
            period_feasibility.append(period_result)
            
            status = "" if period_result['overall_feasible'] else ""
            print(f"  {status} {period_name}: Macro {len(macro_train):3d}/{len(macro_test):2d}, Portfolio {len(portfolio_train):4d}/{len(portfolio_test):2d}")
            
            if not macro_feasible:
                self.log_issue('CRITICAL', 'EXPANDING_WINDOW', 
                             f"Insufficient macro data for {period_name}: {len(macro_train)} train, {len(macro_test)} test")
            
            if not portfolio_feasible:
                self.log_issue('CRITICAL', 'EXPANDING_WINDOW', 
                             f"Insufficient portfolio data for {period_name}: {len(portfolio_train)} train, {len(portfolio_test)} test")
        
        # Overall feasibility assessment
        feasible_periods = sum(1 for p in period_feasibility if p['overall_feasible'])
        total_checked = len(period_feasibility)
        
        print(f"\nFeasibility Summary (first {total_checked} periods):")
        print(f"  Feasible periods: {feasible_periods}/{total_checked}")
        print(f"  Feasibility rate: {feasible_periods/total_checked*100:.1f}%")
        
        if feasible_periods < total_checked:
            self.log_issue('CRITICAL', 'EXPANDING_WINDOW', 
                         f"Only {feasible_periods}/{total_checked} periods are feasible for validation")
        
        expanding_results = {
            'validation_possible': True,
            'total_periods': len(expanding_periods),
            'periods_checked': total_checked,
            'feasible_periods': feasible_periods,
            'feasibility_rate': feasible_periods/total_checked*100,
            'period_details': period_feasibility
        }
        
        return expanding_results
    
    def validate_oracle_data_integrity(self) -> Dict:
        """Validate oracle data integrity and coverage"""
        print("\n" + "="*80)
        print("ORACLE DATA INTEGRITY VALIDATION")
        print("="*80)
        
        if not all([self.overall_oracle is not None, self.portfolio_oracle is not None]):
            self.log_issue('CRITICAL', 'ORACLE_INTEGRITY', "Cannot validate oracle data - failed to load")
            return {'validation_possible': False}
        
        oracle_results = {}
        
        # Validate overall oracle
        print("\n Overall Oracle Analysis:")
        
        overall_windows = self.overall_oracle['optimal_window'].dropna()
        unique_windows = sorted(overall_windows.unique())
        
        print(f"  Total observations: {len(self.overall_oracle)}")
        print(f"  Non-null windows: {len(overall_windows)}")
        print(f"  Unique windows: {unique_windows}")
        print(f"  Window range: {overall_windows.min()} - {overall_windows.max()} months")
        print(f"  Window distribution:")
        
        window_counts = overall_windows.value_counts().sort_index()
        for window, count in window_counts.items():
            pct = count / len(overall_windows) * 100
            print(f"    {window:3d} months: {count:3d} observations ({pct:5.1f}%)")
        
        oracle_results['overall'] = {
            'total_obs': len(self.overall_oracle),
            'valid_obs': len(overall_windows),
            'missing_obs': len(self.overall_oracle) - len(overall_windows),
            'unique_windows': unique_windows,
            'window_distribution': window_counts.to_dict(),
            'date_range': (self.overall_oracle.index.min(), self.overall_oracle.index.max())
        }
        
        if len(overall_windows) < len(self.overall_oracle):
            missing_count = len(self.overall_oracle) - len(overall_windows)
            self.log_issue('WARNING', 'ORACLE_INTEGRITY', 
                         f"Overall oracle missing {missing_count} window predictions")
        
        # Validate portfolio-specific oracle
        print("\n Portfolio-Specific Oracle Analysis:")
        
        portfolio_windows = self.portfolio_oracle['optimal_window'].dropna()
        oracle_portfolios = self.portfolio_oracle['portfolio'].unique()
        oracle_dates = self.portfolio_oracle['date'].unique()
        
        print(f"  Total observations: {len(self.portfolio_oracle)}")
        print(f"  Non-null windows: {len(portfolio_windows)}")
        print(f"  Unique portfolios: {len(oracle_portfolios)}")
        print(f"  Unique dates: {len(oracle_dates)}")
        print(f"  Expected observations: {len(oracle_portfolios)} × {len(oracle_dates)} = {len(oracle_portfolios) * len(oracle_dates)}")
        
        # Check for complete portfolio × date coverage
        expected_combinations = len(oracle_portfolios) * len(oracle_dates)
        actual_combinations = len(self.portfolio_oracle)
        coverage_pct = actual_combinations / expected_combinations * 100
        
        print(f"  Coverage: {actual_combinations}/{expected_combinations} ({coverage_pct:.1f}%)")
        
        if coverage_pct < 100:
            self.log_issue('WARNING', 'ORACLE_INTEGRITY', 
                         f"Portfolio oracle coverage only {coverage_pct:.1f}% - missing combinations")
        
        # Check window distribution for portfolio oracle
        portfolio_window_counts = portfolio_windows.value_counts().sort_index()
        print(f"  Portfolio oracle window distribution:")
        for window, count in portfolio_window_counts.items():
            pct = count / len(portfolio_windows) * 100
            print(f"    {window:3d} months: {count:4d} observations ({pct:5.1f}%)")
        
        oracle_results['portfolio_specific'] = {
            'total_obs': len(self.portfolio_oracle),
            'valid_obs': len(portfolio_windows),
            'missing_obs': len(self.portfolio_oracle) - len(portfolio_windows),
            'unique_portfolios': len(oracle_portfolios),
            'unique_dates': len(oracle_dates),
            'expected_combinations': expected_combinations,
            'coverage_pct': coverage_pct,
            'window_distribution': portfolio_window_counts.to_dict(),
            'date_range': (self.portfolio_oracle['date'].min(), self.portfolio_oracle['date'].max())
        }
        
        # Cross-validate oracle consistency
        print("\n Oracle Consistency Check:")
        
        # Check if overall oracle dates match aggregated portfolio oracle dates
        overall_oracle_dates = set(self.overall_oracle.index)
        portfolio_oracle_dates = set(self.portfolio_oracle['date'])
        
        common_dates = overall_oracle_dates & portfolio_oracle_dates
        overall_only = overall_oracle_dates - portfolio_oracle_dates
        portfolio_only = portfolio_oracle_dates - overall_oracle_dates
        
        print(f"  Common dates: {len(common_dates)}")
        print(f"  Overall-only dates: {len(overall_only)}")
        print(f"  Portfolio-only dates: {len(portfolio_only)}")
        
        if overall_only or portfolio_only:
            self.log_issue('WARNING', 'ORACLE_INTEGRITY', 
                         f"Oracle date mismatch: {len(overall_only)} overall-only, {len(portfolio_only)} portfolio-only")
        
        oracle_results['consistency'] = {
            'common_dates': len(common_dates),
            'overall_only_dates': len(overall_only),
            'portfolio_only_dates': len(portfolio_only),
            'date_alignment': len(overall_only) == 0 and len(portfolio_only) == 0
        }
        
        return oracle_results
    
    def validate_data_quality_for_ml(self) -> Dict:
        """Validate data quality specifically for ML training"""
        print("\n" + "="*80)
        print("ML TRAINING DATA QUALITY VALIDATION")
        print("="*80)
        
        if not all([self.macro_dataset is not None, self.portfolio_aware_dataset is not None]):
            self.log_issue('CRITICAL', 'ML_DATA_QUALITY', "Cannot validate ML data quality - datasets failed to load")
            return {'validation_possible': False}
        
        quality_results = {}
        
        print("\n Data Leakage Prevention Check:")
        
        macro_features = [col for col in self.macro_dataset.columns if col.endswith('_lag1')]
        portfolio_features = [col for col in self.portfolio_aware_dataset.columns if col.endswith('_lag1')]
        
        non_lagged_macro = [col for col in self.macro_dataset.columns 
                           if col not in macro_features and col != 'optimal_window']
        non_lagged_portfolio = [col for col in self.portfolio_aware_dataset.columns 
                               if col not in portfolio_features and col not in ['optimal_window', 'portfolio']]
        
        print(f"  Macro dataset - properly lagged features: {len(macro_features)}")
        print(f"  Macro dataset - non-lagged features: {len(non_lagged_macro)} - {non_lagged_macro}")
        print(f"  Portfolio dataset - properly lagged features: {len(portfolio_features)}")
        print(f"  Portfolio dataset - non-lagged features: {len(non_lagged_portfolio)} - {non_lagged_portfolio}")
        
        if non_lagged_macro or non_lagged_portfolio:
            self.log_issue('WARNING', 'ML_DATA_QUALITY', 
                         f"Potential data leakage - non-lagged features found")
        
        # Check for extreme values and outliers
        print("\n Outlier and Extreme Value Detection:")
        
        # Macro dataset
        macro_extreme_counts = {}
        for col in macro_features:
            values = self.macro_dataset[col].dropna()
            if len(values) > 0:
                q1, q3 = values.quantile([0.25, 0.75])
                iqr = q3 - q1
                lower_bound = q1 - 3 * iqr
                upper_bound = q3 + 3 * iqr
                
                extreme_count = ((values < lower_bound) | (values > upper_bound)).sum()
                infinite_count = np.isinf(values).sum()
                
                macro_extreme_counts[col] = {
                    'extreme_outliers': extreme_count,
                    'infinite_values': infinite_count,
                    'extreme_pct': extreme_count / len(values) * 100
                }
                
                if extreme_count > len(values) * 0.05:  # More than 5% extreme outliers
                    self.log_issue('WARNING', 'ML_DATA_QUALITY', 
                                 f"Macro feature {col} has {extreme_count} extreme outliers ({extreme_count/len(values)*100:.1f}%)")
                
                if infinite_count > 0:
                    self.log_issue('CRITICAL', 'ML_DATA_QUALITY', 
                                 f"Macro feature {col} has {infinite_count} infinite values")
        
        total_macro_extremes = sum(counts['extreme_outliers'] for counts in macro_extreme_counts.values())
        total_macro_infinites = sum(counts['infinite_values'] for counts in macro_extreme_counts.values())
        
        print(f"  Macro dataset - total extreme outliers: {total_macro_extremes}")
        print(f"  Macro dataset - total infinite values: {total_macro_infinites}")
        
        # Portfolio dataset 
        portfolio_extreme_counts = {}
        sample_portfolio_features = portfolio_features[:10]  # Check first 10 features
        
        for col in sample_portfolio_features:
            values = self.portfolio_aware_dataset[col].dropna()
            if len(values) > 0:
                q1, q3 = values.quantile([0.25, 0.75])
                iqr = q3 - q1
                lower_bound = q1 - 3 * iqr
                upper_bound = q3 + 3 * iqr
                
                extreme_count = ((values < lower_bound) | (values > upper_bound)).sum()
                infinite_count = np.isinf(values).sum()
                
                portfolio_extreme_counts[col] = {
                    'extreme_outliers': extreme_count,
                    'infinite_values': infinite_count,
                    'extreme_pct': extreme_count / len(values) * 100
                }
                
                if infinite_count > 0:
                    self.log_issue('CRITICAL', 'ML_DATA_QUALITY', 
                                 f"Portfolio feature {col} has {infinite_count} infinite values")
        
        total_portfolio_infinites = sum(counts['infinite_values'] for counts in portfolio_extreme_counts.values())
        print(f"  Portfolio dataset (sample) - infinite values: {total_portfolio_infinites}")
        
        # Check target variable distributions
        print("\n Target Variable Quality:")
        
        # Macro target
        macro_targets = self.macro_dataset['optimal_window'].dropna()
        print(f"  Macro targets - count: {len(macro_targets)}, range: {macro_targets.min()}-{macro_targets.max()}")
        
        # Portfolio target
        portfolio_targets = self.portfolio_aware_dataset['optimal_window'].dropna()
        print(f"  Portfolio targets - count: {len(portfolio_targets)}, range: {portfolio_targets.min()}-{portfolio_targets.max()}")
        
        # Check if targets are reasonable (should be positive integers)
        invalid_macro_targets = macro_targets[(macro_targets <= 0) | (macro_targets != macro_targets.astype(int))]
        invalid_portfolio_targets = portfolio_targets[(portfolio_targets <= 0) | (portfolio_targets != portfolio_targets.astype(int))]
        
        if len(invalid_macro_targets) > 0:
            self.log_issue('CRITICAL', 'ML_DATA_QUALITY', 
                         f"Macro dataset has {len(invalid_macro_targets)} invalid target values")
        
        if len(invalid_portfolio_targets) > 0:
            self.log_issue('CRITICAL', 'ML_DATA_QUALITY', 
                         f"Portfolio dataset has {len(invalid_portfolio_targets)} invalid target values")
        
        quality_results = {
            'validation_possible': True,
            'macro_features_lagged': len(macro_features),
            'portfolio_features_lagged': len(portfolio_features),
            'non_lagged_features': len(non_lagged_macro) + len(non_lagged_portfolio),
            'macro_extreme_outliers': total_macro_extremes,
            'macro_infinite_values': total_macro_infinites,
            'portfolio_infinite_values': total_portfolio_infinites,
            'macro_valid_targets': len(macro_targets) - len(invalid_macro_targets),
            'portfolio_valid_targets': len(portfolio_targets) - len(invalid_portfolio_targets),
            'macro_invalid_targets': len(invalid_macro_targets),
            'portfolio_invalid_targets': len(invalid_portfolio_targets)
        }
        
        return quality_results
    
    def generate_comprehensive_report(self):
        """Generate comprehensive diagnostic report"""
        print("\n" + "="*100)
        print("COMPREHENSIVE ML PIPELINE DIAGNOSTIC REPORT")
        print("="*100)
        print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Enhancement information
        print(f"\n🆕 ORACLE TIME SERIES ENHANCEMENT:")
        print("="*60)
        print(" Oracle time series features added to improve prediction accuracy:")
        print("   • oracle_window_lag1: Previous month's optimal window")
        print("   • oracle_window_3ma_lag1: 3-month moving average")
        print("   • oracle_window_change_lag1: Month-over-month change")
        print("   • oracle_window_volatility_6m_lag1: 6-month rolling volatility")
        print(f" New feature counts: Macro (20), Portfolio-Aware (26)")
        
        # Summary statistics
        total_issues = len(self.critical_issues) + len(self.warnings)
        critical_count = len(self.critical_issues)
        warning_count = len(self.warnings)
        
        print(f"\nISSUE SUMMARY:")
        print(f"{'='*50}")
        print(f"🚨 Critical Issues: {critical_count}")
        print(f"  Warnings: {warning_count}")
        print(f" Total Issues: {total_issues}")
        
        # Overall assessment
        if critical_count == 0 and warning_count == 0:
            overall_status = "🎉 PERFECT - READY FOR ML TRAINING"
            color = "green"
        elif critical_count == 0:
            overall_status = " GOOD - MINOR ISSUES TO REVIEW"
            color = "yellow"
        elif critical_count <= 3:
            overall_status = "  ISSUES - REQUIRES FIXES BEFORE TRAINING"
            color = "orange"
        else:
            overall_status = "🚨 CRITICAL - MAJOR PROBLEMS PREVENT TRAINING"
            color = "red"
        
        print(f"\nOVERALL ASSESSMENT: {overall_status}")
        
        # Detailed issue breakdown
        if self.critical_issues:
            print(f"\n🚨 CRITICAL ISSUES ({len(self.critical_issues)}):")
            print("="*60)
            for i, issue in enumerate(self.critical_issues, 1):
                print(f"{i:2d}. [{issue['category']}] {issue['message']}")
        
        if self.warnings:
            print(f"\n  WARNINGS ({len(self.warnings)}):")
            print("="*60)
            for i, issue in enumerate(self.warnings, 1):
                print(f"{i:2d}. [{issue['category']}] {issue['message']}")
        
        # Recommendations
        print(f"\nRECOMMENDATIONS:")
        print("="*50)
        
        if critical_count == 0 and warning_count == 0:
            print(" All validations passed - pipeline is ready for ML training")
            print(" No data quality issues detected")
            print(" All datasets properly aligned and complete")
        else:
            if any(issue['category'] == 'FILE_MISSING' for issue in self.critical_issues):
                print(" Fix missing files before proceeding")
            if any(issue['category'] == 'LOADING_ERROR' for issue in self.critical_issues):
                print(" Resolve data loading errors")
            if any(issue['category'] == 'DATE_ALIGNMENT' for issue in self.critical_issues):
                print(" Fix date alignment issues between datasets")
            if any(issue['category'] == 'FEATURE_ENGINEERING' for issue in self.critical_issues):
                print(" Review feature engineering pipeline")
            if any(issue['category'] == 'ML_DATA_QUALITY' for issue in self.critical_issues):
                print(" Clean data quality issues (missing values, infinite values)")
            if any(issue['category'] == 'EXPANDING_WINDOW' for issue in self.critical_issues):
                print(" Review expanding window validation setup")
            
            if warning_count > 0 and critical_count == 0:
                print(" Review warnings but training can proceed")
                print(" Monitor results for any performance impacts")
        
        # Dataset summary
        print(f"\nDATASET SUMMARY:")
        print("="*50)
        
        if self.macro_dataset is not None:
            total_features = len([col for col in self.macro_dataset.columns if col.endswith('_lag1')])
            oracle_features = len([col for col in self.macro_dataset.columns if col.startswith('oracle_window_')])
            macro_features = total_features - oracle_features
            
            print(f" Macro Dataset: {self.macro_dataset.shape}")
            print(f"   Date range: {self.macro_dataset.index.min()} to {self.macro_dataset.index.max()}")
            print(f"   Total features: {total_features} ({macro_features} macro + {oracle_features} oracle time series)")
        
        if self.portfolio_aware_dataset is not None:
            total_features = len([col for col in self.portfolio_aware_dataset.columns if col.endswith('_lag1')])
            oracle_features = len([col for col in self.portfolio_aware_dataset.columns if col.startswith('oracle_window_')])
            portfolio_features = len([col for col in self.portfolio_aware_dataset.columns if col.endswith('_percentile_lag1')])
            macro_features = total_features - oracle_features - portfolio_features
            
            print(f" Portfolio Dataset: {self.portfolio_aware_dataset.shape}")
            print(f"   Date range: {self.portfolio_aware_dataset.index.min()} to {self.portfolio_aware_dataset.index.max()}")
            print(f"   Portfolios: {len(self.portfolio_aware_dataset['portfolio'].unique()) if 'portfolio' in self.portfolio_aware_dataset.columns else 'Unknown'}")
            print(f"   Total features: {total_features} ({macro_features} macro + {portfolio_features} portfolio + {oracle_features} oracle time series)")
        
        if self.factors is not None:
            print(f" FF5 Factors: {self.factors.shape}")
            print(f"   Date range: {self.factors.index.min()} to {self.factors.index.max()}")
        
        if self.portfolios is not None:
            print(f" Portfolio Returns: {self.portfolios.shape}")
            print(f"   Date range: {self.portfolios.index.min()} to {self.portfolios.index.max()}")
        
        print(f"\nPIPELINE READINESS:")
        print("="*50)
        
        if critical_count == 0:
            print(" ML training pipeline can proceed")
            print(" Expanding window validation is feasible")
            print(" Data quality meets requirements")
        else:
            print(" ML training pipeline blocked by critical issues")
            print(" Fix critical issues before proceeding")
        
        print("\n" + "="*100)
        
        # Save detailed report
        report_path = Path('ml_pipeline_diagnostic_report.txt')
        with open(report_path, 'w') as f:
            f.write("ML PIPELINE COMPREHENSIVE DIAGNOSTIC REPORT\n")
            f.write("="*60 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write(f"OVERALL STATUS: {overall_status}\n")
            f.write(f"Critical Issues: {critical_count}\n")
            f.write(f"Warnings: {warning_count}\n\n")
            
            if self.critical_issues:
                f.write("CRITICAL ISSUES:\n")
                for issue in self.critical_issues:
                    f.write(f"- [{issue['category']}] {issue['message']}\n")
                f.write("\n")
            
            if self.warnings:
                f.write("WARNINGS:\n")
                for issue in self.warnings:
                    f.write(f"- [{issue['category']}] {issue['message']}\n")
                f.write("\n")
        
        print(f" Detailed report saved to: {report_path}")
        
        return critical_count == 0
    
    def run_full_diagnostics(self) -> bool:
        """Run complete diagnostic suite"""
        print("Starting comprehensive ML pipeline diagnostics...")
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Run all validation steps
        self.validation_results['files'] = self.validate_file_existence()
        self.validation_results['loading'] = self.load_and_validate_datasets()
        
        if all(result.get('loaded', False) for result in self.validation_results['loading'].values() 
               if isinstance(result, dict)):
            
            self.validation_results['dates'] = self.validate_date_alignment()
            self.validation_results['portfolios'] = self.validate_portfolio_consistency()
            self.validation_results['features'] = self.validate_feature_engineering()
            self.validation_results['expanding'] = self.validate_expanding_window_feasibility()
            self.validation_results['oracle'] = self.validate_oracle_data_integrity()
            self.validation_results['quality'] = self.validate_data_quality_for_ml()
        
        # Generate comprehensive report
        pipeline_ready = self.generate_comprehensive_report()
        
        return pipeline_ready

def main():
    """Main execution function"""
    diagnostics = MLPipelineDiagnostics()
    pipeline_ready = diagnostics.run_full_diagnostics()
    
    if pipeline_ready:
        print("\n🎉 SUCCESS: ML Pipeline is ready for training!")
        return True
    else:
        print("\n FAILURE: ML Pipeline has critical issues that must be resolved!")
        return False

if __name__ == "__main__":
    success = main()
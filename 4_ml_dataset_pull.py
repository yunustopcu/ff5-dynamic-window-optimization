#!/usr/bin/env python3
"""
ml feature data collection for ff5 dynamic window prediction
collects macro features and portfolio characteristics for dual-model framework
"""

import pandas as pd
import numpy as np
import wrds
import pandas_datareader.data as web
from pathlib import Path
from datetime import datetime
import logging
import sys
import warnings
from pandas.tseries.offsets import MonthEnd
from typing import Dict, Optional, Tuple, List
from tqdm.auto import tqdm
import time

warnings.filterwarnings('ignore')

START_DATE = '1970-01-01'
END_DATE = '2023-12-31'
ANALYSIS_START = '1973-07-01'
OUTPUT_DIR = Path('ml_data')
OUTPUT_DIR.mkdir(exist_ok=True)


LOOKBACK_RESULTS_1M = Path('look_back_analysis_1month')
FF5_DATA = Path('ff5_data')
VALIDATION_DATA = Path('ff5_validation')

class FeatureTracker:
    """track feature collection status and fallbacks used"""
    def __init__(self):
        self.features = {}
        
    def add_feature(self, name: str, observations: int, expected_obs: int, 
                   fallback_used: bool = False, fallback_description: str = ""):
        self.features[name] = {
            'observations': observations,
            'expected_observations': expected_obs,
            'coverage_pct': (observations / expected_obs * 100) if expected_obs > 0 else 0,
            'full_coverage': observations == expected_obs,
            'fallback_used': fallback_used,
            'fallback_description': fallback_description
        }
    
    def print_summary(self):
        print("\n" + "="*110)
        print("feature collection summary")
        print("="*110)
        print(f"{'Feature':<35} {'Obs':<6} {'Expected':<8} {'Coverage':<12} {'Full':<6} {'Fallback Used'}")
        print("-"*110)
        
        for feature, info in self.features.items():
            fallback_status = "YES" if info['fallback_used'] else "NO"
            full_status = "YES" if info['full_coverage'] else "NO"
            coverage_str = f"{info['coverage_pct']:.1f}%"
            
            print(f"{feature:<35} {info['observations']:<6} {info['expected_observations']:<8} "
                  f"{coverage_str:<12} {full_status:<6} {fallback_status}")
            
            if info['fallback_used']:
                print(f"{'  → ' + info['fallback_description']:<110}")
        
        print("="*110)

class MLFeatureCollector:
    def __init__(self):
        self.wrds_conn = None
        self.ml_features = None
        self.target_variables = None
        self.final_dataset = None
        self.feature_tracker = FeatureTracker()
        self.expected_observations = 0
        self.setup_logging()
        
    def setup_logging(self):
        """setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(OUTPUT_DIR / 'ml_feature_collection.log'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def connect_wrds(self) -> None:
        """establish wrds connection"""
        self.logger.info("Connecting to WRDS...")
        try:
            self.wrds_conn = wrds.Connection()
        except Exception:
            username = input("WRDS Username: ")
            self.wrds_conn = wrds.Connection(wrds_username=username)
        self.logger.info("Connected to WRDS successfully")
        
    def calculate_expected_observations(self):
        """calculate expected number of monthly observations"""
        start = pd.to_datetime(START_DATE)
        end = pd.to_datetime(END_DATE)
        date_range = pd.date_range(start, end, freq='M')

        date_range = date_range + pd.offsets.MonthEnd(0)
        self.expected_observations = len(date_range)
        self.logger.info(f"Expected observations: {self.expected_observations} months ({start.strftime('%Y-%m')} to {end.strftime('%Y-%m')})")
        
    def load_target_variables(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """load oracle optimal windows as target variables for both models"""
        self.logger.info("Loading target variables from oracle analysis...")
        
        # Load overall oracle for macro model (one window per month)
        overall_oracle = pd.read_csv(LOOKBACK_RESULTS_1M / 'optimal_windows_overall.csv')
        overall_oracle['date'] = pd.to_datetime(overall_oracle['date'])
        overall_oracle = overall_oracle.set_index('date')['optimal_window'].rename('optimal_window')
        
        # Load portfolio-specific oracle for portfolio-aware model
        portfolio_oracle = pd.read_csv(LOOKBACK_RESULTS_1M / 'oracle_results_portfolio_specific.csv')
        portfolio_oracle['date'] = pd.to_datetime(portfolio_oracle['date'])
        
        self.logger.info(f"Loaded overall oracle: {len(overall_oracle)} observations")
        self.logger.info(f"Loaded portfolio oracle: {len(portfolio_oracle)} observations")
        
        return overall_oracle.to_frame(), portfolio_oracle
    
    def create_oracle_time_series_features(self, oracle_data: pd.DataFrame, 
                                         is_portfolio_specific: bool = False) -> pd.DataFrame:
        """Create time series features from oracle optimal windows"""
        self.logger.info("Creating oracle time series features...")
        
        if is_portfolio_specific:
            # For portfolio-specific data, calculate features per portfolio
            portfolio_features = []
            
            for portfolio in oracle_data['portfolio'].unique():
                portfolio_data = oracle_data[oracle_data['portfolio'] == portfolio].copy()
                portfolio_data = portfolio_data.set_index('date')['optimal_window'].sort_index()
                
                # Calculate time series features
                features_df = pd.DataFrame(index=portfolio_data.index)
                
                # 1. Previous month's oracle window (lag1)
                features_df['oracle_window_lag1'] = portfolio_data.shift(1)
                
                # 2. Previous 3-month moving average
                features_df['oracle_window_3ma_lag1'] = portfolio_data.rolling(window=3, min_periods=2).mean().shift(1)
                
                # 3. Oracle window change (momentum)
                features_df['oracle_window_change_lag1'] = portfolio_data.diff().shift(1)
                
                # 4. Oracle window volatility (6-month rolling std)
                features_df['oracle_window_volatility_6m_lag1'] = portfolio_data.rolling(window=6, min_periods=3).std().shift(1)
                
                # Add portfolio identifier and date
                features_df['portfolio'] = portfolio
                features_df['date'] = features_df.index
                features_df = features_df.reset_index(drop=True)
                
                portfolio_features.append(features_df)
            
            # Combine all portfolios
            combined_features = pd.concat(portfolio_features, ignore_index=True)
            self.logger.info(f"Created portfolio-specific oracle features: {len(combined_features)} observations")
            
        else:
            # For overall data, calculate features for single time series
            oracle_series = oracle_data['optimal_window'].sort_index()
            features_df = pd.DataFrame(index=oracle_series.index)
            
            # 1. Previous month's oracle window (lag1)  
            features_df['oracle_window_lag1'] = oracle_series.shift(1)
            
            # 2. Previous 3-month moving average
            features_df['oracle_window_3ma_lag1'] = oracle_series.rolling(window=3, min_periods=2).mean().shift(1)
            
            # 3. Oracle window change (momentum)
            features_df['oracle_window_change_lag1'] = oracle_series.diff().shift(1)
            
            # 4. Oracle window volatility (6-month rolling std)
            features_df['oracle_window_volatility_6m_lag1'] = oracle_series.rolling(window=6, min_periods=3).std().shift(1)
            
            combined_features = features_df
            self.logger.info(f"Created overall oracle features: {len(combined_features)} observations")
        
        return combined_features
        
    def get_comprehensive_vix_data(self) -> pd.DataFrame:
        """Get VIX data using single consistent methodology"""
        self.logger.info("Collecting VIX data with consistent methodology...")
        
        fallback_used = False
        fallback_description = ""
        
        # Strategy 1: Try actual VIX for full period first
        try:
            self.logger.info("  Attempting actual VIX from FRED for full period...")
            actual_vix = web.DataReader('VIXCLS', 'fred', START_DATE, END_DATE)
            actual_vix = actual_vix.iloc[:, 0]
            actual_vix.index = actual_vix.index + MonthEnd(0)
            actual_vix = actual_vix.groupby(actual_vix.index).last()
            
            # Check coverage - if we have >90% coverage, use actual VIX only
            coverage_pct = len(actual_vix) / self.expected_observations
            if coverage_pct >= 0.9:
                # Restrict analysis period to VIX availability
                self.logger.info(f"  Using actual VIX only (coverage: {coverage_pct:.1%})")
                self.logger.info(f"  Analysis period will be restricted to: {actual_vix.index.min()} - {actual_vix.index.max()}")
                
                self.feature_tracker.add_feature(
                    'VIX', len(actual_vix), len(actual_vix),  # Expected = actual for restricted period
                    False, ""
                )
                
                return actual_vix.to_frame('VIX')
            else:
                self.logger.info(f"  Actual VIX coverage too low ({coverage_pct:.1%}), using consistent proxy")
                
        except Exception as e:
            self.logger.warning(f"  Actual VIX failed: {e}")
        
        # Strategy 2: Use consistent realized volatility proxy for entire period
        try:
            self.logger.info("  Using realized volatility proxy for entire period...")
            
            # Get daily market data for full period
            daily_query = f"""
                SELECT date, vwretd as daily_return
                FROM crsp.dsi
                WHERE date >= '{START_DATE}' 
                    AND date <= '{END_DATE}'
                    AND vwretd IS NOT NULL
                ORDER BY date
            """
            
            daily_market = self.wrds_conn.raw_sql(daily_query, date_cols=['date'])
            
            if len(daily_market) > 0:
                daily_market = daily_market.set_index('date')
                daily_market.index = pd.to_datetime(daily_market.index)
                
                # Calculate monthly realized volatility (annualized) 
                monthly_vol = daily_market['daily_return'].groupby(pd.Grouper(freq='M')).apply(
                    lambda x: x.std() * np.sqrt(252) * 100 if len(x) > 15 else np.nan
                )
                
                # Apply consistent scaling factor based on empirical VIX vs realized vol relationship
                # Historical VIX averages ~20, realized vol averages ~16, so 1.25x scaling
                vix_scaling_factor = 1.25
                monthly_vol = monthly_vol * vix_scaling_factor
                
                # Align to month-end and ensure full coverage
                monthly_vol.index = monthly_vol.index + MonthEnd(0)
                
                # Create full expected date range and reindex to ensure complete coverage
                full_date_range = pd.date_range(START_DATE, END_DATE, freq='M') + MonthEnd(0)
                monthly_vol = monthly_vol.reindex(full_date_range)
                
                # Fill any missing values with interpolation
                missing_before = monthly_vol.isna().sum()
                if missing_before > 0:
                    self.logger.info(f"    Filling {missing_before} missing months with interpolation...")
                    monthly_vol = monthly_vol.interpolate(method='linear')
                    monthly_vol = monthly_vol.fillna(method='bfill').fillna(method='ffill')
                
                # Final cleanup - remove any remaining NaN values
                monthly_vol = monthly_vol.dropna()
                
                fallback_used = True
                fallback_description = "Consistent realized volatility proxy for entire period (CRSP daily returns, annualized)"
                
                self.feature_tracker.add_feature(
                    'VIX', len(monthly_vol), self.expected_observations,
                    fallback_used, fallback_description
                )
                
                self.logger.info(f"  Realized volatility proxy: {len(monthly_vol)} observations")
                return monthly_vol.to_frame('VIX')
            else:
                raise ValueError("No daily market data available for volatility calculation")
                
        except Exception as e:
            self.logger.error(f"  Realized volatility proxy failed: {e}")
            
        # Strategy 3: Use FF5 market factor volatility as final fallback
        try:
            self.logger.info("  Using FF5 market factor volatility as final fallback...")
            
            factors = pd.read_csv(FF5_DATA / 'ff5_factors.csv')
            factors['Date'] = pd.to_datetime(factors['Date'])
            factors = factors.set_index('Date')
            
            # Calculate rolling volatility of Mkt-RF factor
            market_vol = factors['Mkt-RF'].rolling(window=22, min_periods=15).std() * np.sqrt(12)
            market_vol.index = market_vol.index + MonthEnd(0)
            market_vol = market_vol.dropna()
            
            fallback_used = True
            fallback_description = "FF5 market factor rolling volatility (22-day window, annualized)"
            
            self.feature_tracker.add_feature(
                'VIX', len(market_vol), self.expected_observations,
                fallback_used, fallback_description
            )
            
            self.logger.info(f"  FF5 volatility proxy: {len(market_vol)} observations")
            return market_vol.to_frame('VIX')
            
        except Exception as e:
            self.logger.error(f"  All VIX methodologies failed: {e}")
            return pd.DataFrame()
    
    def get_comprehensive_treasury_data(self) -> pd.DataFrame:
        """Get Treasury data using consistent single methodologies"""
        self.logger.info("Collecting Treasury data with consistent methodologies...")
        
        treasury_data = {}
        
        # Core Treasury series
        treasury_series = {
            'GS10': '10Y Treasury',
            'TB3MS': '3M Treasury',
            'FEDFUNDS': 'Federal Funds Rate'  # For 2Y proxy if needed
        }
        
        # First, collect the core series
        for fred_code, description in treasury_series.items():
            try:
                self.logger.info(f"  Fetching {fred_code} ({description})...")
                data = web.DataReader(fred_code, 'fred', START_DATE, END_DATE)
                
                if len(data) > 0:
                    data = data.iloc[:, 0]
                    data.index = pd.to_datetime(data.index) + MonthEnd(0)
                    data = data.groupby(data.index).last()
                    
                    # Ensure full coverage
                    full_range = pd.date_range(START_DATE, END_DATE, freq='M') + MonthEnd(0)
                    data = data.reindex(full_range)
                    
                    # Fill gaps if any
                    missing_before = data.isna().sum()
                    if missing_before > 0:
                        data = data.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
                        self.logger.info(f"    {fred_code}: Filled {missing_before} gaps")
                    
                    treasury_data[fred_code] = data
                    
                    self.logger.info(f"    {fred_code}: {len(data.dropna())} observations")
                    
            except Exception as e:
                self.logger.warning(f"    {fred_code}: Failed - {e}")
        
        # Special handling for 2Y Treasury with single consistent methodology
        gs2_final = None
        gs2_fallback_used = False
        gs2_fallback_description = ""
        
        # Strategy 1: Try direct GS2 and check coverage
        try:
            self.logger.info("  Evaluating direct GS2 coverage...")
            direct_gs2 = web.DataReader('GS2', 'fred', START_DATE, END_DATE)
            direct_gs2 = direct_gs2.iloc[:, 0]
            direct_gs2.index = direct_gs2.index + MonthEnd(0)
            direct_gs2 = direct_gs2.groupby(direct_gs2.index).last()
            
            coverage_pct = len(direct_gs2.dropna()) / self.expected_observations
            self.logger.info(f"  Direct GS2 coverage: {coverage_pct:.1%}")
            
            if coverage_pct >= 0.95:  # Require 95% coverage for direct use
                gs2_final = direct_gs2
                self.logger.info("  Using direct GS2 (excellent coverage)")
            else:
                self.logger.info(f"  Direct GS2 coverage insufficient ({coverage_pct:.1%}), using consistent proxy")
                
        except Exception as e:
            self.logger.warning(f"  Direct GS2 evaluation failed: {e}")
        
        # Strategy 2: Use consistent Fed Funds + spread methodology for entire period
        if gs2_final is None and 'FEDFUNDS' in treasury_data:
            self.logger.info("  Using consistent Fed Funds + spread proxy for entire period...")
            
            fed_funds = treasury_data['FEDFUNDS']
            
            # Historical average spread: 2Y Treasury ≈ Fed Funds + 50bp
            # This is based on long-term empirical relationship
            consistent_spread = 0.50
            gs2_proxy = fed_funds + consistent_spread
            
            # Ensure full coverage by reindexing to expected date range
            full_range = pd.date_range(START_DATE, END_DATE, freq='M') + MonthEnd(0)
            gs2_proxy = gs2_proxy.reindex(full_range)
            
            missing_before = gs2_proxy.isna().sum()
            if missing_before > 0:
                gs2_proxy = gs2_proxy.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
                self.logger.info(f"    Filled {missing_before} gaps in Fed Funds data")
            
            gs2_final = gs2_proxy
            gs2_fallback_used = True
            gs2_fallback_description = "Consistent Fed Funds + 50bp spread for entire period"
            
            self.logger.info(f"  Fed Funds + spread proxy: {len(gs2_final.dropna())} observations")
        
        # Strategy 3: Use 3M Treasury + term premium as final fallback
        if gs2_final is None and 'TB3MS' in treasury_data:
            self.logger.info("  Using consistent 3M Treasury + term premium for entire period...")
            
            tb3ms = treasury_data['TB3MS']
            
            # Consistent term premium: 2Y ≈ 3M + 30bp
            consistent_term_premium = 0.30
            gs2_proxy = tb3ms + consistent_term_premium
            
            # Ensure full coverage
            full_range = pd.date_range(START_DATE, END_DATE, freq='M') + MonthEnd(0)
            gs2_proxy = gs2_proxy.reindex(full_range)
            
            missing_before = gs2_proxy.isna().sum()
            if missing_before > 0:
                gs2_proxy = gs2_proxy.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
            
            gs2_final = gs2_proxy
            gs2_fallback_used = True
            gs2_fallback_description = "Consistent 3M Treasury + 30bp term premium for entire period"
            
            self.logger.info(f"  3M Treasury + premium proxy: {len(gs2_final.dropna())} observations")
        
        # Add GS2 to treasury_data
        if gs2_final is not None:
            treasury_data['GS2'] = gs2_final
        
        # Track all treasury features
        for series, data in treasury_data.items():
            is_gs2 = (series == 'GS2')
            # Clean up column names for tracking
            clean_name = series.lower().replace('gs', 'treasury_').replace('tb3ms', 'treasury_3m').replace('fedfunds', 'fed_funds_rate')
            if clean_name.startswith('treasury_'):
                clean_name = clean_name
            elif clean_name == 'fed_funds_rate':
                clean_name = 'fed_funds_rate'
            else:
                clean_name = f'treasury_{clean_name}'
                
            self.feature_tracker.add_feature(
                clean_name, len(data.dropna()), self.expected_observations,
                gs2_fallback_used if is_gs2 else False,
                gs2_fallback_description if is_gs2 else ""
            )
        
        # Convert to DataFrame
        treasury_df = pd.DataFrame(treasury_data)
        self.logger.info(f"Treasury data collection complete: {len(treasury_df)} months, {len(treasury_df.columns)} series")
        
        return treasury_df
    
    def get_fred_data(self) -> pd.DataFrame:
        """Collect remaining FRED macroeconomic data"""
        self.logger.info("Collecting remaining FRED macroeconomic data...")
        
        # Define remaining FRED series (excluding Treasury, VIX, and Fed Funds which are handled elsewhere)
        fred_series = {
            'USREC': 'NBER_recession',           # NBER Recession Indicator
            'CFNAI': 'CFNAI',                   # Chicago Fed National Activity Index
            'UNRATE': 'unemployment_rate',       # Unemployment Rate
            'BAA': 'baa_yield',                 # Baa Corporate Bond Yield
            'AAA': 'aaa_yield',                 # Aaa Corporate Bond Yield
        }
        
        fred_data = {}
        
        for fred_code, col_name in fred_series.items():
            try:
                self.logger.info(f"  Fetching {fred_code}...")
                
                data = web.DataReader(fred_code, 'fred', START_DATE, END_DATE)
                
                if len(data) > 0:
                    data = data.iloc[:, 0]
                    data.index = pd.to_datetime(data.index) + MonthEnd(0)
                    data = data.groupby(data.index).last()
                    
                    # Ensure full coverage for the expected period
                    full_range = pd.date_range(START_DATE, END_DATE, freq='M') + MonthEnd(0)
                    data = data.reindex(full_range)
                    
                    # Fill any gaps with interpolation
                    missing_before = data.isna().sum()
                    if missing_before > 0:
                        data = data.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
                        self.logger.info(f"    {fred_code}: Filled {missing_before} gaps")
                    
                    fred_data[col_name] = data
                    
                    # Track feature
                    self.feature_tracker.add_feature(
                        col_name, len(data.dropna()), self.expected_observations,
                        False, ""
                    )
                    
                    self.logger.info(f"    {fred_code}: {len(data.dropna())} observations")
                    
            except Exception as e:
                self.logger.error(f"    {fred_code}: Error fetching data - {e}")
                
                # Handle critical series with fallbacks
                if fred_code == 'USREC':
                    # Create NBER recession indicator from known periods
                    recession_periods = [
                        ('1970-01-01', '1970-11-01'),
                        ('1973-11-01', '1975-03-01'),
                        ('1980-01-01', '1980-07-01'),
                        ('1981-07-01', '1982-11-01'),
                        ('1990-07-01', '1991-03-01'),
                        ('2001-03-01', '2001-11-01'),
                        ('2007-12-01', '2009-06-01')
                    ]
                    
                    # Use exact expected date range
                    date_range = pd.date_range(START_DATE, END_DATE, freq='M') + MonthEnd(0)
                    recession_indicator = pd.Series(0, index=date_range)
                    
                    for start_date, end_date in recession_periods:
                        mask = (recession_indicator.index >= pd.to_datetime(start_date)) & \
                               (recession_indicator.index <= pd.to_datetime(end_date))
                        recession_indicator.loc[mask] = 1
                    
                    fred_data[col_name] = recession_indicator
                    
                    self.feature_tracker.add_feature(
                        col_name, len(recession_indicator), self.expected_observations,
                        True, "Created from known NBER recession periods"
                    )
                    
                    self.logger.info(f"    {fred_code}: Created from recession periods - {len(recession_indicator)} observations")
        
        fred_df = pd.DataFrame(fred_data)
        self.logger.info(f"FRED data collection complete: {len(fred_df)} months, {len(fred_df.columns)} series")
        
        return fred_df
        
    def get_market_data(self) -> pd.DataFrame:
        """Get market data from CRSP"""
        self.logger.info("Collecting market data from CRSP...")
        
        try:
            query = f"""
                SELECT date, vwretd as market_return
                FROM crsp.dsi
                WHERE date >= '{START_DATE}' 
                    AND date <= '{END_DATE}'
                    AND vwretd IS NOT NULL
                ORDER BY date
            """
            
            market_data = self.wrds_conn.raw_sql(query, date_cols=['date'])
            
            if len(market_data) > 0:
                market_data = market_data.set_index('date')
                market_data.index = pd.to_datetime(market_data.index) + MonthEnd(0)
                monthly_market = market_data.groupby(market_data.index).apply(
                    lambda x: (1 + x['market_return']).prod() - 1
                )
                
                # Ensure full expected coverage
                full_range = pd.date_range(START_DATE, END_DATE, freq='M') + MonthEnd(0)
                monthly_market = monthly_market.reindex(full_range)
                
                # Fill any gaps
                missing_before = monthly_market.isna().sum()
                if missing_before > 0:
                    self.logger.info(f"    Filling {missing_before} missing market return observations...")
                    monthly_market = monthly_market.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
                
                self.feature_tracker.add_feature(
                    'market_return', len(monthly_market.dropna()), self.expected_observations,
                    False, ""
                )
                
                self.logger.info(f"CRSP market data: {len(monthly_market.dropna())} monthly observations")
                return monthly_market.to_frame('market_return')
            else:
                raise ValueError("No CRSP data returned")
                
        except Exception as e:
            self.logger.warning(f"Error fetching CRSP market data: {e}")
            
            # Fallback to FF5 factors
            try:
                self.logger.info("Using existing FF5 market factor as fallback...")
                factors = pd.read_csv(FF5_DATA / 'ff5_factors.csv')
                factors['Date'] = pd.to_datetime(factors['Date'])
                factors = factors.set_index('Date')
                
                market_return = (factors['Mkt-RF'] + factors['RF']) / 100
                market_return.index = market_return.index + MonthEnd(0)
                
                self.feature_tracker.add_feature(
                    'market_return', len(market_return), self.expected_observations,
                    True, "Calculated from FF5 Mkt-RF + RF factors"
                )
                
                self.logger.info(f"FF5 market fallback: {len(market_return)} observations")
                return market_return.to_frame('market_return')
                
            except Exception as e2:
                self.logger.error(f"All market data sources failed: {e2}")
                return pd.DataFrame()
    
    def load_existing_ff5_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load existing FF5 factors and portfolio returns"""
        self.logger.info("Loading existing FF5 factors and portfolio returns...")
        
        # Load FF5 factors
        factors = pd.read_csv(FF5_DATA / 'ff5_factors.csv')
        factors['Date'] = pd.to_datetime(factors['Date'])
        factors = factors.set_index('Date')
        
        ff5_start = factors.index.min()
        ff5_end = factors.index.max()
        ff5_expected = len(pd.date_range(ff5_start, ff5_end, freq='M'))
        
        for factor in ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']:
            if factor in factors.columns:
                self.feature_tracker.add_feature(
                    f'ff5_{factor.lower().replace("-", "_")}', len(factors), ff5_expected,
                    False, f"Covers {ff5_start.strftime('%Y-%m')} to {ff5_end.strftime('%Y-%m')}"
                )
        
        # Load all portfolio returns
        portfolio_files = {
            'size_bm': 'size_bm_returns.csv',
            'size_op': 'size_op_returns.csv',
            'size_inv': 'size_inv_returns.csv',
            'size_bm_op': 'size_bm_op_returns.csv',
            'size_bm_inv': 'size_bm_inv_returns.csv',
            'size_op_inv': 'size_op_inv_returns.csv'
        }
        
        portfolio_returns = []
        for portfolio_type, filename in portfolio_files.items():
            filepath = VALIDATION_DATA / filename
            if filepath.exists():
                self.logger.info(f"  Loading {filename}...")
                df = pd.read_csv(filepath)
                df['portfolio_type'] = portfolio_type
                df['date'] = pd.to_datetime(df['date'])
                portfolio_returns.append(df)
        
        if portfolio_returns:
            portfolio_data = pd.concat(portfolio_returns, ignore_index=True)
            portfolio_data = portfolio_data.set_index('date')
        else:
            portfolio_data = pd.DataFrame()
            
        self.logger.info(f"FF5 factors: {len(factors)} months")
        self.logger.info(f"Portfolio returns: {len(portfolio_data)} observations")
        
        return factors, portfolio_data
        
    def get_compustat_valuation_data(self) -> pd.DataFrame:
        """Get P/E ratio data from Compustat"""
        self.logger.info("Collecting Compustat valuation data...")
        
        try:
            query = f"""
                SELECT datadate, gvkey, prccq, epspiq
                FROM comp.fundq
                WHERE indfmt = 'INDL'
                    AND datafmt = 'STD'
                    AND popsrc = 'D'
                    AND consol = 'C'
                    AND datadate >= '{START_DATE}'
                    AND datadate <= '{END_DATE}'
                    AND prccq IS NOT NULL
                    AND epspiq IS NOT NULL
                    AND epspiq > 0
            """
            
            pe_data = self.wrds_conn.raw_sql(query, date_cols=['datadate'])
            
            if len(pe_data) > 0:
                pe_data['pe_ratio'] = pe_data['prccq'] / pe_data['epspiq']
                pe_data = pe_data[(pe_data['pe_ratio'] > 0) & (pe_data['pe_ratio'] < 100)]
                
                pe_data['date'] = pd.to_datetime(pe_data['datadate']) + MonthEnd(0)
                monthly_pe_dispersion = pe_data.groupby('date')['pe_ratio'].std()
                
                # Ensure full coverage
                full_range = pd.date_range(START_DATE, END_DATE, freq='M') + MonthEnd(0)
                monthly_pe_dispersion = monthly_pe_dispersion.reindex(full_range)
                
                # Fill gaps with interpolation
                missing_before = monthly_pe_dispersion.isna().sum()
                if missing_before > 0:
                    monthly_pe_dispersion = monthly_pe_dispersion.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
                    self.logger.info(f"    Filled {missing_before} gaps in P/E dispersion")
                
                self.feature_tracker.add_feature(
                    'pe_dispersion', len(monthly_pe_dispersion.dropna()), self.expected_observations,
                    False, ""
                )
                
                self.logger.info(f"P/E dispersion data: {len(monthly_pe_dispersion.dropna())} monthly observations")
                return monthly_pe_dispersion.to_frame('pe_dispersion')
            else:
                self.logger.warning("No Compustat P/E data found")
                return pd.DataFrame()
                
        except Exception as e:
            self.logger.warning(f"Error fetching Compustat data: {e}")
            return pd.DataFrame()
    
    def load_annual_characteristics_from_crsp_compustat(self) -> pd.DataFrame:
        """Load annual characteristics data that was created in create_dataset.py"""
        self.logger.info("Loading annual characteristics from CRSP-Compustat merge...")
                
        try:
            # Try to recreate the merged characteristics data
            if self.wrds_conn is None:
                raise ValueError("WRDS connection needed for annual characteristics")
            
            # Get the same query as in create_dataset.py
            comp_query = f"""
                SELECT gvkey, datadate, fyear, fyr,
                       at, ceq, txdb, itcb, pstkrv, pstkl, pstk,
                       revt, cogs, xsga, xint
                FROM comp.funda
                WHERE indfmt = 'INDL'
                    AND datafmt = 'STD'
                    AND popsrc = 'D'
                    AND consol = 'C'
                    AND datadate >= '1962-01-01'
                    AND datadate <= '{END_DATE}'
            """
            
            comp = self.wrds_conn.raw_sql(comp_query, date_cols=['datadate'])
            
            # Convert to numeric
            numeric_cols = ['at', 'ceq', 'txdb', 'itcb', 'pstkrv', 'pstkl', 'pstk',
                           'revt', 'cogs', 'xsga', 'xint']
            for col in numeric_cols:
                comp[col] = pd.to_numeric(comp[col], errors='coerce')
            
            # Calculate book equity following FF methodology
            comp['be'] = comp['ceq'].fillna(0)
            comp['be'] = comp['be'] + comp['txdb'].fillna(0)
            comp['be'] = comp['be'] + comp['itcb'].fillna(0)
            
            # Subtract preferred stock
            ps = comp['pstkrv'].fillna(comp['pstkl'].fillna(comp['pstk'].fillna(0)))
            comp['be'] = comp['be'] - ps
            comp['be'] = comp['be'].where(comp['be'] > 0)
            
            # Calculate OP
            comp['op_numerator'] = (comp['revt'].fillna(0) - 
                                   comp['cogs'].fillna(0) - 
                                   comp['xsga'].fillna(0) - 
                                   comp['xint'].fillna(0))
            comp['op'] = comp['op_numerator'] / comp['be']
            comp['op'] = comp['op'].where(np.isfinite(comp['op']))
            
            # Calculate investment
            comp = comp.sort_values(['gvkey', 'datadate'])
            comp['at_lag'] = comp.groupby('gvkey')['at'].shift(1)
            comp['inv'] = (comp['at'] - comp['at_lag']) / comp['at_lag']
            comp['inv'] = comp['inv'].where(
                (comp['at_lag'] > 0) & np.isfinite(comp['inv'])
            )
            
            # Get CCM link
            ccm_query = """
                SELECT gvkey, lpermno as permno, linkdt, linkenddt
                FROM crsp.ccmxpf_linktable
                WHERE linktype IN ('LU', 'LC', 'LD', 'LN', 'LS', 'LX')
                    AND linkprim IN ('P', 'C')
            """
            
            ccm = self.wrds_conn.raw_sql(ccm_query, date_cols=['linkdt', 'linkenddt'])
            ccm['permno'] = pd.to_numeric(ccm['permno'], errors='coerce')
            ccm['linkenddt'] = ccm['linkenddt'].fillna(pd.to_datetime('2099-12-31'))
            
            # Merge Compustat with link
            comp_merged = pd.merge(comp, ccm, on='gvkey', how='inner')
            
            # Keep valid link periods
            comp_merged = comp_merged[
                (comp_merged['datadate'] >= comp_merged['linkdt']) & 
                (comp_merged['datadate'] <= comp_merged['linkenddt'])
            ].copy()
            
            # Create formation dates (June of following year)
            comp_merged['formation_date'] = pd.to_datetime(
                (comp_merged['datadate'].dt.year + 1).astype(str) + '-06-30'
            )
            comp_merged['formation_date'] = comp_merged['formation_date'] + MonthEnd(0)
            
            # Get December market caps for B/M calculation
            stock_universe = pd.read_csv(FF5_DATA / 'stock_universe.csv')
            stock_universe['jdate'] = pd.to_datetime(stock_universe['jdate'])
            
            # Get December market caps
            dec_me = stock_universe[stock_universe['jdate'].dt.month == 12].copy()
            dec_me['year'] = dec_me['jdate'].dt.year
            dec_me = dec_me[['permno', 'year', 'me']].rename(columns={'me': 'me_dec'})
            
            # Merge to get previous year December ME
            comp_merged['year'] = comp_merged['formation_date'].dt.year - 1
            comp_merged = pd.merge(
                comp_merged,
                dec_me,
                on=['permno', 'year'],
                how='inner'
            )
            
            # Calculate B/M
            comp_merged['bm'] = comp_merged['be'] / comp_merged['me_dec']
            comp_merged = comp_merged[comp_merged['bm'] > 0].copy()
            
            # Keep only needed columns
            characteristics = comp_merged[[
                'permno', 'formation_date', 'be', 'op', 'inv', 'bm'
            ]].copy()
            
            self.logger.info(f"Loaded annual characteristics: {len(characteristics)} firm-year observations")
            return characteristics
            
        except Exception as e:
            self.logger.error(f"Error loading annual characteristics: {e}")
            return pd.DataFrame()
    
    def create_market_relative_characteristics(self) -> pd.DataFrame:
        """Create REAL market-relative portfolio characteristics using actual data"""
        self.logger.info("Creating REAL market-relative portfolio characteristics...")
        
        # Load stock universe for monthly data
        stock_universe = pd.read_csv(FF5_DATA / 'stock_universe.csv')
        stock_universe['jdate'] = pd.to_datetime(stock_universe['jdate'])
        
        # Load annual characteristics
        annual_chars = self.load_annual_characteristics_from_crsp_compustat()
        
        if annual_chars.empty:
            self.logger.error("Cannot create portfolio characteristics without annual data")
            return pd.DataFrame()
        
        # Load portfolio assignments
        portfolio_files = {
            'size_bm': '1_size_bm_portfolios.csv',
            'size_op': '2_size_op_portfolios.csv',
            'size_inv': '3_size_inv_portfolios.csv',
            'size_bm_op': '4_size_bm_op_portfolios.csv',
            'size_bm_inv': '5_size_bm_inv_portfolios.csv',
            'size_op_inv': '6_size_op_inv_portfolios.csv'
        }
        
        all_assignments = []
        for ptype, filename in portfolio_files.items():
            df = pd.read_csv(FF5_DATA / filename)
            df['date'] = pd.to_datetime(df['date'])
            df['portfolio_type'] = ptype
            all_assignments.append(df)
        
        all_assignments = pd.concat(all_assignments, ignore_index=True)
        
        self.logger.info("Calculating monthly market percentiles and portfolio characteristics...")
        
        portfolio_characteristics = []
        
        # Process each month
        unique_dates = sorted(all_assignments['date'].unique())
        
        for i, date in enumerate(tqdm(unique_dates, desc="Processing months")):
            # Get universe stocks for this month
            month_stocks = stock_universe[stock_universe['jdate'] == date].copy()
            
            if len(month_stocks) == 0:
                continue
            
            # Calculate 12-month momentum for each stock
            start_momentum = date - pd.DateOffset(months=12)
            momentum_data = stock_universe[
                (stock_universe['jdate'] >= start_momentum) & 
                (stock_universe['jdate'] < date)
            ].copy()
            
            if len(momentum_data) > 0:
                # Calculate 12-month return for each stock
                momentum_returns = momentum_data.groupby('permno')['ret_adj'].apply(
                    lambda x: (1 + x).prod() - 1 if len(x) >= 6 else np.nan
                ).reset_index()
                momentum_returns.columns = ['permno', 'momentum_12m']
                
                month_stocks = pd.merge(month_stocks, momentum_returns, on='permno', how='left')
            else:
                month_stocks['momentum_12m'] = np.nan
            
            # Calculate 12-month volatility for each stock
            if len(momentum_data) > 0:
                volatility_data = momentum_data.groupby('permno')['ret_adj'].apply(
                    lambda x: x.std() * np.sqrt(12) if len(x) >= 6 else np.nan
                ).reset_index()
                volatility_data.columns = ['permno', 'volatility_12m']
                
                month_stocks = pd.merge(month_stocks, volatility_data, on='permno', how='left')
            else:
                month_stocks['volatility_12m'] = np.nan
            
            # Get annual characteristics for this formation period
            # Annual characteristics are assigned in June and held for 12 months
            formation_date = None
            if date.month >= 7:  # July to December use current year June
                formation_date = pd.to_datetime(f'{date.year}-06-30') + MonthEnd(0)
            else:  # January to June use previous year June
                formation_date = pd.to_datetime(f'{date.year-1}-06-30') + MonthEnd(0)
            
            annual_data = annual_chars[annual_chars['formation_date'] == formation_date]
            
            if len(annual_data) > 0:
                month_stocks = pd.merge(
                    month_stocks, 
                    annual_data[['permno', 'bm', 'op', 'inv']], 
                    on='permno', 
                    how='left'
                )
            else:
                month_stocks['bm'] = np.nan
                month_stocks['op'] = np.nan
                month_stocks['inv'] = np.nan
            
            # Calculate market percentiles for all characteristics
            month_stocks['size_percentile'] = month_stocks['me'].rank(pct=True) * 100
            month_stocks['momentum_percentile'] = month_stocks['momentum_12m'].rank(pct=True) * 100
            month_stocks['volatility_percentile'] = month_stocks['volatility_12m'].rank(pct=True) * 100
            month_stocks['value_percentile'] = month_stocks['bm'].rank(pct=True) * 100
            month_stocks['profitability_percentile'] = month_stocks['op'].rank(pct=True) * 100
            month_stocks['investment_percentile'] = month_stocks['inv'].rank(pct=True) * 100
            
            # Get portfolio assignments for this month
            month_assignments = all_assignments[all_assignments['date'] == date]
            
            # Calculate portfolio-level characteristics
            for portfolio in month_assignments['portfolio'].unique():
                portfolio_stocks = month_assignments[
                    month_assignments['portfolio'] == portfolio
                ]['permno'].tolist()
                
                # Get characteristics for portfolio stocks
                portfolio_stock_data = month_stocks[
                    month_stocks['permno'].isin(portfolio_stocks)
                ].copy()
                
                if len(portfolio_stock_data) == 0:
                    continue
                
                # Remove stocks with missing market cap (can't weight)
                portfolio_stock_data = portfolio_stock_data[
                    portfolio_stock_data['me'].notna() & 
                    (portfolio_stock_data['me'] > 0)
                ].copy()
                
                if len(portfolio_stock_data) == 0:
                    continue
                
                # Calculate value-weighted portfolio characteristics
                total_me = portfolio_stock_data['me'].sum()
                weights = portfolio_stock_data['me'] / total_me
                
                # Portfolio-type for this portfolio
                portfolio_type = month_assignments[
                    month_assignments['portfolio'] == portfolio
                ]['portfolio_type'].iloc[0]
                
                # Calculate weighted averages
                characteristics = {
                    'date': date,
                    'portfolio': portfolio,
                    'portfolio_type': portfolio_type,
                    'size_percentile': np.nansum(weights * portfolio_stock_data['size_percentile']),
                    'value_percentile': np.nansum(weights * portfolio_stock_data['value_percentile']),
                    'profitability_percentile': np.nansum(weights * portfolio_stock_data['profitability_percentile']),
                    'investment_percentile': np.nansum(weights * portfolio_stock_data['investment_percentile']),
                    'momentum_percentile': np.nansum(weights * portfolio_stock_data['momentum_percentile']),
                    'volatility_percentile': np.nansum(weights * portfolio_stock_data['volatility_percentile'])
                }
                
                # Only add if we have some valid characteristics
                if not all(np.isnan([v for k, v in characteristics.items() 
                                   if k.endswith('_percentile')])):
                    portfolio_characteristics.append(characteristics)
        
        if portfolio_characteristics:
            char_df = pd.DataFrame(portfolio_characteristics)
            
            percentile_cols = [col for col in char_df.columns if col.endswith('_percentile')]
            for col in percentile_cols:
                char_df[col] = char_df[col].fillna(50.0)
            
            self.logger.info(f"Created market-relative characteristics: {len(char_df)} portfolio-month observations")
            self.logger.info(f"Unique portfolios: {char_df['portfolio'].nunique()}")
            self.logger.info(f"Date range: {char_df['date'].min()} to {char_df['date'].max()}")
            
            return char_df
        else:
            self.logger.warning("No portfolio characteristics created")
            return pd.DataFrame()
        
    def calculate_derived_features(self, fred_data: pd.DataFrame, treasury_data: pd.DataFrame,
                                 vix_data: pd.DataFrame, market_data: pd.DataFrame, 
                                 ff5_factors: pd.DataFrame, portfolio_data: pd.DataFrame) -> pd.DataFrame:
        """Calculate all derived features"""
        self.logger.info("Calculating derived features...")
        
        # Combine all base data
        all_data = pd.concat([fred_data, treasury_data, vix_data, market_data], axis=1)
        features = pd.DataFrame(index=all_data.index)
        
        # 1. NBER Recession Indicator
        if 'NBER_recession' in all_data.columns:
            features['NBER_recession'] = all_data['NBER_recession'].fillna(0)
        
        # 2. CFNAI 3-month MA
        if 'CFNAI' in all_data.columns:
            features['CFNAI_3ma'] = all_data['CFNAI'].rolling(window=3, min_periods=1).mean()
        
        # 3. Unemployment Rate Changes
        if 'unemployment_rate' in all_data.columns:
            features['unemployment_change'] = all_data['unemployment_rate'].diff()
        
        # 4. Federal Funds Rate Changes
        if 'FEDFUNDS' in all_data.columns:
            features['fed_funds_change'] = all_data['FEDFUNDS'].diff()
        
        # 5. Term Spread (10Y-2Y)
        if 'GS10' in all_data.columns and 'GS2' in all_data.columns:
            features['term_spread'] = all_data['GS10'] - all_data['GS2']
        
        # 6. TED Spread
        if 'TB3MS' in all_data.columns and 'FEDFUNDS' in all_data.columns:
            features['ted_spread'] = all_data['TB3MS'] - all_data['FEDFUNDS']
            
        # 7. VIX Level
        if 'VIX' in all_data.columns:
            features['VIX'] = all_data['VIX']
        
        # 8. Credit Spread
        if 'baa_yield' in all_data.columns and 'aaa_yield' in all_data.columns:
            features['credit_spread'] = all_data['baa_yield'] - all_data['aaa_yield']
        
        # 9. Market Momentum
        if 'market_return' in all_data.columns:
            market_12m = (1 + all_data['market_return']).rolling(window=12, min_periods=6).apply(
                lambda x: x.prod() - 1, raw=False
            )
            features['market_momentum_12m'] = market_12m
        
        # 10-13. Factor Momentum
        if not ff5_factors.empty:
            ff5_aligned = ff5_factors.copy()
            ff5_aligned.index = ff5_aligned.index + MonthEnd(0)
            ff5_aligned = ff5_aligned.groupby(ff5_aligned.index).last()
            ff5_aligned = ff5_aligned.reindex(features.index, method='ffill')
            
            if 'SMB' in ff5_aligned.columns:
                features['SMB_momentum_12m'] = (1 + ff5_aligned['SMB']/100).rolling(12, min_periods=6).apply(
                    lambda x: (x.prod() - 1) * 100, raw=False
                )
            
            if 'HML' in ff5_aligned.columns:
                features['HML_momentum_12m'] = (1 + ff5_aligned['HML']/100).rolling(12, min_periods=6).apply(
                    lambda x: (x.prod() - 1) * 100, raw=False
                )
            
            if 'RMW' in ff5_aligned.columns:
                features['RMW_momentum_6m'] = (1 + ff5_aligned['RMW']/100).rolling(6, min_periods=3).apply(
                    lambda x: (x.prod() - 1) * 100, raw=False
                )
            
            if 'CMA' in ff5_aligned.columns:
                features['CMA_momentum_6m'] = (1 + ff5_aligned['CMA']/100).rolling(6, min_periods=3).apply(
                    lambda x: (x.prod() - 1) * 100, raw=False
                )
        
        # 14. Valuation Dispersion
        pe_dispersion = self.get_compustat_valuation_data()
        if not pe_dispersion.empty:
            pe_aligned = pe_dispersion.reindex(features.index, method='ffill')
            features['valuation_dispersion_pe'] = pe_aligned['pe_dispersion']
        
        # 15-16. Return Dispersion
        if not portfolio_data.empty and 'portfolio_type' in portfolio_data.columns:
            portfolio_with_date = portfolio_data.reset_index()
            
            for dispersion_type in ['size_bm', 'size_op']:
                type_data = portfolio_with_date[portfolio_with_date['portfolio_type'] == dispersion_type]
                
                if len(type_data) > 0:
                    monthly_dispersion = type_data.groupby('date')['excess_return_pct'].apply(
                        lambda x: x.std() if len(x) > 1 else np.nan
                    )
                    
                    monthly_dispersion.index = pd.to_datetime(monthly_dispersion.index) + MonthEnd(0)
                    monthly_dispersion = monthly_dispersion.reindex(features.index, method='ffill')
                    
                    if dispersion_type == 'size_bm':
                        features['return_dispersion_size'] = monthly_dispersion
                        if 'valuation_dispersion_pe' not in features.columns:
                            features['valuation_dispersion_pe'] = monthly_dispersion
                    elif dispersion_type == 'size_op':
                        features['return_dispersion_value'] = monthly_dispersion
        
        # Fill missing dispersion features with VIX proxy
        for col in ['valuation_dispersion_pe', 'return_dispersion_size', 'return_dispersion_value']:
            if col not in features.columns or features[col].isna().all():
                if 'VIX' in features.columns:
                    features[col] = features['VIX'] / 10
        
        self.logger.info(f"Derived features calculated: {len(features.columns)} features")
        return features
        
    def apply_transformations_and_lags(self, features: pd.DataFrame) -> pd.DataFrame:
        """Apply transformations, rolling standardization, and lags"""
        self.logger.info("Applying transformations and lags...")
        
        transformed = features.copy()
        
        # Log transformation for VIX
        if 'VIX' in transformed.columns:
            transformed['VIX'] = np.log(transformed['VIX'].clip(lower=1e-6))
        
        # Rolling standardization
        standardization_windows = {
            'CFNAI_3ma': 60, 'unemployment_change': 24, 'fed_funds_change': 24,
            'term_spread': 60, 'ted_spread': 36, 'VIX': 36, 'credit_spread': 60,
            'market_momentum_12m': 60, 'SMB_momentum_12m': 60, 'HML_momentum_12m': 60,
            'RMW_momentum_6m': 48, 'CMA_momentum_6m': 48, 'valuation_dispersion_pe': 60,
            'return_dispersion_size': 36, 'return_dispersion_value': 36
        }
        
        for feature, window in standardization_windows.items():
            if feature in transformed.columns:
                rolling_mean = transformed[feature].rolling(window=window, min_periods=window//2).mean()
                rolling_std = transformed[feature].rolling(window=window, min_periods=window//2).std()
                rolling_std = rolling_std.replace(0, np.nan)
                transformed[feature] = (transformed[feature] - rolling_mean) / rolling_std
        
        # Winsorization
        for col in transformed.columns:
            if col != 'NBER_recession':
                p1 = transformed[col].rolling(window=60, min_periods=30).quantile(0.01)
                p99 = transformed[col].rolling(window=60, min_periods=30).quantile(0.99)
                transformed[col] = transformed[col].clip(lower=p1, upper=p99, axis=0)
        
        # Apply 1-month lag
        lagged_features = transformed.shift(1)
        lagged_features.columns = [f"{col}_lag1" for col in lagged_features.columns]
        
        self.logger.info("Transformations and lags applied")
        return lagged_features
        
    def create_macro_dataset(self, features: pd.DataFrame, overall_targets: pd.DataFrame) -> pd.DataFrame:
        """Create macro model dataset (16 macro features + 4 oracle time series features + overall oracle target)"""
        self.logger.info("Creating macro model dataset...")
        
        # Create oracle time series features
        oracle_ts_features = self.create_oracle_time_series_features(overall_targets, is_portfolio_specific=False)
        
        # Combine all features
        combined = pd.concat([features, oracle_ts_features, overall_targets], axis=1, join='inner')
        analysis_start = pd.to_datetime(ANALYSIS_START)
        combined = combined[combined.index >= analysis_start]
        combined = combined.dropna(subset=['optimal_window'])
        
        # Handle missing features with forward fill (max 3 months)
        for col in features.columns:
            if col in combined.columns:
                missing_mask = combined[col].isna()
                gap_sizes = missing_mask.groupby((~missing_mask).cumsum()).cumsum()
                small_gaps = gap_sizes <= 3
                combined.loc[missing_mask & small_gaps, col] = combined[col].fillna(method='ffill', limit=3)
        
        initial_rows = len(combined)
        combined = combined.dropna()
        final_rows = len(combined)
        
        self.logger.info(f"Macro dataset creation complete:")
        self.logger.info(f"  Initial rows: {initial_rows}")
        self.logger.info(f"  Final rows: {final_rows}")
        self.logger.info(f"  Macro features: {len(features.columns)}")
        self.logger.info(f"  Oracle time series features: 4")
        self.logger.info(f"  Total features: {len(features.columns) + 4}")
        self.logger.info(f"  Date range: {combined.index.min()} to {combined.index.max()}")
        
        combined.index.name = 'date'

        return combined

    def create_portfolio_aware_dataset(self, features: pd.DataFrame, portfolio_targets: pd.DataFrame, 
                                     portfolio_characteristics: pd.DataFrame) -> pd.DataFrame:
        """Create portfolio-aware model dataset (16 macro features + 6 portfolio characteristics + 4 oracle time series features + portfolio-specific oracle target)"""
        self.logger.info("Creating portfolio-aware model dataset...")
        
        # Create portfolio-specific oracle time series features
        oracle_ts_features = self.create_oracle_time_series_features(portfolio_targets, is_portfolio_specific=True)
        
        portfolio_data = []
        
        for _, row in portfolio_targets.iterrows():
            date = row['date']
            portfolio = row['portfolio']
            optimal_window = row['optimal_window']
            
            # Get macro features for this date 
            if date in features.index:
                macro_features = features.loc[date].to_dict()
                
                # Get portfolio characteristics for SAME date 
                port_chars = portfolio_characteristics[
                    (portfolio_characteristics['date'] == date) & 
                    (portfolio_characteristics['portfolio'] == portfolio)
                ]
                
                if len(port_chars) > 0:
                    char_row = port_chars.iloc[0]
                    
                    # Get oracle time series features for this portfolio and date
                    oracle_features = oracle_ts_features[
                        (oracle_ts_features['portfolio'] == portfolio) & 
                        (oracle_ts_features['date'] == date)
                    ]
                    
                    # Combine macro features + portfolio characteristics + oracle time series features
                    combined_features = {**macro_features}
                    combined_features.update({
                        'size_percentile_lag1': char_row['size_percentile'],
                        'value_percentile_lag1': char_row['value_percentile'],
                        'profitability_percentile_lag1': char_row['profitability_percentile'],
                        'investment_percentile_lag1': char_row['investment_percentile'],
                        'momentum_percentile_lag1': char_row['momentum_percentile'],
                        'volatility_percentile_lag1': char_row['volatility_percentile']
                    })
                    
                    # Add oracle time series features if available
                    if len(oracle_features) > 0:
                        oracle_row = oracle_features.iloc[0]
                        combined_features.update({
                            'oracle_window_lag1': oracle_row['oracle_window_lag1'],
                            'oracle_window_3ma_lag1': oracle_row['oracle_window_3ma_lag1'],
                            'oracle_window_change_lag1': oracle_row['oracle_window_change_lag1'],
                            'oracle_window_volatility_6m_lag1': oracle_row['oracle_window_volatility_6m_lag1']
                        })
                    
                    combined_features['optimal_window'] = optimal_window
                    combined_features['date'] = date
                    combined_features['portfolio'] = portfolio
                    
                    portfolio_data.append(combined_features)
        
        if portfolio_data:
            combined_df = pd.DataFrame(portfolio_data)
            combined_df = combined_df.set_index('date')
            
            # Filter to analysis period
            analysis_start = pd.to_datetime(ANALYSIS_START)
            combined_df = combined_df[combined_df.index >= analysis_start]
            combined_df = combined_df.dropna(subset=['optimal_window'])
            
            initial_rows = len(combined_df)
            combined_df = combined_df.dropna()
            final_rows = len(combined_df)
            
            self.logger.info(f"Portfolio-aware dataset creation complete:")
            self.logger.info(f"  Initial rows: {initial_rows}")
            self.logger.info(f"  Final rows: {final_rows}")
            self.logger.info(f"  Macro features: {len(features.columns)}")
            self.logger.info(f"  Portfolio characteristics: 6")
            self.logger.info(f"  Oracle time series features: 4")
            self.logger.info(f"  Total features: {len(features.columns) + 6 + 4}")
            self.logger.info(f"  Date range: {combined_df.index.min()} to {combined_df.index.max()}")
            
            return combined_df
        else:
            self.logger.warning("No portfolio-aware data created")
            return pd.DataFrame()
        
    def run_complete_collection(self):
        """execute complete ml feature collection pipeline for dual-model framework"""
        
        try:
            # Initialize
            self.connect_wrds()
            self.calculate_expected_observations()
            
            # Load target variables for both models
            overall_targets, portfolio_targets = self.load_target_variables()
            
            # Collect all data sources
            fred_data = self.get_fred_data()
            treasury_data = self.get_comprehensive_treasury_data()
            vix_data = self.get_comprehensive_vix_data()
            market_data = self.get_market_data()
            ff5_factors, portfolio_data = self.load_existing_ff5_data()
            
            # Calculate derived features (16 macro features)
            raw_features = self.calculate_derived_features(
                fred_data, treasury_data, vix_data, market_data, ff5_factors, portfolio_data
            )
            
            # Apply transformations and lags
            processed_features = self.apply_transformations_and_lags(raw_features)
            
            # Create market-relative portfolio characteristics 
            portfolio_characteristics = self.create_market_relative_characteristics()
            
            # Create both datasets
            macro_dataset = self.create_macro_dataset(processed_features, overall_targets)
            portfolio_aware_dataset = self.create_portfolio_aware_dataset(
                processed_features, portfolio_targets, portfolio_characteristics
            )
            
            # Save both datasets
            macro_dataset.to_csv(OUTPUT_DIR / 'macro_model_dataset.csv')
            macro_dataset.to_pickle(OUTPUT_DIR / 'macro_model_dataset.pkl')
            
            portfolio_aware_dataset.to_csv(OUTPUT_DIR / 'portfolio_aware_dataset.csv')
            portfolio_aware_dataset.to_pickle(OUTPUT_DIR / 'portfolio_aware_dataset.pkl')
            
            # Save portfolio characteristics separately
            portfolio_characteristics.to_csv(OUTPUT_DIR / 'market_relative_characteristics.csv', index=False)
            
            # Generate summaries for both datasets
            print(f"\n{'='*80}")
            print("dual-model dataset summary")
            print(f"{'='*80}")
            print(f"macro model dataset: {macro_dataset.shape}")
            print(f"portfolio-aware dataset: {portfolio_aware_dataset.shape}")
            print(f"{'='*80}")
            
            self.feature_tracker.print_summary()
            
            self.logger.info(f"Dual-model ML datasets created successfully")
            self.logger.info(f"Files saved to: {OUTPUT_DIR}")
            
        except Exception as e:
            self.logger.error(f"Feature collection failed: {e}")
            import traceback
            traceback.print_exc()
            raise
        finally:
            if self.wrds_conn:
                self.wrds_conn.close()

if __name__ == "__main__":
    collector = MLFeatureCollector()
    collector.run_complete_collection()
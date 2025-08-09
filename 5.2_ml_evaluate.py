#!/usr/bin/env python3
"""
economic value assessment - return prediction evaluation
takes window predictions from ml training and evaluates their economic value
by using those windows to predict portfolio returns and comparing to actual returns

key logic:
1. load ml window predictions from training
2. for each prediction, use that window to estimate ff5 coefficients
3. use those coefficients to predict portfolio returns
4. compare predicted returns to actual returns
5. compare all models to 120-month fixed window baseline
6. calculate performance metrics, statistical tests, and generate tables/visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
from datetime import datetime
import logging
import sys
from typing import Dict, List, Tuple, Optional, Union
import pickle
from tqdm import tqdm
import time
from scipy import stats
import itertools


try:
    import cupy as cp
    import cupyx.scipy.linalg as cp_linalg
    GPU_AVAILABLE = True
    print("gpu acceleration available (cupy)")
except ImportError:
    try:
        import torch
        GPU_AVAILABLE = torch.cuda.is_available()
        if GPU_AVAILABLE:
            print("gpu acceleration available (pytorch)")
        else:
            print("pytorch available but no cuda gpu detected")
            GPU_AVAILABLE = False
    except ImportError:
        GPU_AVAILABLE = False
        print("no gpu acceleration available - using cpu only")

warnings.filterwarnings('ignore')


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


DMH_SEQUENCE = [
    DMH_COLORS['primary_blue'], 
    DMH_COLORS['primary_red'],
    DMH_COLORS['secondary_green'], 
    DMH_COLORS['secondary_orange'],
    DMH_COLORS['neutral_gray'],
    DMH_COLORS['light_blue']
]


PHASE2A_DIR = Path('phase2a_gkx_results')
FF5_DATA = Path('ff5_data')
VALIDATION_DIR = Path('ff5_validation')
LOOKBACK_RESULTS_1M = Path('look_back_analysis_1month')
OUTPUT_DIR = Path('phase2b_economic_evaluation')


try:
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    test_file = OUTPUT_DIR / '.test_write'
    test_file.write_text('test')
    test_file.unlink()
except Exception as e:
    print(f"output directory issue: {e}")

    OUTPUT_DIR = Path.cwd() / 'phase2b_economic_evaluation'
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    print(f"using fallback directory: {OUTPUT_DIR.absolute()}")


BEST_FIXED_WINDOW = 120 # result from the analysis, hardcoded 


PROBLEMATIC_PORTFOLIOS = [
    'Small_S1B1', 'Small_S1I5', 'Small_O1I4', 'Small_B1O1', 'Small_B1I4'
]

WELL_EXPLAINED_PORTFOLIOS = [
    'Small_S1O5', 'Small_O4I1', 'Big_O4I1', 'Big_S5O5', 'Small_S1I1'
]



class EconomicValueAssessment:
    """
    economic evaluation of ml window predictions through return prediction
    
    this class implements phase 2b of the analysis:
    1. load window length predictions from ml models
    2. use those windows to estimate ff5 coefficients for each portfolio/date
    3. use coefficients to predict portfolio returns
    4. compare predicted vs actual returns (mae = |predicted - actual|)
    5. compare all models against 120-month fixed window baseline
    6. generate performance tables, statistical tests, and visualizations
    
    the key insight being tested: do ml-predicted optimal windows improve
    return prediction accuracy compared to a fixed 120-month window?
    """

    def __init__(self):
        self.setup_logging()


        self.ml_predictions = None
        self.coefficient_cache = None
        self.factors = None
        self.portfolio_returns = None


        self.return_predictions = {}
        self.comparison_results = {}
        self.ensemble_results = {}

    def setup_logging(self):
        """setup logging"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(OUTPUT_DIR / 'economic_evaluation.log'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)

    def load_ml_predictions(self):
        """Load window predictions from Phase 2A with strict validation"""
        self.logger.info("Loading ML window predictions from Phase 2A...")

        # Load detailed results from 5.1
        detailed_results_path = PHASE2A_DIR / 'gkx_detailed_results.csv'
        if not detailed_results_path.exists():
            raise FileNotFoundError(f" CRITICAL: ML predictions not found at {detailed_results_path}")

        self.ml_predictions = pd.read_csv(detailed_results_path)
        self.ml_predictions['test_date'] = pd.to_datetime(self.ml_predictions['test_date'])

        # Validate required columns
        required_columns = ['model_type', 'model_name', 'test_date', 'prediction', 'actual', 'portfolio']
        missing_columns = [col for col in required_columns if col not in self.ml_predictions.columns]
        if missing_columns:
            raise ValueError(f" CRITICAL: Missing required columns: {missing_columns}")

        # Validate data integrity
        null_dates = self.ml_predictions['test_date'].isna().sum()
        if null_dates > 0:
            raise ValueError(f" CRITICAL: {null_dates} rows have null test_date")

        self.logger.info(f" Loaded {len(self.ml_predictions)} ML window predictions")
        self.logger.info(f"  Models: {sorted(self.ml_predictions['model_name'].unique())}")
        self.logger.info(f"  Model types: {sorted(self.ml_predictions['model_type'].unique())}")
        self.logger.info(f"  Date range: {self.ml_predictions['test_date'].min()} to {self.ml_predictions['test_date'].max()}")

    def load_supporting_data(self):
        """Load FF5 factors and portfolio returns"""
        self.logger.info("Loading supporting data...")

        # Load FF5 factors
        self.factors = pd.read_csv(FF5_DATA / 'ff5_factors.csv')
        self.factors['Date'] = pd.to_datetime(self.factors['Date'])
        self.factors = self.factors.set_index('Date')

        # Validate factors
        required_factors = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']
        missing_factors = [f for f in required_factors if f not in self.factors.columns]
        if missing_factors:
            raise ValueError(f" CRITICAL: Missing FF5 factors: {missing_factors}")

        # Load portfolio returns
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
            filepath = VALIDATION_DIR / filename
            if filepath.exists():
                df = pd.read_csv(filepath)
                df['date'] = pd.to_datetime(df['date'])
                df['portfolio_type'] = portfolio_type
                portfolio_dfs.append(df)
                self.logger.info(f"  Loaded {len(df)} observations from {filename}")

        if not portfolio_dfs:
            raise ValueError(" CRITICAL: No portfolio return files found")

        self.portfolio_returns = pd.concat(portfolio_dfs, ignore_index=True)
        self.portfolio_returns = self.portfolio_returns.set_index('date')

        self.logger.info(f" Supporting data loaded:")
        self.logger.info(f"  FF5 factors: {len(self.factors)} months")
        self.logger.info(f"  Portfolio returns: {len(self.portfolio_returns)} observations")
        self.logger.info(f"  Unique portfolios: {self.portfolio_returns['portfolio'].nunique()}")

    def load_coefficient_cache(self):
        """Load existing coefficient cache (keeping existing logic as requested)"""
        self.logger.info("Loading coefficient cache...")

        cache_path = OUTPUT_DIR / 'enhanced_ff5_coefficient_cache.pkl'
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    cache_data = pickle.load(f)
                self.coefficient_cache = cache_data.get('portfolio_specific_cache', {})
                self.logger.info(f" Loaded coefficient cache: {len(self.coefficient_cache)} entries")
            except Exception as e:
                self.logger.warning(f"Cache loading failed: {e}")
                self.coefficient_cache = {}
        else:
            self.logger.warning("No coefficient cache found - will compute on demand")
            self.coefficient_cache = {}
            
    def pre_compute_critical_coefficients(self, evaluation_points):
        """Pre-compute coefficients for all evaluation points to optimize performance"""
        
        self.logger.info(" Pre-computing critical coefficients for optimization...")
        
        # Collect all unique (portfolio, window, date) combinations needed
        unique_combinations = set()
        
        # Add baseline combinations (120-month window)
        for eval_date, portfolio in evaluation_points:
            unique_combinations.add((portfolio, 120, eval_date))
        
        # Add ML model predictions
        for _, row in self.ml_predictions.iterrows():
            eval_date = row['test_date']
            predicted_window = max(12, min(180, round(row['prediction'])))
            model_type = row['model_type']
            
            if model_type == 'macro':
                # For macro models: same window applies to all portfolios
                available_portfolios = self.portfolio_returns[
                    self.portfolio_returns.index == eval_date
                ]['portfolio'].unique()
                
                for portfolio in available_portfolios:
                    unique_combinations.add((portfolio, predicted_window, eval_date))
            else:
                # For portfolio-aware models: specific window for specific portfolio
                portfolio = row.get('portfolio', None)
                if portfolio is not None and not pd.isna(portfolio):
                    unique_combinations.add((portfolio, predicted_window, eval_date))
        
        # Remove already cached coefficients
        new_combinations = []
        for portfolio, window, eval_date in unique_combinations:
            cache_key = f"{portfolio}_{window}_{eval_date.strftime('%Y-%m')}"
            if not hasattr(self, '_local_coefficient_cache'):
                self._local_coefficient_cache = {}
            if cache_key not in self._local_coefficient_cache:
                old_cache_key = (portfolio, window, eval_date)
                if old_cache_key not in self.coefficient_cache:
                    new_combinations.append((portfolio, window, eval_date))
        
        if not new_combinations:
            self.logger.info(" All required coefficients already cached")
            return
            
        self.logger.info(f"Computing {len(new_combinations)} new coefficient combinations...")
        
        # Save updated cache
        cache_path = OUTPUT_DIR / 'enhanced_ff5_coefficient_cache.pkl'
        try:
            cache_data = {'portfolio_specific_cache': self.coefficient_cache}
            with open(cache_path, 'wb') as f:
                pickle.dump(cache_data, f)
            self.logger.info(f"💾 Saved updated coefficient cache to {cache_path}")
        except Exception as e:
            self.logger.warning(f"Failed to save coefficient cache: {e}")
            
    def batch_gpu_regressions(self, regression_data: List[Dict], max_batch_size: int = 100) -> Dict:
        
        if not GPU_AVAILABLE or len(regression_data) < 10:
            # Fallback to CPU for small batches or no GPU
            return self._cpu_batch_regressions(regression_data)
            
        results = {}
        total_batches = (len(regression_data) + max_batch_size - 1) // max_batch_size
        
        try:
            for batch_idx in range(total_batches):
                start_idx = batch_idx * max_batch_size
                end_idx = min((batch_idx + 1) * max_batch_size, len(regression_data))
                batch = regression_data[start_idx:end_idx]
                
                try:
                    import cupy as cp
                    batch_results = self._cupy_batch_regression(batch)
                except ImportError:
                    batch_results = self._torch_batch_regression(batch)
                    
                results.update(batch_results)
                
        except Exception as e:
            self.logger.warning(f"GPU batch regression failed: {e}")
            self.logger.info("Falling back to CPU computation...")
            return self._cpu_batch_regressions(regression_data)
            
        return results
    
    def _cupy_batch_regression(self, batch: List[Dict]) -> Dict:
        """CuPy-based GPU batch regression - FIXED for proper GPU utilization"""
        try:
            import cupy as cp
        except ImportError:
            return self._cpu_batch_regressions(batch)
            
        results = {}
        
        for item in batch:
            try:
                # Prepare data
                X = item['X']
                y = item['y']
                X_with_intercept = np.column_stack([np.ones(len(X)), X])
                
                # Move to GPU
                X_gpu = cp.asarray(X_with_intercept)
                y_gpu = cp.asarray(y)
                
                # Solve on GPU
                coeffs_gpu = cp.linalg.lstsq(X_gpu, y_gpu, rcond=1e-10)[0]
                
                # Move back to CPU
                coefficients = cp.asnumpy(coeffs_gpu)
                
                # Apply constraints
                coefficients[0] = np.clip(coefficients[0], -10, 10)  # alpha
                coefficients[1:] = np.clip(coefficients[1:], -5, 5)  # betas
                
                if not np.any(np.abs(coefficients) > 5):
                    key = (item['portfolio'], item['window'], item['date'])
                    results[key] = coefficients
                    
            except Exception as e:
                # Fallback to CPU for this individual problem
                try:
                    X_with_intercept = np.column_stack([np.ones(len(item['X'])), item['X']])
                    coeffs = np.linalg.lstsq(X_with_intercept, item['y'], rcond=1e-10)[0]
                    coeffs[0] = np.clip(coeffs[0], -10, 10)
                    coeffs[1:] = np.clip(coeffs[1:], -5, 5)
                    if not np.any(np.abs(coeffs) > 5):
                        key = (item['portfolio'], item['window'], item['date'])
                        results[key] = coeffs
                except:
                    continue
        
        return results
    
    def _torch_batch_regression(self, batch: List[Dict]) -> Dict:
        try:
            import torch
        except ImportError:
            self.logger.warning("PyTorch not available, falling back to CPU")
            return self._cpu_batch_regressions(batch)
            
        results = {}
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Process all problems on GPU individually
        for item in batch:
            try:
                # Prepare data
                X = item['X']
                y = item['y']
                X_with_intercept = np.column_stack([np.ones(len(X)), X])
                
                # Move to GPU
                X_torch = torch.from_numpy(X_with_intercept).float().to(device)
                y_torch = torch.from_numpy(y).float().to(device)
                
                # Solve on GPU
                coeffs_torch = torch.linalg.lstsq(X_torch, y_torch, rcond=1e-10)[0]
                
                # Move back to CPU
                coefficients = coeffs_torch.cpu().numpy()
                
                # Apply constraints
                coefficients[0] = np.clip(coefficients[0], -10, 10)  # alpha
                coefficients[1:] = np.clip(coefficients[1:], -5, 5)  # betas
                
                if not np.any(np.abs(coefficients) > 5):
                    key = (item['portfolio'], item['window'], item['date'])
                    results[key] = coefficients
                    
            except Exception as e:
                # Fallback to CPU for this individual problem
                try:
                    X_with_intercept = np.column_stack([np.ones(len(item['X'])), item['X']])
                    coeffs = np.linalg.lstsq(X_with_intercept, item['y'], rcond=1e-10)[0]
                    coeffs[0] = np.clip(coeffs[0], -10, 10)
                    coeffs[1:] = np.clip(coeffs[1:], -5, 5)
                    if not np.any(np.abs(coeffs) > 5):
                        key = (item['portfolio'], item['window'], item['date'])
                        results[key] = coeffs
                except:
                    continue
        
        return results
    
    def _cpu_batch_regressions(self, regression_data: List[Dict]) -> Dict:
        """CPU fallback for batch regressions"""
        results = {}
        
        for item in regression_data:
            try:
                X_with_intercept = np.column_stack([np.ones(len(item['X'])), item['X']])
                coeffs = np.linalg.lstsq(X_with_intercept, item['y'], rcond=1e-10)[0]
                coeffs[0] = np.clip(coeffs[0], -10, 10)
                coeffs[1:] = np.clip(coeffs[1:], -5, 5)
                if not np.any(np.abs(coeffs) > 5):
                    key = (item['portfolio'], item['window'], item['date'])
                    results[key] = coeffs
            except:
                continue
                
        return results

    def get_portfolio_classification(self, portfolio: str) -> str:
        """Classify portfolio as problematic, well-explained, or other"""
        if portfolio in PROBLEMATIC_PORTFOLIOS:
            return 'problematic'
        elif portfolio in WELL_EXPLAINED_PORTFOLIOS:
            return 'well_explained'
        else:
            return 'other'

    def estimate_ff5_coefficients_batch(self, requests: List[Tuple[str, int, pd.Timestamp]]) -> Dict[Tuple[str, int, pd.Timestamp], Optional[np.ndarray]]:
        
        if not requests:
            return {}
            
        results = {}
        
        # Check cache first
        uncached_requests = []
        for portfolio, window, eval_date in requests:
            cache_key = f"{portfolio}_{window}_{eval_date.strftime('%Y-%m')}"
            if hasattr(self, '_local_coefficient_cache') and cache_key in self._local_coefficient_cache:
                results[(portfolio, window, eval_date)] = self._local_coefficient_cache[cache_key]
            else:
                old_cache_key = (portfolio, window, eval_date)
                if old_cache_key in self.coefficient_cache:
                    cached_result = self.coefficient_cache[old_cache_key]
                    coefficients = cached_result.get('coefficients', None)
                    results[(portfolio, window, eval_date)] = coefficients
                    if not hasattr(self, '_local_coefficient_cache'):
                        self._local_coefficient_cache = {}
                    self._local_coefficient_cache[cache_key] = coefficients
                else:
                    uncached_requests.append((portfolio, window, eval_date))
        
        if not uncached_requests:
            return results
            
        # Prepare regression data for GPU batch processing
        regression_data = []
        valid_keys = []
        
        for portfolio, window, eval_date in uncached_requests:
            # Same data preparation logic as original method
            end_est = eval_date - pd.DateOffset(months=1)
            start_est = eval_date - pd.DateOffset(months=window)

            portfolio_data = self.portfolio_returns[
                (self.portfolio_returns['portfolio'] == portfolio) &
                (self.portfolio_returns.index >= start_est) &
                (self.portfolio_returns.index <= end_est)
            ]['excess_return_pct']

            if len(portfolio_data) < 10:
                results[(portfolio, window, eval_date)] = None
                continue
            
            if portfolio_data.abs().max() > 100:
                portfolio_data = np.clip(portfolio_data, -80, 200)

            try:
                factor_data = self.factors.loc[
                    portfolio_data.index, ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']
                ]
            except KeyError:
                results[(portfolio, window, eval_date)] = None
                continue

            combined = pd.concat([portfolio_data, factor_data], axis=1).dropna()
            if len(combined) < 10:
                results[(portfolio, window, eval_date)] = None
                continue

            y = combined['excess_return_pct'].values
            X = combined[['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']].values
            
            if np.any(np.isnan(y)) or np.any(np.isnan(X)) or np.any(np.isinf(y)) or np.any(np.isinf(X)):
                results[(portfolio, window, eval_date)] = None
                continue
                
            regression_data.append({
                'portfolio': portfolio,
                'window': window,
                'date': eval_date,
                'X': X,
                'y': y
            })
            valid_keys.append((portfolio, window, eval_date))
        
        if regression_data:
            # Use GPU batch regression for multiple problems
            if GPU_AVAILABLE and len(regression_data) > 10:
                self.logger.info(f" Processing {len(regression_data)} regressions on GPU...")
            gpu_results = self.batch_gpu_regressions(regression_data, max_batch_size=200)
            
            # Update results and cache
            for key in valid_keys:
                if key in gpu_results:
                    coefficients = gpu_results[key]
                    results[key] = coefficients
                    
                    # Update cache
                    portfolio, window, eval_date = key
                    cache_key = f"{portfolio}_{window}_{eval_date.strftime('%Y-%m')}"
                    if not hasattr(self, '_local_coefficient_cache'):
                        self._local_coefficient_cache = {}
                    self._local_coefficient_cache[cache_key] = coefficients
                    
                    old_cache_key = (portfolio, window, eval_date)
                    self.coefficient_cache[old_cache_key] = {'coefficients': coefficients}
                else:
                    results[key] = None
        
        return results

    def estimate_ff5_coefficients(self, portfolio: str, window: int, eval_date: pd.Timestamp) -> Optional[np.ndarray]:

        cache_key = f"{portfolio}_{window}_{eval_date.strftime('%Y-%m')}"
        if hasattr(self, '_local_coefficient_cache'):
            if cache_key in self._local_coefficient_cache:
                return self._local_coefficient_cache[cache_key]
        else:
            self._local_coefficient_cache = {}

        # Also try existing cache structure
        old_cache_key = (portfolio, window, eval_date)
        if old_cache_key in self.coefficient_cache:
            cached_result = self.coefficient_cache[old_cache_key]
            coefficients = cached_result.get('coefficients', None)
            if coefficients is not None:
                self._local_coefficient_cache[cache_key] = coefficients
                return coefficients

        # Compute on demand if not in cache
        end_est = eval_date - pd.DateOffset(months=1)
        start_est = eval_date - pd.DateOffset(months=window)

        # Get historical portfolio returns
        portfolio_data = self.portfolio_returns[
            (self.portfolio_returns['portfolio'] == portfolio) &
            (self.portfolio_returns.index >= start_est) &
            (self.portfolio_returns.index <= end_est)
        ]['excess_return_pct']

        if len(portfolio_data) < 10:
            self._local_coefficient_cache[cache_key] = None
            return None
        
        # Check for extreme portfolio return values that could cause numerical issues
        if portfolio_data.abs().max() > 100:  # If any monthly return > 100% (in percentage points)
            self.logger.warning(f"Extreme portfolio returns detected for {portfolio}: max={portfolio_data.max():.2f}, min={portfolio_data.min():.2f}")
            # Cap portfolio returns to reasonable range (in percentage points)
            portfolio_data = np.clip(portfolio_data, -80, 200)

        # Get corresponding factor returns
        try:
            factor_data = self.factors.loc[
                portfolio_data.index, ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']
            ]
        except KeyError:
            # Handle missing dates in factor data
            self._local_coefficient_cache[cache_key] = None
            return None

        # Align data
        combined = pd.concat([portfolio_data, factor_data], axis=1).dropna()
        if len(combined) < 10:
            self._local_coefficient_cache[cache_key] = None
            return None

        # Run FF5 regression - optimized single computation
        y = combined['excess_return_pct'].values
        X = combined[['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']].values
        
        # Check for numerical issues in data
        if np.any(np.isnan(y)) or np.any(np.isnan(X)) or np.any(np.isinf(y)) or np.any(np.isinf(X)):
            self._local_coefficient_cache[cache_key] = None
            return None
        
        X_with_intercept = np.column_stack([np.ones(len(X)), X])

        try:
            if GPU_AVAILABLE and len(X) > 50:
                # Use GPU for larger problems
                try:
                    if 'cupy' in sys.modules or 'cp' in globals():
                        import cupy as cp
                        X_gpu = cp.asarray(X_with_intercept)
                        y_gpu = cp.asarray(y)
                        coefficients = cp.asnumpy(cp.linalg.lstsq(X_gpu, y_gpu, rcond=1e-10)[0])
                    else:
                        import torch
                        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                        X_torch = torch.from_numpy(X_with_intercept).float().to(device)
                        y_torch = torch.from_numpy(y).float().to(device)
                        coefficients = torch.linalg.lstsq(X_torch, y_torch, rcond=1e-10)[0].cpu().numpy()
                except:
                    # Fallback to CPU
                    coefficients = np.linalg.lstsq(X_with_intercept, y, rcond=1e-10)[0]
            else:
                # CPU computation for smaller problems
                coefficients = np.linalg.lstsq(X_with_intercept, y, rcond=1e-10)[0]
            
            coefficients[0] = np.clip(coefficients[0], -10, 10)  # Alpha
            coefficients[1:] = np.clip(coefficients[1:], -5, 5)  # Betas
            
            if np.any(np.abs(coefficients) > 5):
                self.logger.warning(f"Extreme coefficients detected for {portfolio}, window {window}: {coefficients}")
                self._local_coefficient_cache[cache_key] = None
                return None
            
            # Cache successful result
            self._local_coefficient_cache[cache_key] = coefficients
            return coefficients
            
        except Exception as e:
            self.logger.warning(f"Regression failed for {portfolio}, window {window}: {e}")
            self._local_coefficient_cache[cache_key] = None
            return None

    def predict_portfolio_return(self, portfolio: str, window: int, eval_date: pd.Timestamp) -> Optional[float]:
        """Predict portfolio return using FF5 model with given window"""

        coefficients = self.estimate_ff5_coefficients(portfolio, window, eval_date)
        if coefficients is None:
            return None

        if eval_date not in self.factors.index:
            return None

        current_factors = self.factors.loc[eval_date, ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']].values

        predicted_return = coefficients[0] + np.dot(coefficients[1:], current_factors)

        predicted_return = np.clip(predicted_return, -90, 200)
        
        if not np.isfinite(predicted_return):
            return None
            
        return predicted_return

    def evaluate_model_predictions(self, model_type: str, model_name: str) -> Dict:

        self.logger.info(f"Evaluating {model_type} {model_name}...")

        # Get this model's predictions
        model_preds = self.ml_predictions[
            (self.ml_predictions['model_type'] == model_type) &
            (self.ml_predictions['model_name'] == model_name)
        ].copy()

        if len(model_preds) == 0:
            self.logger.warning(f"No predictions found for {model_type} {model_name}")
            return {}

        evaluation_tasks = []
        
        if model_type == 'macro':
            unique_dates = model_preds['test_date'].unique()
            
            for eval_date in unique_dates:
                # Get predicted window for this date
                date_pred = model_preds[model_preds['test_date'] == eval_date].iloc[0]
                predicted_window = max(12, min(180, round(date_pred['prediction'])))
                
                # Get all portfolios available for this date
                available_portfolios = self.portfolio_returns[
                    self.portfolio_returns.index == eval_date
                ]['portfolio'].unique()
                
                # Add task for each portfolio
                for portfolio in available_portfolios:
                    evaluation_tasks.append({
                        'date': eval_date,
                        'portfolio': portfolio,
                        'window': predicted_window
                    })
        else:
            # For portfolio-aware models: Each prediction is specific to a portfolio
            for _, row in model_preds.iterrows():
                portfolio = row.get('portfolio', None)
                if portfolio is None or pd.isna(portfolio):
                    continue
                    
                predicted_window = max(12, min(180, round(row['prediction'])))
                evaluation_tasks.append({
                    'date': row['test_date'],
                    'portfolio': portfolio,
                    'window': predicted_window
                })

        results = []
        successful_predictions = 0
        total_attempts = len(evaluation_tasks)
        
        gpu_batch_size = 500  
        
        for i in tqdm(range(0, len(evaluation_tasks), gpu_batch_size), 
                     desc=f"Evaluating {model_name}"):
            batch = evaluation_tasks[i:i+gpu_batch_size]
            
            # Prepare coefficient requests for batch processing
            coeff_requests = [(task['portfolio'], task['window'], task['date']) for task in batch]
            
            # GPU batch coefficient estimation
            batch_coefficients = self.estimate_ff5_coefficients_batch(coeff_requests)
            
            # Process results
            for task in batch:
                eval_date = task['date']
                portfolio = task['portfolio']
                predicted_window = task['window']
                
                # Get actual return
                actual_return_data = self.portfolio_returns[
                    (self.portfolio_returns['portfolio'] == portfolio) &
                    (self.portfolio_returns.index == eval_date)
                ]

                if len(actual_return_data) == 0:
                    continue

                actual_return = actual_return_data['excess_return_pct'].iloc[0]

                # Get coefficients from batch results
                coefficients = batch_coefficients.get((portfolio, predicted_window, eval_date))
                if coefficients is None:
                    continue
                
                # Predict return using coefficients
                if eval_date not in self.factors.index:
                    continue

                current_factors = self.factors.loc[eval_date, ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']].values
                predicted_return = coefficients[0] + np.dot(coefficients[1:], current_factors)
                predicted_return = np.clip(predicted_return, -90, 200)
                
                if not np.isfinite(predicted_return):
                    continue

                results.append({
                    'date': eval_date,
                    'portfolio': portfolio,
                    'portfolio_classification': self.get_portfolio_classification(portfolio),
                    'predicted_window': predicted_window,
                    'predicted_return': predicted_return,
                    'actual_return': actual_return,
                    'prediction_error': predicted_return - actual_return,
                    'absolute_error': abs(predicted_return - actual_return)
                })
                successful_predictions += 1

        if not results:
            self.logger.warning(f"No successful predictions for {model_type} {model_name}")
            return {}

        results_df = pd.DataFrame(results)

        # Calculate performance metrics
        mae = results_df['absolute_error'].mean()
        mse = results_df['prediction_error'].pow(2).mean()
        rmse = np.sqrt(mse)
        correlation = results_df['predicted_return'].corr(results_df['actual_return'])

        # Out-of-sample R²
        ss_res = (results_df['prediction_error'] ** 2).sum()
        ss_tot = ((results_df['actual_return'] - results_df['actual_return'].mean()) ** 2).sum()
        r2_oos = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

        # Performance by portfolio classification
        classification_performance = {}
        for classification in ['problematic', 'well_explained', 'other']:
            class_data = results_df[results_df['portfolio_classification'] == classification]
            if len(class_data) > 0:
                classification_performance[classification] = {
                    'n_predictions': len(class_data),
                    'mae': class_data['absolute_error'].mean(),
                    'correlation': class_data['predicted_return'].corr(class_data['actual_return']),
                    'mean_predicted_return': class_data['predicted_return'].mean(),
                    'mean_actual_return': class_data['actual_return'].mean()
                }

        success_rate = (successful_predictions / total_attempts * 100) if total_attempts > 0 else 0

        # Add diagnostic information about window predictions
        if len(results_df) > 0 and 'predicted_window' in results_df.columns:
            window_stats = {
                'mean_predicted_window': results_df['predicted_window'].mean(),
                'median_predicted_window': results_df['predicted_window'].median(),
                'std_predicted_window': results_df['predicted_window'].std(),
                'min_predicted_window': results_df['predicted_window'].min(),
                'max_predicted_window': results_df['predicted_window'].max()
            }
        else:
            window_stats = {}

        self.logger.info(f"   {model_name}: {successful_predictions}/{total_attempts} successful predictions ({success_rate:.1f}%)")
        self.logger.info(f"     MAE: {mae:.3f}%, R²: {r2_oos:.4f}, Correlation: {correlation:.3f}")
        
        if window_stats:
            self.logger.info(f"     Window predictions - Mean: {window_stats['mean_predicted_window']:.1f}, "
                           f"Range: [{window_stats['min_predicted_window']:.0f}, {window_stats['max_predicted_window']:.0f}]")

        return {
            'model_type': model_type,
            'model_name': model_name,
            'n_predictions': len(results_df),
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'correlation': correlation,
            'r2_out_of_sample': r2_oos,
            'classification_performance': classification_performance,
            'detailed_results': results_df,
            'success_rate': success_rate,
            'window_statistics': window_stats
        }

    def evaluate_baseline_optimized(self, window: int, evaluation_points: set) -> Dict:
        """
        PERFORMANCE OPTIMIZED: Evaluate fixed window baseline using pre-computed evaluation points.
        This eliminates the massive redundancy in the original baseline evaluation.
        """
        
        self.logger.info(f"Evaluating {window}-month fixed window baseline (optimized)...")

        results = []
        successful_predictions = 0
        total_attempts = len(evaluation_points)

        # Convert to list for batch processing
        evaluation_points_list = list(evaluation_points)
        gpu_batch_size = 500  
        
        for i in tqdm(range(0, len(evaluation_points_list), gpu_batch_size), 
                     desc=f"Evaluating {window}mo baseline"):
            batch = evaluation_points_list[i:i+gpu_batch_size]
            
            # Prepare coefficient requests for batch processing
            coeff_requests = [(portfolio, window, eval_date) for eval_date, portfolio in batch]
            
            # GPU batch coefficient estimation  
            batch_coefficients = self.estimate_ff5_coefficients_batch(coeff_requests)
            
            # Process results
            for eval_date, portfolio in batch:
                # Get actual return  
                actual_return_data = self.portfolio_returns[
                    (self.portfolio_returns['portfolio'] == portfolio) &
                    (self.portfolio_returns.index == eval_date)
                ]

                if len(actual_return_data) == 0:
                    continue

                actual_return = actual_return_data['excess_return_pct'].iloc[0]

                # Get coefficients from batch results
                coefficients = batch_coefficients.get((portfolio, window, eval_date))
                if coefficients is None:
                    continue
                
                # Predict return using coefficients
                if eval_date not in self.factors.index:
                    continue

                current_factors = self.factors.loc[eval_date, ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']].values
                predicted_return = coefficients[0] + np.dot(coefficients[1:], current_factors)
                predicted_return = np.clip(predicted_return, -90, 200)
                
                if not np.isfinite(predicted_return):
                    continue

                results.append({
                    'date': eval_date,
                    'portfolio': portfolio,
                    'portfolio_classification': self.get_portfolio_classification(portfolio),
                    'predicted_window': window,
                    'predicted_return': predicted_return,
                    'actual_return': actual_return,
                    'prediction_error': predicted_return - actual_return,
                    'absolute_error': abs(predicted_return - actual_return)
                })
                successful_predictions += 1

        if not results:
            self.logger.warning(f"No successful predictions for {window}mo baseline")
            return {}

        results_df = pd.DataFrame(results)

        # Calculate performance metrics
        mae = results_df['absolute_error'].mean()
        mse = results_df['prediction_error'].pow(2).mean()
        rmse = np.sqrt(mse)
        correlation = results_df['predicted_return'].corr(results_df['actual_return'])

        # Out-of-sample R²
        ss_res = (results_df['prediction_error'] ** 2).sum()
        ss_tot = ((results_df['actual_return'] - results_df['actual_return'].mean()) ** 2).sum()
        r2_oos = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

        # Performance by portfolio classification
        classification_performance = {}
        for classification in ['problematic', 'well_explained', 'other']:
            class_data = results_df[results_df['portfolio_classification'] == classification]
            if len(class_data) > 0:
                classification_performance[classification] = {
                    'n_predictions': len(class_data),
                    'mae': class_data['absolute_error'].mean(),
                    'correlation': class_data['predicted_return'].corr(class_data['actual_return']),
                    'mean_predicted_return': class_data['predicted_return'].mean(),
                    'mean_actual_return': class_data['actual_return'].mean()
                }

        success_rate = (successful_predictions / total_attempts * 100) if total_attempts > 0 else 0
        
        # Window statistics for baseline (fixed window)
        window_stats = {
            'mean_predicted_window': window,
            'median_predicted_window': window,
            'std_predicted_window': 0.0,
            'min_predicted_window': window,
            'max_predicted_window': window
        }

        self.logger.info(f"   {window}mo baseline: {successful_predictions}/{total_attempts} successful predictions ({success_rate:.1f}%)")
        self.logger.info(f"     MAE: {mae:.3f}%, R²: {r2_oos:.4f}, Correlation: {correlation:.3f}")

        return {
            'model_type': 'baseline',
            'model_name': f'{window}mo_fixed',
            'n_predictions': len(results_df),
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'correlation': correlation,
            'r2_out_of_sample': r2_oos,
            'classification_performance': classification_performance,
            'detailed_results': results_df,
            'success_rate': success_rate,
            'window_statistics': window_stats
        }

    def evaluate_fixed_window_baseline(self, window: int = BEST_FIXED_WINDOW) -> Dict:
        """Evaluate fixed window baseline for comparison"""

        self.logger.info(f"Evaluating {window}-month fixed window baseline...")

        # Get all unique date-portfolio combinations from ML predictions
        test_combinations = set()

        for _, row in self.ml_predictions.iterrows():
            eval_date = row['test_date']
            model_type = row['model_type']

            if model_type == 'macro':
                # For macro, get all portfolios for this date
                available_portfolios = self.portfolio_returns[
                    self.portfolio_returns.index == eval_date
                ]['portfolio'].unique()

                for portfolio in available_portfolios:
                    test_combinations.add((eval_date, portfolio))
            else:
                # For portfolio-aware, use specific portfolio
                portfolio = row.get('portfolio', None)
                if portfolio is not None and not pd.isna(portfolio):
                    test_combinations.add((eval_date, portfolio))

        results = []
        successful_predictions = 0
        total_attempts = len(test_combinations)

        # Convert to list for batch processing
        test_combinations_list = list(test_combinations)
        gpu_batch_size = 500 
        
        for i in tqdm(range(0, len(test_combinations_list), gpu_batch_size), 
                     desc=f"Evaluating {window}mo baseline"):
            batch = test_combinations_list[i:i+gpu_batch_size]
            
            # Prepare coefficient requests for batch processing
            coeff_requests = [(portfolio, window, eval_date) for eval_date, portfolio in batch]
            
            # GPU batch coefficient estimation
            batch_coefficients = self.estimate_ff5_coefficients_batch(coeff_requests)
            
            # Process results
            for eval_date, portfolio in batch:
                # Get actual return
                actual_return_data = self.portfolio_returns[
                    (self.portfolio_returns['portfolio'] == portfolio) &
                    (self.portfolio_returns.index == eval_date)
                ]

                if len(actual_return_data) == 0:
                    continue

                actual_return = actual_return_data['excess_return_pct'].iloc[0]

                # Get coefficients from batch results
                coefficients = batch_coefficients.get((portfolio, window, eval_date))
                if coefficients is None:
                    continue
                
                # Predict return using coefficients
                if eval_date not in self.factors.index:
                    continue

                current_factors = self.factors.loc[eval_date, ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']].values
                predicted_return = coefficients[0] + np.dot(coefficients[1:], current_factors)
                predicted_return = np.clip(predicted_return, -90, 200)
                
                if not np.isfinite(predicted_return):
                    continue

                results.append({
                    'date': eval_date,
                    'portfolio': portfolio,
                    'portfolio_classification': self.get_portfolio_classification(portfolio),
                    'predicted_window': window,
                    'predicted_return': predicted_return,
                    'actual_return': actual_return,
                    'prediction_error': predicted_return - actual_return,
                    'absolute_error': abs(predicted_return - actual_return)
                })
                successful_predictions += 1

        if not results:
            self.logger.warning(f"No successful predictions for {window}mo baseline")
            return {}

        results_df = pd.DataFrame(results)

        # Calculate performance metrics
        mae = results_df['absolute_error'].mean()
        mse = results_df['prediction_error'].pow(2).mean()
        rmse = np.sqrt(mse)
        correlation = results_df['predicted_return'].corr(results_df['actual_return'])

        # Out-of-sample R²
        ss_res = (results_df['prediction_error'] ** 2).sum()
        ss_tot = ((results_df['actual_return'] - results_df['actual_return'].mean()) ** 2).sum()
        r2_oos = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

        # Performance by portfolio classification
        classification_performance = {}
        for classification in ['problematic', 'well_explained', 'other']:
            class_data = results_df[results_df['portfolio_classification'] == classification]
            if len(class_data) > 0:
                classification_performance[classification] = {
                    'n_predictions': len(class_data),
                    'mae': class_data['absolute_error'].mean(),
                    'correlation': class_data['predicted_return'].corr(class_data['actual_return']),
                    'mean_predicted_return': class_data['predicted_return'].mean(),
                    'mean_actual_return': class_data['actual_return'].mean()
                }

        success_rate = (successful_predictions / total_attempts * 100) if total_attempts > 0 else 0
        
        # Window statistics for baseline (fixed window)
        window_stats = {
            'mean_predicted_window': window,
            'median_predicted_window': window,
            'std_predicted_window': 0.0,
            'min_predicted_window': window,
            'max_predicted_window': window
        }

        self.logger.info(f"   {window}mo baseline: {successful_predictions}/{total_attempts} successful predictions ({success_rate:.1f}%)")
        self.logger.info(f"     MAE: {mae:.3f}%, R²: {r2_oos:.4f}, Correlation: {correlation:.3f}")
        self.logger.info(f"     Fixed window: {window} months")

        return {
            'model_type': 'baseline',
            'model_name': f'{window}mo_fixed',
            'n_predictions': len(results_df),
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'correlation': correlation,
            'r2_out_of_sample': r2_oos,
            'classification_performance': classification_performance,
            'detailed_results': results_df,
            'success_rate': success_rate,
            'window_statistics': window_stats
        }

    def create_ensemble_predictions(self, ensemble_combinations: List[List[str]]) -> Dict:
        self.logger.info("Creating ensemble predictions...")

        ensemble_results = {}

        for combo in ensemble_combinations:
            combo_name = '_'.join(combo)
            self.logger.info(f"  Creating ensemble: {combo_name}")

            for model_type in ['macro', 'portfolio_aware']:
                # Get window predictions from original ML predictions (from 5.1)
                model_window_data = {}

                for model_name in combo:
                    # Get original window predictions from ML models
                    model_preds = self.ml_predictions[
                        (self.ml_predictions['model_type'] == model_type) &
                        (self.ml_predictions['model_name'] == model_name)
                    ].copy()
                    
                    if len(model_preds) > 0:
                        model_preds['key'] = model_preds['test_date'].astype(str) + '_' + model_preds.get('portfolio', 'all').astype(str)
                        model_window_data[model_name] = model_preds.set_index('key')
                    else:
                        self.logger.warning(f"    No window predictions found for {model_type} {model_name}")

                if len(model_window_data) != len(combo):
                    self.logger.warning(f"    Missing window predictions for {model_type} {combo_name}")
                    continue

                # Find common prediction keys
                common_keys = None
                for model_name, model_df in model_window_data.items():
                    if common_keys is None:
                        common_keys = set(model_df.index)
                    else:
                        common_keys = common_keys.intersection(set(model_df.index))

                if not common_keys:
                    self.logger.warning(f"    No common window predictions for {model_type} {combo_name}")
                    continue

                # Create ensemble window predictions and then return predictions
                ensemble_predictions = []
                successful_predictions = 0
                total_attempts = len(common_keys)

                for key in common_keys:
                    # Get window predictions from all models and average them
                    window_predictions = []
                    sample_row = None

                    for model_name in combo:
                        if key in model_window_data[model_name].index:
                            row = model_window_data[model_name].loc[key]
                            window_predictions.append(max(12, min(180, round(row['prediction']))))
                            if sample_row is None:
                                sample_row = row

                    if len(window_predictions) == len(combo) and sample_row is not None:
                        ensemble_window = round(np.mean(window_predictions))
                        ensemble_window = max(12, min(180, ensemble_window))  # Constrain to valid range

                        eval_date = sample_row['test_date']

                        if model_type == 'macro':
                            # For macro models, predict returns for all portfolios using ensemble window  
                            available_portfolios = self.portfolio_returns[
                                self.portfolio_returns.index == eval_date
                            ]['portfolio'].unique()

                            for portfolio in available_portfolios:
                                # Get actual return
                                actual_return_data = self.portfolio_returns[
                                    (self.portfolio_returns['portfolio'] == portfolio) &
                                    (self.portfolio_returns.index == eval_date)
                                ]

                                if len(actual_return_data) == 0:
                                    continue

                                actual_return = actual_return_data['excess_return_pct'].iloc[0]

                                # Predict return using ensemble window
                                predicted_return = self.predict_portfolio_return(portfolio, ensemble_window, eval_date)

                                if predicted_return is not None:
                                    ensemble_predictions.append({
                                        'date': eval_date,
                                        'portfolio': portfolio,
                                        'portfolio_classification': self.get_portfolio_classification(portfolio),
                                        'predicted_window': ensemble_window,
                                        'predicted_return': predicted_return,
                                        'actual_return': actual_return,
                                        'prediction_error': predicted_return - actual_return,
                                        'absolute_error': abs(predicted_return - actual_return)
                                    })
                                    successful_predictions += 1

                        else:
                            # For portfolio-aware models, use specific ensemble window for specific portfolio
                            portfolio = sample_row.get('portfolio', None)
                            if portfolio is None or pd.isna(portfolio):
                                continue

                            # Get actual return
                            actual_return_data = self.portfolio_returns[
                                (self.portfolio_returns['portfolio'] == portfolio) &
                                (self.portfolio_returns.index == eval_date)
                            ]

                            if len(actual_return_data) == 0:
                                continue

                            actual_return = actual_return_data['excess_return_pct'].iloc[0]

                            # Predict return using ensemble window
                            predicted_return = self.predict_portfolio_return(portfolio, ensemble_window, eval_date)

                            if predicted_return is not None:
                                ensemble_predictions.append({
                                    'date': eval_date,
                                    'portfolio': portfolio,
                                    'portfolio_classification': self.get_portfolio_classification(portfolio),
                                    'predicted_window': ensemble_window,
                                    'predicted_return': predicted_return,
                                    'actual_return': actual_return,
                                    'prediction_error': predicted_return - actual_return,
                                    'absolute_error': abs(predicted_return - actual_return)
                                })
                                successful_predictions += 1

                if ensemble_predictions:
                    # Calculate ensemble metrics
                    ensemble_df = pd.DataFrame(ensemble_predictions)

                    mae = ensemble_df['absolute_error'].mean()
                    mse = ensemble_df['prediction_error'].pow(2).mean()
                    rmse = np.sqrt(mse)
                    correlation = ensemble_df['predicted_return'].corr(ensemble_df['actual_return'])

                    # Out-of-sample R²
                    ss_res = (ensemble_df['prediction_error'] ** 2).sum()
                    ss_tot = ((ensemble_df['actual_return'] - ensemble_df['actual_return'].mean()) ** 2).sum()
                    r2_oos = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

                    # Performance by portfolio classification
                    classification_performance = {}
                    for classification in ['problematic', 'well_explained', 'other']:
                        class_data = ensemble_df[ensemble_df['portfolio_classification'] == classification]
                        if len(class_data) > 0:
                            classification_performance[classification] = {
                                'n_predictions': len(class_data),
                                'mae': class_data['absolute_error'].mean(),
                                'correlation': class_data['predicted_return'].corr(class_data['actual_return']),
                                'mean_predicted_return': class_data['predicted_return'].mean(),
                                'mean_actual_return': class_data['actual_return'].mean()
                            }

                    # Window statistics for ensemble
                    window_stats = {
                        'mean_predicted_window': ensemble_df['predicted_window'].mean(),
                        'median_predicted_window': ensemble_df['predicted_window'].median(),
                        'std_predicted_window': ensemble_df['predicted_window'].std(),
                        'min_predicted_window': ensemble_df['predicted_window'].min(),
                        'max_predicted_window': ensemble_df['predicted_window'].max()
                    }

                    success_rate = (successful_predictions / total_attempts * 100) if total_attempts > 0 else 0

                    ensemble_key = f"{model_type}_{combo_name}"
                    ensemble_results[ensemble_key] = {
                        'model_type': model_type,
                        'model_name': f"ensemble_{combo_name}",
                        'component_models': combo,
                        'n_predictions': len(ensemble_df),
                        'mae': mae,
                        'mse': mse,
                        'rmse': rmse,
                        'correlation': correlation,
                        'r2_out_of_sample': r2_oos,
                        'classification_performance': classification_performance,
                        'detailed_results': ensemble_df,
                        'success_rate': success_rate,
                        'window_statistics': window_stats
                    }

                    self.logger.info(f"     {ensemble_key}: {len(ensemble_df)} predictions, MAE: {mae:.3f}%")
                    self.logger.info(f"       Ensemble window range: [{window_stats['min_predicted_window']:.0f}, {window_stats['max_predicted_window']:.0f}] months")

        return ensemble_results

    def calculate_statistical_tests(self, model_results: Dict, baseline_results: Dict) -> Dict:
        """Calculate statistical significance tests vs baseline"""

        if 'detailed_results' not in model_results or 'detailed_results' not in baseline_results:
            return {}

        model_df = model_results['detailed_results']
        baseline_df = baseline_results['detailed_results']

        # Align predictions by date and portfolio
        model_df['key'] = model_df['date'].astype(str) + '_' + model_df['portfolio']
        baseline_df['key'] = baseline_df['date'].astype(str) + '_' + baseline_df['portfolio']

        merged = pd.merge(
            model_df[['key', 'prediction_error', 'predicted_return', 'actual_return']],
            baseline_df[['key', 'prediction_error', 'predicted_return']],
            on='key',
            suffixes=('_model', '_baseline')
        )

        if len(merged) < 30:
            return {'n_comparisons': len(merged), 'insufficient_data': True}

        # Diebold-Mariano test
        model_squared_errors = merged['prediction_error_model'] ** 2
        baseline_squared_errors = merged['prediction_error_baseline'] ** 2

        # Loss differential
        loss_diff = model_squared_errors - baseline_squared_errors

        # DM test statistic
        mean_diff = loss_diff.mean()
        n = len(loss_diff)

        # Calculate Newey-West standard errors
        h = min(int(4 * (n/100)**(2/9)), n//4)
        gamma_0 = loss_diff.var(ddof=1)
        gamma_sum = 0

        for j in range(1, h+1):
            if n > j:
                loss_diff_values = loss_diff.values
                gamma_j = np.cov(loss_diff_values[:-j], loss_diff_values[j:])[0, 1]
                weight = 1 - j/(h+1)
                gamma_sum += 2 * weight * gamma_j

        var_diff = (gamma_0 + gamma_sum) / n

        if var_diff > 0:
            dm_stat = mean_diff / np.sqrt(var_diff)
            p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
        else:
            dm_stat = np.nan
            p_value = np.nan

        # Sharpe ratio comparison
        model_returns = merged['actual_return'] - merged['prediction_error_model']
        baseline_returns = merged['actual_return'] - merged['prediction_error_baseline']

        model_returns_decimal = model_returns / 100
        baseline_returns_decimal = baseline_returns / 100
        
        model_sharpe = (model_returns_decimal.mean() * 12) / (model_returns_decimal.std() * np.sqrt(12)) if model_returns_decimal.std() > 0 else np.nan
        baseline_sharpe = (baseline_returns_decimal.mean() * 12) / (baseline_returns_decimal.std() * np.sqrt(12)) if baseline_returns_decimal.std() > 0 else np.nan
        sharpe_improvement = model_sharpe - baseline_sharpe

        return {
            'n_comparisons': len(merged),
            'dm_statistic': dm_stat,
            'dm_p_value': p_value,
            'dm_significant': p_value < 0.05 if not np.isnan(p_value) else False,
            'model_sharpe': model_sharpe,
            'baseline_sharpe': baseline_sharpe,
            'sharpe_improvement': sharpe_improvement,
            'mae_improvement': baseline_results['mae'] - model_results['mae'],
            'r2_improvement': model_results['r2_out_of_sample'] - baseline_results['r2_out_of_sample']
        }

    def analyze_ml_prediction_patterns(self):
        """DIAGNOSTIC: Analyze ML prediction patterns to understand methodology issues"""
        
        self.logger.info("\n" + "="*80)
        self.logger.info(" DIAGNOSTIC: Analyzing ML Prediction Patterns")
        self.logger.info("="*80)
        
        # Analyze window predictions by model
        for model_type in ['macro', 'portfolio_aware']:
            models_of_type = self.ml_predictions[self.ml_predictions['model_type'] == model_type]
            
            if len(models_of_type) == 0:
                continue
                
            self.logger.info(f"\n {model_type.upper()} MODELS:")
            self.logger.info("-" * 50)
            
            for model_name in models_of_type['model_name'].unique():
                model_data = models_of_type[models_of_type['model_name'] == model_name]
                
                # Round predictions to nearest valid window
                windows = np.array([max(12, min(180, round(pred))) for pred in model_data['prediction']])
                
                try:
                    mode_result = stats.mode(windows, keepdims=False)
                    if hasattr(mode_result, 'mode'):
                        # Newer scipy versions
                        most_common = mode_result.mode[0] if len(mode_result.mode) > 0 else None
                    else:
                        # Older scipy versions
                        most_common = mode_result[0][0] if len(windows) > 0 else None
                except:
                    # Fallback: use numpy unique counts
                    unique_vals, counts = np.unique(windows, return_counts=True)
                    most_common = unique_vals[np.argmax(counts)] if len(unique_vals) > 0 else None
                
                stats_info = {
                    'count': len(windows),
                    'mean': np.mean(windows),
                    'std': np.std(windows),
                    'min': np.min(windows),
                    'max': np.max(windows),
                    'unique_windows': len(np.unique(windows)),
                    'most_common': most_common,
                    'baseline_120_freq': np.sum(windows == 120) / len(windows) * 100
                }
                
                self.logger.info(f"  {model_name}:")
                self.logger.info(f"    Mean window: {stats_info['mean']:.1f} months")
                self.logger.info(f"    Std dev: {stats_info['std']:.1f} months")
                self.logger.info(f"    Range: {stats_info['min']}-{stats_info['max']} months")
                self.logger.info(f"    Unique windows: {stats_info['unique_windows']}")
                self.logger.info(f"    Most common: {stats_info['most_common']} months")
                self.logger.info(f"    120mo baseline freq: {stats_info['baseline_120_freq']:.1f}%")
                
                # Check if model is essentially predicting same window as baseline
                if stats_info['baseline_120_freq'] > 80:
                    self.logger.warning(f"      {model_name} predicts 120mo window >80% of time!")
                elif stats_info['std'] < 5:
                    self.logger.warning(f"      {model_name} has very low window variation (std={stats_info['std']:.1f})")
                    
        if 'actual' in self.ml_predictions.columns:
            self.logger.info(f"\n PREDICTION ACCURACY:")
            self.logger.info("-" * 50)
            
            for model_type in ['macro', 'portfolio_aware']:
                models_of_type = self.ml_predictions[self.ml_predictions['model_type'] == model_type]
                
                if len(models_of_type) == 0:
                    continue
                    
                for model_name in models_of_type['model_name'].unique():
                    model_data = models_of_type[models_of_type['model_name'] == model_name]
                    
                    predictions = np.array([max(12, min(180, round(pred))) for pred in model_data['prediction']])
                    actuals = model_data['actual'].values
                    
                    mae = np.mean(np.abs(predictions - actuals))
                    rmse = np.sqrt(np.mean((predictions - actuals)**2))
                    
                    self.logger.info(f"  {model_name} ({model_type}):")
                    self.logger.info(f"    Window prediction MAE: {mae:.1f} months")
                    self.logger.info(f"    Window prediction RMSE: {rmse:.1f} months")
        
        self.logger.info("\n" + "="*80)

    def run_complete_evaluation(self):
        """Run complete evaluation of all models with optimized performance"""

        self.logger.info("Starting complete evaluation...")
        
        self.analyze_ml_prediction_patterns()

        evaluation_points = set()
        unique_models = self.ml_predictions[['model_type', 'model_name']].drop_duplicates()
        
        # Collect all unique evaluation points (date, portfolio) combinations
        for _, row in self.ml_predictions.iterrows():
            eval_date = row['test_date'] 
            model_type = row['model_type']
            
            if model_type == 'macro':
                # For macro models: all portfolios for this date
                available_portfolios = self.portfolio_returns[
                    self.portfolio_returns.index == eval_date
                ]['portfolio'].unique()
                
                for portfolio in available_portfolios:
                    evaluation_points.add((eval_date, portfolio))
            else:
                # For portfolio-aware models: specific portfolio for this date
                portfolio = row.get('portfolio', None)
                if portfolio is not None and not pd.isna(portfolio):
                    evaluation_points.add((eval_date, portfolio))

        self.logger.info(f"Identified {len(evaluation_points)} unique evaluation points to process")
        
        baseline_results = self.evaluate_baseline_optimized(BEST_FIXED_WINDOW, evaluation_points)
        if baseline_results:
            self.return_predictions['baseline_120mo'] = baseline_results

        # Evaluate all ML models
        for _, row in unique_models.iterrows():
            model_type = row['model_type']
            model_name = row['model_name']

            model_results = self.evaluate_model_predictions(model_type, model_name)
            if model_results:
                key = f"{model_type}_{model_name}"
                self.return_predictions[key] = model_results

        # Check which models are actually available for ensemble
        available_models = list(unique_models['model_name'].unique())
        self.logger.info(f"Available models for ensembles: {available_models}")
        
        # Create ensemble combinations only for available models
        ensemble_combinations = []
        potential_combos = [
            ['elasticnet', 'lightgbm'],
            ['elasticnet', 'lightgbm', 'random_forest'],
            ['lightgbm', 'random_forest'],
            ['elasticnet', 'random_forest']
        ]
        
        for combo in potential_combos:
            if all(model in available_models for model in combo):
                ensemble_combinations.append(combo)
        
        self.logger.info(f"Creating {len(ensemble_combinations)} ensembles: {ensemble_combinations}")

        ensemble_results = self.create_ensemble_predictions(ensemble_combinations)
        self.ensemble_results = ensemble_results

        # Combine all results
        all_results = {**self.return_predictions, **ensemble_results}

        # Calculate statistical tests for all models vs baseline
        if 'baseline_120mo' in self.return_predictions:
            baseline = self.return_predictions['baseline_120mo']

            for model_key, model_results in all_results.items():
                if model_key != 'baseline_120mo':
                    stats_tests = self.calculate_statistical_tests(model_results, baseline)
                    model_results['statistical_tests'] = stats_tests

        self.comparison_results = all_results

        self.logger.info(f" Evaluation completed for {len(all_results)} models/ensembles")
        return all_results

    def create_performance_tables(self):
        """Create comprehensive performance comparison tables"""

        self.logger.info("Creating performance tables...")

        # Main performance comparison table
        performance_data = []

        for model_key, results in self.comparison_results.items():
            model_type = results.get('model_type', 'unknown')
            model_name = results.get('model_name', model_key)

            # Basic metrics
            row = {
                'Model Type': model_type.replace('_', ' ').title(),
                'Model Name': model_name.replace('_', ' ').title(),
                'N Predictions': results.get('n_predictions', 0),
                'MAE (%)': results.get('mae', np.nan),
                'RMSE (%)': results.get('rmse', np.nan),
                'Correlation': results.get('correlation', np.nan),
                'Out-of-Sample R²': results.get('r2_out_of_sample', np.nan),
                'Success Rate (%)': results.get('success_rate', np.nan)
            }

            # Statistical tests vs baseline
            if 'statistical_tests' in results:
                stats = results['statistical_tests']
                row.update({
                    'MAE Improvement vs Baseline (%)': stats.get('mae_improvement', np.nan),
                    'R² Improvement vs Baseline': stats.get('r2_improvement', np.nan),
                    'Sharpe Improvement vs Baseline': stats.get('sharpe_improvement', np.nan),
                    'DM Test Statistic': stats.get('dm_statistic', np.nan),
                    'DM P-Value': stats.get('dm_p_value', np.nan),
                    'Statistically Significant': stats.get('dm_significant', False)
                })

            # Portfolio classification performance
            if 'classification_performance' in results:
                class_perf = results['classification_performance']

                for classification in ['problematic', 'well_explained']:
                    if classification in class_perf:
                        perf = class_perf[classification]

                        clean_name = classification.replace('_', ' ').title()
                        row[f'{clean_name} Portfolios MAE (%)'] = perf.get('mae', np.nan)
                        row[f'{clean_name} Portfolios Correlation'] = perf.get('correlation', np.nan)
                        row[f'{clean_name} Portfolios N'] = perf.get('n_predictions', 0)

            performance_data.append(row)

        performance_df = pd.DataFrame(performance_data)

        # Sort by MAE (best first)
        performance_df = performance_df.sort_values('MAE (%)', ascending=True)

        # Save performance table
        performance_df.to_csv(OUTPUT_DIR / 'model_performance_comparison.csv', index=False)

        # Create separate tables for macro and portfolio-aware models
        macro_df = performance_df[performance_df['Model Type'] == 'Macro'].copy()
        portfolio_df = performance_df[performance_df['Model Type'] == 'Portfolio Aware'].copy()

        if len(macro_df) > 0:
            macro_df.to_csv(OUTPUT_DIR / 'macro_model_performance.csv', index=False)

        if len(portfolio_df) > 0:
            portfolio_df.to_csv(OUTPUT_DIR / 'portfolio_aware_model_performance.csv', index=False)

        # Find best models
        best_overall = performance_df.iloc[0] if len(performance_df) > 0 else None
        best_macro = macro_df.iloc[0] if len(macro_df) > 0 else None
        best_portfolio = portfolio_df.iloc[0] if len(portfolio_df) > 0 else None



        self.logger.info(" Performance tables created")

        return {
            'performance_table': performance_df,
            'macro_table': macro_df,
            'portfolio_table': portfolio_df,
            'best_overall': best_overall,
            'best_macro': best_macro,
            'best_portfolio': best_portfolio
        }

    def create_visualizations(self, tables_results: Dict):
        """Create individual high-quality PDF visualizations"""

        self.logger.info("Creating individual PDF visualizations...")

        performance_df = tables_results['performance_table']

        # 1. MAE Comparison
        fig, ax = plt.subplots(figsize=(12, 10))

        # Get top 10 models by MAE
        top_models = performance_df.head(10).copy()

        colors = [DMH_COLORS['primary_red'] if 'baseline' in name.lower() 
                 else DMH_COLORS['secondary_green'] if 'ensemble' in name.lower() 
                 else DMH_COLORS['primary_blue'] for name in top_models['Model Name']]

        bars = ax.barh(range(len(top_models)), top_models['MAE (%)'], color=colors, alpha=0.8)
        ax.set_yticks(range(len(top_models)))
        ax.set_yticklabels([f"{row['Model Type'][:4]}: {row['Model Name'][:15]}"
                            for _, row in top_models.iterrows()])
        ax.set_xlabel('Mean Absolute Error (%)')
        ax.set_title('Model Performance Comparison (MAE)', fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Add value labels
        for i, (bar, mae) in enumerate(zip(bars, top_models['MAE (%)'])):
            ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                    f'{mae:.3f}%', ha='left', va='center', fontsize=10)

        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'mae_comparison.pdf', dpi=300, bbox_inches='tight')
        plt.close()

        # 2. Out-of-Sample R² Comparison
        r2_data = top_models[top_models['Out-of-Sample R²'].notna()]
        if len(r2_data) > 0:
            fig, ax = plt.subplots(figsize=(12, 10))

            colors_r2 = [DMH_COLORS['primary_red'] if 'baseline' in name.lower() 
                        else DMH_COLORS['secondary_green'] if 'ensemble' in name.lower() 
                        else DMH_COLORS['primary_blue'] for name in r2_data['Model Name']]

            bars2 = ax.barh(range(len(r2_data)), r2_data['Out-of-Sample R²'], color=colors_r2, alpha=0.8)
            ax.set_yticks(range(len(r2_data)))
            ax.set_yticklabels([f"{row['Model Type'][:4]}: {row['Model Name'][:15]}"
                                for _, row in r2_data.iterrows()])
            ax.set_xlabel('Out-of-Sample R²')
            ax.set_title('Out-of-Sample R² Comparison', fontweight='bold')
            ax.axvline(x=0, color=DMH_COLORS['dark_gray'], linestyle='--', alpha=0.6, linewidth=2)
            ax.grid(True, alpha=0.3)

            # Add value labels
            for bar, r2 in zip(bars2, r2_data['Out-of-Sample R²']):
                ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                        f'{r2:.4f}', ha='left', va='center', fontsize=10)

            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / 'r_squared_comparison.pdf', dpi=300, bbox_inches='tight')
            plt.close()

        # 3. Correlation Comparison
        corr_data = top_models[top_models['Correlation'].notna()]
        if len(corr_data) > 0:
            fig, ax = plt.subplots(figsize=(12, 10))

            colors_corr = [DMH_COLORS['primary_red'] if 'baseline' in name.lower() 
                          else DMH_COLORS['secondary_green'] if 'ensemble' in name.lower() 
                          else DMH_COLORS['primary_blue'] for name in corr_data['Model Name']]

            bars3 = ax.barh(range(len(corr_data)), corr_data['Correlation'], color=colors_corr, alpha=0.8)
            ax.set_yticks(range(len(corr_data)))
            ax.set_yticklabels([f"{row['Model Type'][:4]}: {row['Model Name'][:15]}"
                                for _, row in corr_data.iterrows()])
            ax.set_xlabel('Correlation with Actual Returns')
            ax.set_title('Prediction Correlation', fontweight='bold')
            ax.axvline(x=0, color=DMH_COLORS['dark_gray'], linestyle='--', alpha=0.6, linewidth=2)
            ax.grid(True, alpha=0.3)

            # Add value labels
            for bar, corr in zip(bars3, corr_data['Correlation']):
                ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                        f'{corr:.3f}', ha='left', va='center', fontsize=10)

            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / 'correlation_comparison.pdf', dpi=300, bbox_inches='tight')
            plt.close()

        # 4. Statistical Significance
        stat_sig_data = performance_df[performance_df['DM P-Value'].notna() &
                                     (performance_df['Model Name'] != '120Mo Fixed')].copy()

        if len(stat_sig_data) > 0:
            fig, ax = plt.subplots(figsize=(12, 10))

            colors_sig = [DMH_COLORS['secondary_green'] if sig else DMH_COLORS['primary_red'] 
                         for sig in stat_sig_data['Statistically Significant']]

            bars4 = ax.barh(range(len(stat_sig_data)), stat_sig_data['DM Test Statistic'],
                            color=colors_sig, alpha=0.8)
            ax.set_yticks(range(len(stat_sig_data)))
            ax.set_yticklabels([f"{row['Model Type'][:4]}: {row['Model Name'][:15]}"
                                for _, row in stat_sig_data.iterrows()])
            ax.set_xlabel('Diebold-Mariano Test Statistic')
            ax.set_title('Statistical Significance vs 120mo Baseline', fontweight='bold')
            ax.axvline(x=0, color=DMH_COLORS['dark_gray'], linestyle='--', alpha=0.6, linewidth=2)
            ax.axvline(x=1.96, color=DMH_COLORS['primary_red'], linestyle=':', alpha=0.8, 
                      linewidth=2, label='5% Significance')
            ax.axvline(x=-1.96, color=DMH_COLORS['primary_red'], linestyle=':', alpha=0.8, linewidth=2)
            ax.grid(True, alpha=0.3)
            ax.legend()

            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / 'statistical_significance.pdf', dpi=300, bbox_inches='tight')
            plt.close()

        # 5. Portfolio Classification Performance
        prob_data = []
        well_data = []
        model_names = []

        for _, row in performance_df.head(8).iterrows():
            if (pd.notna(row.get('Problematic Portfolios MAE (%)', np.nan)) and
                pd.notna(row.get('Well Explained Portfolios MAE (%)', np.nan))):

                model_names.append(f"{row['Model Type'][:4]}: {row['Model Name'][:10]}")
                prob_data.append(row['Problematic Portfolios MAE (%)'])
                well_data.append(row['Well Explained Portfolios MAE (%)'])

        if model_names:
            fig, ax = plt.subplots(figsize=(12, 8))

            x = np.arange(len(model_names))
            width = 0.35

            ax.bar(x - width/2, prob_data, width, label='Problematic Portfolios', 
                   alpha=0.8, color=DMH_COLORS['primary_red'])
            ax.bar(x + width/2, well_data, width, label='Well-Explained Portfolios', 
                   alpha=0.8, color=DMH_COLORS['secondary_green'])

            ax.set_ylabel('MAE (%)')
            ax.set_title('Performance by Portfolio Type', fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(model_names, rotation=45, ha='right')
            ax.legend()
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / 'portfolio_classification_performance.pdf', dpi=300, bbox_inches='tight')
            plt.close()

        # 6. Success Rate vs Performance
        success_vs_perf = performance_df[
            performance_df['Success Rate (%)'].notna() & 
            performance_df['MAE (%)'].notna()
        ].head(15)

        if len(success_vs_perf) > 0:
            fig, ax = plt.subplots(figsize=(12, 10))

            colors_perf = [DMH_COLORS['primary_red'] if 'baseline' in name.lower() 
                          else DMH_COLORS['secondary_green'] if 'ensemble' in name.lower() 
                          else DMH_COLORS['primary_blue'] for name in success_vs_perf['Model Name']]
            
            ax.scatter(success_vs_perf['Success Rate (%)'], success_vs_perf['MAE (%)'], 
                       c=colors_perf, alpha=0.8, s=80)
            
            # Add model name annotations for top performers
            for _, row in success_vs_perf.head(5).iterrows():
                ax.annotate(f"{row['Model Name'][:8]}", 
                           (row['Success Rate (%)'], row['MAE (%)']),
                           xytext=(5, 5), textcoords='offset points', 
                           fontsize=10, alpha=0.8)
            
            ax.set_xlabel('Success Rate (%)')
            ax.set_ylabel('MAE (%)')
            ax.set_title('Success Rate vs Prediction Error', fontweight='bold')
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / 'success_rate_vs_performance.pdf', dpi=300, bbox_inches='tight')
            plt.close()

        # 7. MAE Improvement vs Baseline
        improvement_data = performance_df[performance_df['MAE Improvement vs Baseline (%)'].notna()].copy()
        if len(improvement_data) > 0:
            fig, ax = plt.subplots(figsize=(12, 10))

            colors_imp = [DMH_COLORS['secondary_green'] if imp > 0 else DMH_COLORS['primary_red'] 
                         for imp in improvement_data['MAE Improvement vs Baseline (%)']]

            bars = ax.barh(range(len(improvement_data)), improvement_data['MAE Improvement vs Baseline (%)'],
                           color=colors_imp, alpha=0.8)
            ax.set_yticks(range(len(improvement_data)))
            ax.set_yticklabels([f"{row['Model Type'][:4]}: {row['Model Name'][:15]}"
                                for _, row in improvement_data.iterrows()])
            ax.set_xlabel('MAE Improvement vs 120mo Baseline (%)')
            ax.set_title('MAE Improvement Analysis', fontweight='bold')
            ax.axvline(x=0, color=DMH_COLORS['dark_gray'], linestyle='--', alpha=0.6, linewidth=2)
            ax.grid(True, alpha=0.3)

            # Add value labels
            for bar, imp in zip(bars, improvement_data['MAE Improvement vs Baseline (%)']):
                ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                        f'{imp:+.3f}%', ha='left', va='center', fontsize=10)

            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / 'mae_improvement_analysis.pdf', dpi=300, bbox_inches='tight')
            plt.close()

        # 8. Sharpe Ratio Improvements
        sharpe_data = performance_df[performance_df['Sharpe Improvement vs Baseline'].notna()].copy()
        if len(sharpe_data) > 0:
            fig, ax = plt.subplots(figsize=(12, 10))

            colors_sharpe = [DMH_COLORS['secondary_green'] if imp > 0 else DMH_COLORS['primary_red'] 
                            for imp in sharpe_data['Sharpe Improvement vs Baseline']]

            bars = ax.barh(range(len(sharpe_data)), sharpe_data['Sharpe Improvement vs Baseline'],
                           color=colors_sharpe, alpha=0.8)
            ax.set_yticks(range(len(sharpe_data)))
            ax.set_yticklabels([f"{row['Model Type'][:4]}: {row['Model Name'][:15]}"
                                for _, row in sharpe_data.iterrows()])
            ax.set_xlabel('Sharpe Ratio Improvement vs Baseline')
            ax.set_title('Sharpe Ratio Improvement Analysis', fontweight='bold')
            ax.axvline(x=0, color=DMH_COLORS['dark_gray'], linestyle='--', alpha=0.6, linewidth=2)
            ax.grid(True, alpha=0.3)

            # Add value labels
            for bar, imp in zip(bars, sharpe_data['Sharpe Improvement vs Baseline']):
                ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                        f'{imp:+.3f}', ha='left', va='center', fontsize=10)

            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / 'sharpe_ratio_improvement.pdf', dpi=300, bbox_inches='tight')
            plt.close()

        # 9. Success Rate Analysis
        success_data = performance_df[performance_df['Success Rate (%)'].notna()].head(10).copy()
        if len(success_data) > 0:
            fig, ax = plt.subplots(figsize=(12, 10))

            colors_success = [DMH_COLORS['secondary_green'] if rate >= 90 
                             else DMH_COLORS['secondary_orange'] if rate >= 75 
                             else DMH_COLORS['primary_red'] for rate in success_data['Success Rate (%)']]

            bars = ax.barh(range(len(success_data)), success_data['Success Rate (%)'],
                           color=colors_success, alpha=0.8)
            ax.set_yticks(range(len(success_data)))
            ax.set_yticklabels([f"{row['Model Type'][:4]}: {row['Model Name'][:15]}"
                                for _, row in success_data.iterrows()])
            ax.set_xlabel('Success Rate (%)')
            ax.set_title('Model Reliability (Success Rate)', fontweight='bold')
            ax.axvline(x=90, color=DMH_COLORS['secondary_green'], linestyle=':', alpha=0.8, 
                      linewidth=2, label='High Reliability')
            ax.axvline(x=75, color=DMH_COLORS['secondary_orange'], linestyle=':', alpha=0.8, 
                      linewidth=2, label='Medium Reliability')
            ax.grid(True, alpha=0.3)
            ax.legend()

            # Add value labels
            for bar, rate in zip(bars, success_data['Success Rate (%)']):
                ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                        f'{rate:.1f}%', ha='left', va='center', fontsize=10)

            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / 'success_rate_analysis.pdf', dpi=300, bbox_inches='tight')
            plt.close()

        # 10. Model Type Comparison
        type_comparison = performance_df.groupby('Model Type').agg({
            'MAE (%)': 'mean',
            'Out-of-Sample R²': 'mean',
            'Correlation': 'mean',
            'Success Rate (%)': 'mean'
        }).reset_index()

        if len(type_comparison) > 0:
            fig, ax = plt.subplots(figsize=(12, 8))

            x = np.arange(len(type_comparison))
            width = 0.2

            ax.bar(x - 1.5*width, type_comparison['MAE (%)'], width, 
                   label='MAE (%)', alpha=0.8, color=DMH_COLORS['primary_blue'])

            # Create secondary axis for other metrics
            ax_twin = ax.twinx()
            ax_twin.bar(x - 0.5*width, type_comparison['Out-of-Sample R²'] * 100, width,
                        label='R² × 100', alpha=0.8, color=DMH_COLORS['secondary_orange'])
            ax_twin.bar(x + 0.5*width, type_comparison['Correlation'] * 100, width,
                        label='Correlation × 100', alpha=0.8, color=DMH_COLORS['secondary_green'])
            ax_twin.bar(x + 1.5*width, type_comparison['Success Rate (%)'], width,
                        label='Success Rate (%)', alpha=0.8, color=DMH_COLORS['primary_red'])

            ax.set_xlabel('Model Type')
            ax.set_ylabel('MAE (%)')
            ax_twin.set_ylabel('Other Metrics (scaled)')
            ax.set_title('Performance by Model Type', fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(type_comparison['Model Type'])
            ax.legend(loc='upper left')
            ax_twin.legend(loc='upper right')
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / 'model_type_comparison.pdf', dpi=300, bbox_inches='tight')
            plt.close()

        self.logger.info(" Individual PDF visualizations completed:")
        self.logger.info("  • mae_comparison.pdf")
        self.logger.info("  • r_squared_comparison.pdf") 
        self.logger.info("  • correlation_comparison.pdf")
        self.logger.info("  • statistical_significance.pdf")
        self.logger.info("  • portfolio_classification_performance.pdf")
        self.logger.info("  • success_rate_vs_performance.pdf")
        self.logger.info("  • mae_improvement_analysis.pdf")
        self.logger.info("  • sharpe_ratio_improvement.pdf")
        self.logger.info("  • success_rate_analysis.pdf")
        self.logger.info("  • model_type_comparison.pdf")

    def create_portfolio_mae_analysis(self, tables_results: Dict):
        """Create portfolio-specific MAE analysis plots vs fixed window"""
        
        self.logger.info("Creating portfolio-specific MAE analysis...")
        
        performance_df = tables_results['performance_table']
        
        # Find the best performing portfolio-aware model (lowest MAE)
        portfolio_models = performance_df[performance_df['Model Type'] == 'Portfolio Aware']
        if len(portfolio_models) == 0:
            self.logger.warning("No portfolio-aware models found for portfolio analysis")
            return
            
        best_portfolio_model = portfolio_models.iloc[0]
        best_model_key = None
        
        # Find the corresponding model key in comparison results
        for key, results in self.comparison_results.items():
            if (results.get('model_type') == 'portfolio_aware' and 
                results.get('model_name') == best_portfolio_model['Model Name'].replace(' ', '_').lower()):
                best_model_key = key
                break
        
        if best_model_key is None:
            self.logger.warning("Could not find best portfolio model in comparison results")
            return
            
        # Get baseline results for comparison
        baseline_key = 'baseline_120mo'
        if baseline_key not in self.comparison_results:
            self.logger.warning("Baseline results not found for portfolio analysis")
            return
            
        best_model_results = self.comparison_results[best_model_key]
        baseline_results = self.comparison_results[baseline_key]
        
        if 'detailed_results' not in best_model_results or 'detailed_results' not in baseline_results:
            self.logger.warning("Detailed results not available for portfolio analysis")
            return
            
        model_df = best_model_results['detailed_results']
        baseline_df = baseline_results['detailed_results']
        
        # Calculate MAE by portfolio for both model and baseline
        model_portfolio_mae = model_df.groupby('portfolio')['absolute_error'].mean().sort_values()
        baseline_portfolio_mae = baseline_df.groupby('portfolio')['absolute_error'].mean()
        
        # Get portfolios that exist in both datasets
        common_portfolios = set(model_portfolio_mae.index) & set(baseline_portfolio_mae.index)
        
        if len(common_portfolios) < 10:
            self.logger.warning(f"Not enough common portfolios ({len(common_portfolios)}) for meaningful analysis")
            return
            
        # Filter to common portfolios
        model_portfolio_mae = model_portfolio_mae[model_portfolio_mae.index.isin(common_portfolios)]
        baseline_portfolio_mae = baseline_portfolio_mae[baseline_portfolio_mae.index.isin(common_portfolios)]
        
        # Select top 5 best and worst portfolios from the ML model
        best_portfolios = model_portfolio_mae.head(5).index.tolist()
        worst_portfolios = model_portfolio_mae.tail(5).index.tolist()
        
        self.logger.info(f"Best performing portfolios (lowest MAE): {best_portfolios}")
        self.logger.info(f"Worst performing portfolios (highest MAE): {worst_portfolios}")
        
        # Create time series comparison for best portfolios
        self._create_portfolio_time_series_plots(
            model_df, baseline_df, best_portfolios, 
            "best_portfolios_mae_comparison.pdf",
            "Best Performing Portfolios: ML Model vs 120mo Fixed Window",
            best_model_results['model_name']
        )
        
        # Create time series comparison for worst portfolios  
        self._create_portfolio_time_series_plots(
            model_df, baseline_df, worst_portfolios,
            "worst_portfolios_mae_comparison.pdf", 
            "Worst Performing Portfolios: ML Model vs 120mo Fixed Window",
            best_model_results['model_name']
        )
        
        # Create summary comparison plot
        self._create_portfolio_summary_comparison(
            model_portfolio_mae, baseline_portfolio_mae, best_portfolios, worst_portfolios,
            best_model_results['model_name']
        )
        
        self.logger.info(" Portfolio-specific MAE analysis completed:")
        self.logger.info("  • best_portfolios_mae_comparison.pdf")
        self.logger.info("  • worst_portfolios_mae_comparison.pdf")
        self.logger.info("  • portfolio_mae_summary_comparison.pdf")
        
    def _create_portfolio_time_series_plots(self, model_df, baseline_df, portfolios, 
                                          filename, title, model_name):
        """Create time series plots comparing ML model vs baseline for specific portfolios"""
        
        fig, axes = plt.subplots(len(portfolios), 1, figsize=(15, 4 * len(portfolios)))
        if len(portfolios) == 1:
            axes = [axes]
            
        for i, portfolio in enumerate(portfolios):
            ax = axes[i]
            
            # Get data for this portfolio
            model_portfolio_data = model_df[model_df['portfolio'] == portfolio].copy()
            baseline_portfolio_data = baseline_df[baseline_df['portfolio'] == portfolio].copy()
            
            # Sort by date
            model_portfolio_data = model_portfolio_data.sort_values('date')
            baseline_portfolio_data = baseline_portfolio_data.sort_values('date')
            
            # Calculate rolling MAE (12-month window)
            model_portfolio_data['rolling_mae'] = model_portfolio_data['absolute_error'].rolling(window=12, min_periods=1).mean()
            baseline_portfolio_data['rolling_mae'] = baseline_portfolio_data['absolute_error'].rolling(window=12, min_periods=1).mean()
            
            # Plot rolling MAE
            ax.plot(model_portfolio_data['date'], model_portfolio_data['rolling_mae'], 
                   color=DMH_COLORS['primary_blue'], linewidth=2, label=f'{model_name} Model', alpha=0.8)
            ax.plot(baseline_portfolio_data['date'], baseline_portfolio_data['rolling_mae'],
                   color=DMH_COLORS['primary_red'], linewidth=2, label='120mo Fixed Window', alpha=0.8)
            
            # Overall average lines
            model_avg = model_portfolio_data['absolute_error'].mean()
            baseline_avg = baseline_portfolio_data['absolute_error'].mean()
            
            ax.axhline(y=model_avg, color=DMH_COLORS['primary_blue'], linestyle='--', alpha=0.6,
                      label=f'{model_name} Avg: {model_avg:.3f}%')
            ax.axhline(y=baseline_avg, color=DMH_COLORS['primary_red'], linestyle='--', alpha=0.6,
                      label=f'120mo Avg: {baseline_avg:.3f}%')
            
            ax.set_title(f'{portfolio}', fontweight='bold')
            ax.set_ylabel('Rolling MAE (%) - 12 months')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            
            # Format x-axis
            ax.tick_params(axis='x', rotation=45)
            
        plt.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches='tight')
        plt.close()
        
    def _create_portfolio_summary_comparison(self, model_mae, baseline_mae, best_portfolios, worst_portfolios, model_name):
        """Create summary comparison of portfolio MAE performance"""
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Left plot: Best portfolios
        best_model_mae = [model_mae[p] for p in best_portfolios]
        best_baseline_mae = [baseline_mae[p] for p in best_portfolios]
        
        x = range(len(best_portfolios))
        width = 0.35
        
        ax1.bar([i - width/2 for i in x], best_model_mae, width, 
               label=f'{model_name} Model', color=DMH_COLORS['primary_blue'], alpha=0.8)
        ax1.bar([i + width/2 for i in x], best_baseline_mae, width,
               label='120mo Fixed Window', color=DMH_COLORS['primary_red'], alpha=0.8)
        
        ax1.set_title('Best Performing Portfolios (Lowest MAE)', fontweight='bold')
        ax1.set_ylabel('Mean Absolute Error (%)')
        ax1.set_xticks(x)
        ax1.set_xticklabels([p.replace('_', ' ') for p in best_portfolios], rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add improvement percentages
        for i, (model_mae_val, baseline_mae_val) in enumerate(zip(best_model_mae, best_baseline_mae)):
            improvement = ((baseline_mae_val - model_mae_val) / baseline_mae_val) * 100
            ax1.text(i, max(model_mae_val, baseline_mae_val) + 0.05, f'{improvement:+.1f}%', 
                    ha='center', va='bottom', fontsize=8, fontweight='bold',
                    color=DMH_COLORS['secondary_green'] if improvement > 0 else DMH_COLORS['primary_red'])
        
        # Right plot: Worst portfolios
        worst_model_mae = [model_mae[p] for p in worst_portfolios]
        worst_baseline_mae = [baseline_mae[p] for p in worst_portfolios]
        
        ax2.bar([i - width/2 for i in x], worst_model_mae, width,
               label=f'{model_name} Model', color=DMH_COLORS['primary_blue'], alpha=0.8)
        ax2.bar([i + width/2 for i in x], worst_baseline_mae, width,
               label='120mo Fixed Window', color=DMH_COLORS['primary_red'], alpha=0.8)
        
        ax2.set_title('Worst Performing Portfolios (Highest MAE)', fontweight='bold')
        ax2.set_ylabel('Mean Absolute Error (%)')
        ax2.set_xticks(x)
        ax2.set_xticklabels([p.replace('_', ' ') for p in worst_portfolios], rotation=45, ha='right')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add improvement percentages
        for i, (model_mae_val, baseline_mae_val) in enumerate(zip(worst_model_mae, worst_baseline_mae)):
            improvement = ((baseline_mae_val - model_mae_val) / baseline_mae_val) * 100
            ax2.text(i, max(model_mae_val, baseline_mae_val) + 0.05, f'{improvement:+.1f}%',
                    ha='center', va='bottom', fontsize=8, fontweight='bold',
                    color=DMH_COLORS['secondary_green'] if improvement > 0 else DMH_COLORS['primary_red'])
        
        plt.suptitle(f'Portfolio MAE Comparison: {model_name} vs 120mo Fixed Window', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'portfolio_mae_summary_comparison.pdf', dpi=300, bbox_inches='tight')
        plt.close()

    def save_results(self):
        """Save all results"""
        self.logger.info("Saving results...")

        # Save main results
        with open(OUTPUT_DIR / 'economic_evaluation_results.pkl', 'wb') as f:
            pickle.dump({
                'return_predictions': self.return_predictions,
                'ensemble_results': self.ensemble_results,
                'comparison_results': self.comparison_results
            }, f)

        # Save detailed results for each model
        for model_key, results in self.comparison_results.items():
            if 'detailed_results' in results:
                detailed_df = results['detailed_results']
                detailed_df.to_csv(OUTPUT_DIR / f'{model_key}_detailed_predictions.csv', index=False)

        self.logger.info(" Results saved")

    def generate_final_report(self, tables_results: Dict):
        """Generate comprehensive final report"""

        print("\n" + "="*100)
        print("DMH-FF5 PHASE 2B: ECONOMIC VALUE ASSESSMENT - RETURN PREDICTION EVALUATION")
        print("="*100)
        print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Methodology: ML Window Predictions → FF5 Return Predictions → Economic Evaluation")
        print(f"Baseline: {BEST_FIXED_WINDOW}-month Fixed Window")

        performance_df = tables_results['performance_table']

        # Overall Summary
        print(f"\nOVERALL PERFORMANCE SUMMARY:")
        print(f"{'='*90}")
        print(f"Models Evaluated: {len(performance_df)}")
        print(f"Best Performing Model: {tables_results['best_overall']['Model Name'] if tables_results['best_overall'] is not None else 'N/A'}")

        if tables_results['best_overall'] is not None:
            best = tables_results['best_overall']
            print(f"  • MAE: {best['MAE (%)']:.3f}%")
            print(f"  • Out-of-Sample R²: {best['Out-of-Sample R²']:.4f}")
            print(f"  • Correlation: {best['Correlation']:.3f}")
            if pd.notna(best.get('MAE Improvement vs Baseline (%)', np.nan)):
                print(f"  • MAE Improvement vs Baseline: {best['MAE Improvement vs Baseline (%)']:+.3f}%")
            if pd.notna(best.get('Statistically Significant', False)):
                print(f"  • Statistically Significant: {'Yes' if best['Statistically Significant'] else 'No'}")

        # Model Type Comparison
        print(f"\nMODEL TYPE COMPARISON:")
        print(f"{'='*90}")

        if tables_results['best_macro'] is not None:
            macro = tables_results['best_macro']
            print(f"Best Macro Model: {macro['Model Name']}")
            print(f"  • MAE: {macro['MAE (%)']:.3f}%")
            print(f"  • R²: {macro['Out-of-Sample R²']:.4f}")
            print(f"  • Correlation: {macro['Correlation']:.3f}")

        if tables_results['best_portfolio'] is not None:
            portfolio = tables_results['best_portfolio']
            print(f"Best Portfolio-Aware Model: {portfolio['Model Name']}")
            print(f"  • MAE: {portfolio['MAE (%)']:.3f}%")
            print(f"  • R²: {portfolio['Out-of-Sample R²']:.4f}")
            print(f"  • Correlation: {portfolio['Correlation']:.3f}")

        # Top 5 Models
        print(f"\nTOP 5 PERFORMING MODELS:")
        print(f"{'='*90}")
        print(f"{'Rank':<4} {'Model':<25} {'MAE (%)':<10} {'R²':<8} {'Correlation':<12} {'Improvement':<12}")
        print("-"*90)

        for i, (_, row) in enumerate(performance_df.head(5).iterrows()):
            rank = i + 1
            model_name = f"{row['Model Name']}"[:24]
            mae = row['MAE (%)']
            r2 = row['Out-of-Sample R²']
            corr = row['Correlation']
            improvement = row.get('MAE Improvement vs Baseline (%)', np.nan)

            if pd.notna(improvement):
                print(f"{rank:<4} {model_name:<25} {mae:<10.3f} {r2:<8.4f} {corr:<12.3f} {improvement:>+10.3f}%")
            else:
                print(f"{rank:<4} {model_name:<25} {mae:<10.3f} {r2:<8.4f} {corr:<12.3f} {'(Baseline)':>12}")

        # Portfolio Classification Analysis
        print(f"\nPORTFOLIO CLASSIFICATION ANALYSIS:")
        print(f"{'='*90}")

        # Find models with both problematic and well-explained data
        classification_models = performance_df[
            performance_df['Problematic Portfolios MAE (%)'].notna() &
            performance_df['Well Explained Portfolios MAE (%)'].notna()
        ].head(5)

        if len(classification_models) > 0:
            print(f"{'Model':<25} {'Problematic (%)':<15} {'Well-Explained (%)':<18} {'Difference':<12}")
            print("-"*75)

            for _, row in classification_models.iterrows():
                model_name = row['Model Name'][:24]
                prob_mae = row['Problematic Portfolios MAE (%)']
                well_mae = row['Well Explained Portfolios MAE (%)']
                difference = prob_mae - well_mae

                print(f"{model_name:<25} {prob_mae:<15.3f} {well_mae:<18.3f} {difference:>+10.3f}")

        # Statistical Significance
        print(f"\nSTATISTICAL SIGNIFICANCE ANALYSIS:")
        print(f"{'='*90}")

        significant_models = performance_df[
            performance_df['Statistically Significant'] == True
        ]

        if len(significant_models) > 0:
            print(f"Statistically Significant Models: {len(significant_models)}")
            print(f"{'Model':<25} {'DM Statistic':<15} {'P-Value':<12} {'Sharpe Improvement':<18}")
            print("-"*75)

            for _, row in significant_models.head(5).iterrows():
                model_name = row['Model Name'][:24]
                dm_stat = row.get('DM Test Statistic', np.nan)
                p_val = row.get('DM P-Value', np.nan)
                sharpe_imp = row.get('Sharpe Improvement vs Baseline', np.nan)

                print(f"{model_name:<25} {dm_stat:<15.3f} {p_val:<12.4f} {sharpe_imp:>+16.3f}")
        else:
            print("No statistically significant improvements found.")



        # Key Findings
        print(f"\nKEY FINDINGS:")
        print(f"{'='*90}")

        # Find best improvement
        improvements = performance_df['MAE Improvement vs Baseline (%)'].dropna()
        if len(improvements) > 0:
            best_improvement = improvements.max()
            worst_improvement = improvements.min()

            print(f"• Best MAE improvement vs {BEST_FIXED_WINDOW}mo baseline: {best_improvement:+.3f}%")
            print(f"• Worst MAE improvement vs {BEST_FIXED_WINDOW}mo baseline: {worst_improvement:+.3f}%")
            print(f"• Average improvement: {improvements.mean():+.3f}%")

        # R² analysis
        r2_values = performance_df['Out-of-Sample R²'].dropna()
        if len(r2_values) > 0:
            positive_r2 = (r2_values > 0).sum()
            print(f"• Models with positive out-of-sample R²: {positive_r2}/{len(r2_values)}")
            print(f"• Best out-of-sample R²: {r2_values.max():.4f}")

        # Ensemble performance
        ensemble_models = performance_df[performance_df['Model Name'].str.contains('ensemble', case=False)]
        if len(ensemble_models) > 0:
            best_ensemble = ensemble_models.iloc[0]
            print(f"• Best ensemble model: {best_ensemble['Model Name']}")
            print(f"  - MAE: {best_ensemble['MAE (%)']:.3f}%")
            print(f"  - Improvement vs baseline: {best_ensemble.get('MAE Improvement vs Baseline (%)', np.nan):+.3f}%")

        print(f"\n DIAGNOSTIC ANALYSIS:")
        print(f"{'='*90}")
        
        baseline_mae = performance_df[performance_df['Model Name'].str.contains('120Mo Fixed', case=False, na=False)]['MAE (%)'].iloc[0] if len(performance_df[performance_df['Model Name'].str.contains('120Mo Fixed', case=False, na=False)]) > 0 else np.nan
        ml_models = performance_df[~performance_df['Model Name'].str.contains('120Mo Fixed|Baseline', case=False, na=False)]
        
        if len(ml_models) > 0 and pd.notna(baseline_mae):
            best_ml_mae = ml_models['MAE (%)'].min()
            worst_ml_mae = ml_models['MAE (%)'].max()
            
            print(f"• Baseline (120mo fixed) MAE: {baseline_mae:.3f}%")
            print(f"• Best ML model MAE: {best_ml_mae:.3f}% (difference: {best_ml_mae - baseline_mae:+.3f}%)")
            print(f"• Worst ML model MAE: {worst_ml_mae:.3f}% (difference: {worst_ml_mae - baseline_mae:+.3f}%)")
            print(f"• Average ML model underperformance: {(ml_models['MAE (%)'] - baseline_mae).mean():+.3f}%")
            
            print(f"• This suggests ML window predictions may not translate to better return predictions")
            print(f"• Possible causes: (1) 120mo window is near-optimal, (2) conversion methodology issues, (3) market conditions")

        print(f"\n ECONOMIC SIGNIFICANCE ASSESSMENT:")
        print(f"{'='*90}")

        if len(improvements) > 0:
            positive_improvements = (improvements > 0).sum()

            if improvements.mean() > 0.1:
                print(" STRONG ECONOMIC SIGNIFICANCE: Average improvement > 0.1%")
            elif improvements.mean() > 0.05:
                print(" MODERATE ECONOMIC SIGNIFICANCE: Average improvement > 0.05%")
            elif improvements.mean() > 0:
                print(" MARGINAL ECONOMIC SIGNIFICANCE: Positive but small improvements")
            else:
                print(" NO ECONOMIC SIGNIFICANCE: No meaningful improvements")
                print("   This indicates that ML-predicted windows do not improve portfolio return predictions")
                print("   over the 120-month fixed window baseline in this evaluation period.")

            print(f"• {positive_improvements}/{len(improvements)} models show positive improvement")
            print(f"• {len(significant_models)}/{len(performance_df)} models are statistically significant")

        print(f"\n GENERATED OUTPUTS:")
        print(f"{'='*90}")
        print("• model_performance_comparison.csv - Complete performance comparison")
        print("• macro_model_performance.csv - Macro model results")
        print("• portfolio_aware_model_performance.csv - Portfolio-aware model results")
        print("• economic_evaluation_results.png - Main performance visualization")
        print("• detailed_statistical_analysis.png - Statistical analysis charts")
        print("• economic_evaluation_results.pkl - Complete results for further analysis")
        print("• [model_name]_detailed_predictions.csv - Detailed predictions for each model")

        print(f"\n METHODOLOGY INSIGHTS:")
        print(f"{'='*90}")
        
        # Add insights about window prediction behavior
        all_ml_models = [key for key in self.comparison_results.keys() if 'baseline' not in key.lower()]
        if all_ml_models:
            print("• Window Prediction Behavior Analysis:")
            for model_key in all_ml_models[:3]:  # Show first 3 models as examples
                if 'window_statistics' in self.comparison_results[model_key]:
                    ws = self.comparison_results[model_key]['window_statistics']
                    if ws:
                        model_name = self.comparison_results[model_key]['model_name']
                        print(f"  - {model_name}: Mean window = {ws['mean_predicted_window']:.1f} months "
                              f"(Range: {ws['min_predicted_window']:.0f}-{ws['max_predicted_window']:.0f})")
            
            print(f"• The 120-month baseline represents a strong benchmark in this evaluation period")
            print(f"• ML models may be overfitting to recent patterns that don't generalize to return prediction")
            print(f"• Alternative evaluation metrics (e.g., portfolio construction) might show different results")

    def run_complete_assessment(self):
        """Run complete economic assessment"""

        try:
            print(" Starting Economic Value Assessment...")

            # Load data
            self.load_ml_predictions()
            self.load_supporting_data()
            self.load_coefficient_cache()

            # Run evaluation
            self.run_complete_evaluation()

            # Create performance tables
            tables_results = self.create_performance_tables()

            # Create visualizations
            self.create_visualizations(tables_results)
            
            # Create portfolio-specific MAE analysis
            self.create_portfolio_mae_analysis(tables_results)

            # Save results
            self.save_results()

            # Generate final report
            self.generate_final_report(tables_results)

            print(" Economic Value Assessment completed successfully!")

        except Exception as e:
            self.logger.error(f"Assessment failed: {e}")
            import traceback
            traceback.print_exc()
            raise

if __name__ == "__main__":
    assessor = EconomicValueAssessment()
    assessor.run_complete_assessment()
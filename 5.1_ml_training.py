#!/usr/bin/env python3
"""
gkx 2020 methodology implementation for ff5 dynamic window prediction
annual rolling window validation with proper train/validation/test splits
optimized for gpu with enhanced ets time series and feature importance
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
from typing import Dict, List, Tuple, Optional, Union, Any
import pickle
from tqdm import tqdm
import time


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import lightgbm as lgb
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor


from statsmodels.tsa.exponential_smoothing.ets import ETSModel


import shap
try:
    from sklearn.inspection import permutation_importance
except ImportError:
    permutation_importance = None


from torch.cuda.amp import autocast, GradScaler


warnings.filterwarnings('ignore')
import os
os.environ['PYTHONHASHSEED'] = '42'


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


OUTPUT_DIR = Path('phase2a_gkx_results')
OUTPUT_DIR.mkdir(exist_ok=True)


ML_DATA_DIR = Path('ml_data')
LOOKBACK_RESULTS_1M = Path('look_back_analysis_1month')


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_GPU = torch.cuda.is_available()


VALID_WINDOW_SIZES = [9, 12, 18, 24, 36, 48, 60, 72, 84, 96, 108, 120]

if USE_GPU:
    print(f"Using device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory // 1024**3} GB")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

# Training Configuration
INITIAL_TRAIN_START = '1973-12-31'  
INITIAL_TRAIN_END = '1988-12-31'    # 15 years initial training (approx. 30%)
VALIDATION_PERIOD_YEARS = 1        # 10-year validation window (approx. 20%)

# Test mode configuration 
TEST_MODE = False  # Set to True for faster testing with smaller date range

if TEST_MODE:
    TEST_START_YEAR = 2022          
    TEST_END_YEAR = 2023
    print("TEST MODE: Using reduced date range (2020-2023) for quick validation")
else:
    TEST_START_YEAR = 1990          # Full range
    TEST_END_YEAR = 2023

RANDOM_SEED = 42

PROBLEMATIC_PORTFOLIOS = [
    'Small_S1B1',  # Microcap extreme growth (WORST)
    'Small_S1I5',  # Microcap high investment (WORST)
    'Small_O1I4',  # Small low-OP + high-Inv (WORST)
    'Small_B1O1',  # Small low-B/M + low-OP (BAD)
    'Small_B1I4'   # Small low-B/M + high-Inv (BAD)
]

WELL_EXPLAINED_PORTFOLIOS = [
    'Small_S1O5',  # Microcap high profitability
    'Small_O4I1',  # Small high-OP + low-Inv
    'Big_O4I1',    # Big high-OP + low-Inv
    'Big_S5O5',    # Big stocks high profitability
    'Small_S1I1'   # Microcap low investment
]

# Set all random seeds
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if USE_GPU:
    torch.cuda.manual_seed(RANDOM_SEED)
    torch.cuda.manual_seed_all(RANDOM_SEED)

MODEL_CONFIGS = {
    'elasticnet': {
        'alpha': 0.01,
        'l1_ratio': 0.5,
        'max_iter': 5000,
        'random_state': RANDOM_SEED,
        'selection': 'random'  
    },
    'lightgbm': {
        'objective': 'regression',
        'metric': 'mae',
        'boosting_type': 'gbdt',
        'num_leaves': 127,  
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'random_state': RANDOM_SEED,
        'device': 'gpu' if USE_GPU else 'cpu',
        'gpu_platform_id': 0,
        'gpu_device_id': 0,
        'gpu_use_dp': False,
        'max_bin': 255,
        'num_boost_round': 200,  
        'force_col_wise': True  
    },

    'ets': {
        'error': 'add',          # Error component: additive
        'trend': 'add',          # Trend component: additive  
        'seasonal': 'add',       # Seasonal component: additive
        'seasonal_periods': 12,  # Monthly seasonality
        'damped_trend': True,    # Damped trend for stability
        'initialization_method': 'estimated',
        'optimized': True        # Use optimization for parameters
    },
    'random_forest': {
        'n_estimators': 300,  
        'max_depth': 15,      
        'min_samples_split': 10,
        'min_samples_leaf': 5,
        'max_features': 'sqrt',
        'bootstrap': True,
        'random_state': RANDOM_SEED,
        'n_jobs': -1
    }
}

class ETSWrapper:
    """ETS (Exponential Smoothing State Space) model wrapper for time series forecasting"""
    
    def __init__(self, **config):
        """Initialize ETS model with configuration parameters"""
        self.config = config
        self.model = None
        self.fitted_model = None
        self.training_data = None
        self.training_dates = None
        
    def fit(self, time_series: pd.Series):
        """
        Fit ETS model to time series data
        
        Args:
            time_series: pandas Series with datetime index and optimal_window values
        """
        try:
            # Store training data for later use
            self.training_data = time_series.copy()
            self.training_dates = time_series.index
            
            # Create and fit ETS model
            self.model = ETSModel(
                endog=time_series.values,
                error=self.config.get('error', 'add'),
                trend=self.config.get('trend', 'add'),
                seasonal=self.config.get('seasonal', 'add'),
                seasonal_periods=self.config.get('seasonal_periods', 12),
                damped_trend=self.config.get('damped_trend', True),
                initialization_method=self.config.get('initialization_method', 'estimated')
            )
            
            # Fit the model
            self.fitted_model = self.model.fit(
                optimized=self.config.get('optimized', True),
                disp=False  # Suppress optimization output
            )
            
            return self
            
        except Exception as e:
            print(f"ETS fitting failed: {e}, using moving average fallback")
            self.fitted_model = 'moving_average_fallback'
            return self
    
    def predict(self, steps: int = 1) -> np.ndarray:
        """
        Make predictions for specified number of steps
        
        Args:
            steps: Number of time steps to predict
            
        Returns:
            Array of predictions
        """
        try:
            if self.fitted_model == 'moving_average_fallback':
                # Simple moving average fallback
                if len(self.training_data) >= 12:
                    prediction = self.training_data.tail(12).mean()
                else:
                    prediction = self.training_data.mean()
                return np.array([prediction] * steps)
            
            elif self.fitted_model is not None:
                # Use fitted ETS model
                forecast = self.fitted_model.forecast(steps=steps)
                return forecast
            else:
                raise ValueError("Model not fitted")
                
        except Exception as e:
            print(f"ETS prediction failed: {e}, using last value fallback")
            last_value = self.training_data.iloc[-1] if len(self.training_data) > 0 else 24.0
            return np.array([last_value] * steps)
    
    def get_training_performance(self) -> Dict:
        """Get training performance metrics"""
        if self.fitted_model == 'moving_average_fallback':
            return {'method': 'moving_average', 'aic': np.nan, 'bic': np.nan}
        elif self.fitted_model is not None:
            try:
                return {
                    'method': 'ets',
                    'aic': self.fitted_model.aic,
                    'bic': self.fitted_model.bic,
                    'loglikelihood': self.fitted_model.llf
                }
            except:
                return {'method': 'ets', 'aic': np.nan, 'bic': np.nan}
        else:
            return {'method': 'unfitted', 'aic': np.nan, 'bic': np.nan}

class StandardizedFeatureScaler:
    """Standardized feature scaling for consistent preprocessing across all models"""
    
    def __init__(self, scaler_type: str = 'robust'):
        """
        Initialize scaler
        Args:
            scaler_type: 'robust' (default) or 'standard'
        """
        if scaler_type == 'robust':
            self.scaler = RobustScaler()
        elif scaler_type == 'standard':
            self.scaler = StandardScaler()
        else:
            raise ValueError(f"Unknown scaler type: {scaler_type}")
        
        self.is_fitted = False
    
    def fit(self, X: np.ndarray) -> 'StandardizedFeatureScaler':
        """Fit the scaler to training data"""
        self.scaler.fit(X)
        self.is_fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform data using fitted scaler"""
        if not self.is_fitted:
            raise ValueError("Scaler must be fitted before transform")
        return self.scaler.transform(X)
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit scaler and transform data in one step"""
        return self.fit(X).transform(X)
    
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Inverse transform scaled data"""
        if not self.is_fitted:
            raise ValueError("Scaler must be fitted before inverse_transform")
        return self.scaler.inverse_transform(X)

def round_to_nearest_integer(predictions: np.ndarray) -> np.ndarray:
    """Round continuous predictions to nearest integer"""
    return np.round(predictions).astype(int)

def constrain_to_valid_window_range(predictions: np.ndarray) -> np.ndarray:
    """Constrain predictions to valid window range [9, 120] months"""
    return np.clip(predictions, 9, 120)

def should_generate_training_plots(year: int) -> bool:
    """Determine if we should generate training loss plots for this year (once per decade)"""
    return year % 10 == 0

def plot_training_curves(train_losses: List[float], val_losses: List[float], 
                        model_name: str, model_type: str, year: int, 
                        output_dir: Path) -> None:
    """Create individual high-quality PDF training curve plots"""
    
    plt.figure(figsize=(12, 8))
    epochs = range(1, len(train_losses) + 1)
    
    plt.plot(epochs, train_losses, label='Training Loss', linewidth=3, 
             color=DMH_COLORS['primary_blue'])
    plt.plot(epochs, val_losses, label='Validation Loss', linewidth=3, 
             color=DMH_COLORS['primary_red'])
    
    plt.title(f'{model_name.title()} Training Curves - {model_type.title()} Model ({year})', 
              fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MAE)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add early stopping point if validation loss starts increasing
    if len(val_losses) > 10:
        min_val_idx = np.argmin(val_losses)
        if min_val_idx < len(val_losses) - 5:  # Early stopping occurred
            plt.axvline(x=min_val_idx + 1, color=DMH_COLORS['secondary_green'], 
                       linestyle='--', linewidth=2, alpha=0.8, 
                       label=f'Best Validation (Epoch {min_val_idx + 1})')
            plt.legend()
    
    plt.tight_layout()
    
    # Save plot
    filename = f'{model_name}_{model_type}_training_curves_{year}.pdf'
    plt.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   Saved training curves: {filename}")

class GPUOptimizedElasticNet(nn.Module):
    """GPU-optimized ElasticNet with enhanced regularization"""
    def __init__(self, input_size: int, alpha: float = 0.01, l1_ratio: float = 0.5):
        super(GPUOptimizedElasticNet, self).__init__()
        self.linear = nn.Linear(input_size, 1)
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        
        # Enhanced initialization
        nn.init.xavier_normal_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        
    def forward(self, x):
        return self.linear(x).squeeze()
    
    def elastic_net_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Enhanced ElasticNet loss with numerical stability"""
        mse_loss = nn.MSELoss()(predictions, targets)
        
        # L1 and L2 regularization
        l1_reg = torch.sum(torch.abs(self.linear.weight))
        l2_reg = torch.sum(self.linear.weight ** 2)
        
        # Combined penalty with numerical stability
        elastic_penalty = self.alpha * (
            self.l1_ratio * l1_reg + 
            (1 - self.l1_ratio) * l2_reg
        )
        
        return mse_loss + elastic_penalty

class GKXMethodologyTrainer:
    """main training class implementing gkx 2020 methodology"""
    
    def __init__(self):
        self.setup_logging()
        

        self.macro_dataset = None
        self.portfolio_aware_dataset = None
        self.macro_feature_columns = None
        self.portfolio_feature_columns = None
        

        self.annual_results = {}
        self.trained_models = {}
        self.feature_importance_results = {}
        self.portfolio_tracking_results = {}
        

        self.learning_progress = {
            'macro': {},
            'portfolio_aware': {}
        }
        

        self.scalers = {}
        

        self.training_times = {}
        self.validation_scores = {}
        
    def setup_logging(self):
        """enhanced logging setup"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(OUTPUT_DIR / 'gkx_methodology_training.log'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def load_data(self):
        """Load ML datasets from 4_ml_dataset_pull.py output - SIMPLIFIED"""
        self.logger.info("Loading ML datasets from 4_ml_dataset_pull.py output...")
        
        # Check required data files exist
        macro_path = ML_DATA_DIR / 'macro_model_dataset.csv'
        portfolio_path = ML_DATA_DIR / 'portfolio_aware_dataset.csv'
        
        if not macro_path.exists():
            raise FileNotFoundError(
                f" CRITICAL: Macro dataset missing at {macro_path}\n"
                f"Please run 4_ml_dataset_pull.py first to generate ML datasets."
            )
            
        if not portfolio_path.exists():
            raise FileNotFoundError(
                f" CRITICAL: Portfolio-aware dataset missing at {portfolio_path}\n"
                f"Please run 4_ml_dataset_pull.py first to generate ML datasets."
            )
        
        # Load macro model dataset 
        self.macro_dataset = pd.read_csv(macro_path)
        self.macro_dataset['date'] = pd.to_datetime(self.macro_dataset['date'])
        
        # Load portfolio-aware model dataset (26 features: 16 macro + 6 portfolio + 4 oracle time series + optimal_window target + portfolio info)
        self.portfolio_aware_dataset = pd.read_csv(portfolio_path)
        self.portfolio_aware_dataset['date'] = pd.to_datetime(self.portfolio_aware_dataset['date'])
        
        # Extract feature columns (exclude 'date', 'portfolio', 'optimal_window')
        macro_feature_cols = [col for col in self.macro_dataset.columns if col not in ['date', 'optimal_window']]
        portfolio_feature_cols = [col for col in self.portfolio_aware_dataset.columns 
                                 if col not in ['date', 'portfolio', 'optimal_window']]
        
        # Store both feature column lists
        self.macro_feature_columns = macro_feature_cols
        self.portfolio_feature_columns = portfolio_feature_cols
        
        self.logger.info("ML datasets loaded and validated successfully")
    
    def _validate_data_quality(self):
        """Validate the loaded ML datasets"""
        
        # Check macro dataset
        macro_missing = self.macro_dataset.isnull().sum().sum()
        if macro_missing > 0:
            self.logger.warning(f"Macro dataset has {macro_missing} missing values")
        
        # Check portfolio dataset
        portfolio_missing = self.portfolio_aware_dataset.isnull().sum().sum()
        if portfolio_missing > 0:
            self.logger.warning(f"Portfolio dataset has {portfolio_missing} missing values")
        
        # Check target variable ranges
        macro_windows = self.macro_dataset['optimal_window']
        portfolio_windows = self.portfolio_aware_dataset['optimal_window']
        
        self.logger.info(f"Target variable ranges:")
        self.logger.info(f"  Macro windows: {macro_windows.min():.0f} - {macro_windows.max():.0f} months")
        self.logger.info(f"  Portfolio windows: {portfolio_windows.min():.0f} - {portfolio_windows.max():.0f} months")
        
        # Check for reasonable window values
        if macro_windows.min() < 6 or macro_windows.max() > 180:
            self.logger.warning(f"Macro optimal windows outside expected range (6-180 months)")
        if portfolio_windows.min() < 6 or portfolio_windows.max() > 180:
            self.logger.warning(f"Portfolio optimal windows outside expected range (6-180 months)")
        
        # Check unique portfolios
        unique_portfolios = self.portfolio_aware_dataset['portfolio'].nunique()
        self.logger.info(f"  Unique portfolios: {unique_portfolios}")
        
        # Check date ranges
        macro_date_range = (self.macro_dataset['date'].max() - self.macro_dataset['date'].min()).days
        portfolio_date_range = (self.portfolio_aware_dataset['date'].max() - self.portfolio_aware_dataset['date'].min()).days
        self.logger.info(f"  Macro date span: {macro_date_range} days")
        self.logger.info(f"  Portfolio date span: {portfolio_date_range} days")
    
    def generate_gkx_periods(self) -> List[Dict]:
        """Generate annual training periods following GKX 2020 methodolog of rolling windows"""
        periods = []
        
        for test_year in range(TEST_START_YEAR, TEST_END_YEAR + 1):
            # Calculate training period (expanding window)
            train_start = pd.to_datetime(INITIAL_TRAIN_START)
            train_end = pd.to_datetime(f'{test_year - VALIDATION_PERIOD_YEARS - 1}-12-31')
            
            # Calculate validation period (1-year rolling window)
            val_start = pd.to_datetime(f'{test_year - VALIDATION_PERIOD_YEARS}-01-01')
            val_end = pd.to_datetime(f'{test_year - 1}-12-31')
            
            # Test period (single year)
            test_start = pd.to_datetime(f'{test_year}-01-01')
            test_end = pd.to_datetime(f'{test_year}-12-31')
            
            # Ensure we have sufficient training data
            if (train_end - train_start).days < 365 * 10:  # Minimum 10 years
                continue
            
            periods.append({
                'test_year': test_year,
                'train_start': train_start,
                'train_end': train_end,
                'val_start': val_start,
                'val_end': val_end,
                'test_start': test_start,
                'test_end': test_end
            })
        
        self.logger.info(f"Generated {len(periods)} annual periods following GKX methodology")
        return periods
        
    def prepare_data_splits(self, dataset: pd.DataFrame, period: Dict, 
                           model_type: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, 
                                                   np.ndarray, np.ndarray, np.ndarray,
                                                   np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Prepare train/validation/test splits with proper portfolio handling"""
        
        # Extract periods
        train_data = dataset[
            (dataset['date'] >= period['train_start']) & 
            (dataset['date'] <= period['train_end'])
        ].copy()
        
        val_data = dataset[
            (dataset['date'] >= period['val_start']) & 
            (dataset['date'] <= period['val_end'])
        ].copy()
        
        test_data = dataset[
            (dataset['date'] >= period['test_start']) & 
            (dataset['date'] <= period['test_end'])
        ].copy()
        
        if len(train_data) == 0 or len(val_data) == 0 or len(test_data) == 0:
            return None, None, None, None, None, None, None, None, None, None
        
        # Prepare features and targets based on model type
        if model_type == 'macro':
            feature_cols = self.macro_feature_columns
            # Macro model: direct extraction
            X_train = train_data[feature_cols].values
            y_train = train_data['optimal_window'].values
            dates_train = train_data['date'].values
            
            X_val = val_data[feature_cols].values
            y_val = val_data['optimal_window'].values
            dates_val = val_data['date'].values
            
            X_test = test_data[feature_cols].values
            y_test = test_data['optimal_window'].values
            # For macro model, no portfolio info
            portfolios_test = None
            dates_test = test_data['date'].values
            
        else:  # portfolio_aware
            feature_cols = self.portfolio_feature_columns
            # Portfolio-aware: Keep individual portfolio-date observations with attribution
            X_train = train_data[feature_cols].values
            y_train = train_data['optimal_window'].values
            dates_train = train_data['date'].values
            
            X_val = val_data[feature_cols].values
            y_val = val_data['optimal_window'].values
            dates_val = val_data['date'].values
            
            X_test = test_data[feature_cols].values
            y_test = test_data['optimal_window'].values
            portfolios_test = test_data['portfolio'].values
            dates_test = test_data['date'].values
        
        return X_train, y_train, dates_train, X_val, y_val, dates_val, X_test, y_test, portfolios_test, dates_test
    
    def train_enhanced_elasticnet(self, X_train: np.ndarray, y_train: np.ndarray,
                                 X_val: np.ndarray, y_val: np.ndarray, 
                                 year: int = None, model_type: str = None) -> GPUOptimizedElasticNet:
        """Train GPU-optimized ElasticNet with validation"""
        
        scaler = StandardizedFeatureScaler('robust')
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train_scaled).to(DEVICE)
        y_train_tensor = torch.FloatTensor(y_train).to(DEVICE)
        X_val_tensor = torch.FloatTensor(X_val_scaled).to(DEVICE)
        y_val_tensor = torch.FloatTensor(y_val).to(DEVICE)
        
        # Initialize model
        model = GPUOptimizedElasticNet(
            input_size=X_train.shape[1],
            alpha=MODEL_CONFIGS['elasticnet']['alpha'],
            l1_ratio=MODEL_CONFIGS['elasticnet']['l1_ratio']
        ).to(DEVICE)
        
        # Optimizer with weight decay
        optimizer = optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=50, factor=0.5)
        scaler_amp = GradScaler()
        
        # Training with validation monitoring
        model.train()
        best_val_loss = float('inf')
        patience_counter = 0
        max_patience = 100
        
        # Loss tracking for plotting
        train_losses = []
        val_losses = []
        should_plot = year is not None and should_generate_training_plots(year)
        
        if should_plot:
            print(f"   Will generate training curves for ElasticNet {model_type} model ({year})")
        
        for epoch in range(MODEL_CONFIGS['elasticnet']['max_iter']):
            # Training step
            optimizer.zero_grad()
            
            with autocast():
                train_pred = model(X_train_tensor)
                train_loss = model.elastic_net_loss(train_pred, y_train_tensor)
            
            scaler_amp.scale(train_loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()
            
            # Validation step
            if epoch % 10 == 0:
                model.eval()
                with torch.no_grad():
                    val_pred = model(X_val_tensor)
                    val_loss = nn.MSELoss()(val_pred, y_val_tensor)
                
                scheduler.step(val_loss)
                
                # Track losses for plotting
                if should_plot:
                    train_losses.append(float(train_loss.cpu()))
                    val_losses.append(float(val_loss.cpu()))
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= max_patience:
                    break
                
                model.train()
        
        # Generate training curve plot if requested
        if should_plot and len(train_losses) > 5:
            plot_training_curves(train_losses, val_losses, 'elasticnet', model_type, year, OUTPUT_DIR)
        
        model.eval()
        model.scaler = scaler
        return model
    
    def train_enhanced_lightgbm(self, X_train: np.ndarray, y_train: np.ndarray,
                               X_val: np.ndarray, y_val: np.ndarray, model_type: str,
                               year: int = None) -> lgb.Booster:
        """Train LightGBM with enhanced GPU acceleration and validation"""
        
        # Get correct feature names
        if model_type == 'macro':
            feature_names = self.macro_feature_columns
        else:
            feature_names = self.portfolio_feature_columns
        
        # Create datasets with proper feature names
        train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        # Setup evaluation result tracking
        evals_result = {}
        should_plot = year is not None and should_generate_training_plots(year)
        
        if should_plot:
            print(f"  Will generate training curves for LightGBM {model_type} model ({year})")
        
        # Prepare callbacks
        callbacks = [
            lgb.early_stopping(stopping_rounds=100, verbose=False),
            lgb.log_evaluation(period=0)  # Suppress verbose output
        ]
        
        if should_plot:
            callbacks.append(lgb.record_evaluation(evals_result))
        
        # Train with early stopping
        model = lgb.train(
            params=MODEL_CONFIGS['lightgbm'],
            train_set=train_data,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'valid'],
            callbacks=callbacks
        )
        
        # Generate training curve plot if requested
        if should_plot and evals_result:
            train_losses = evals_result['train']['l1']  # MAE losses
            val_losses = evals_result['valid']['l1']   # MAE losses
            if len(train_losses) > 5:
                plot_training_curves(train_losses, val_losses, 'lightgbm', model_type, year, OUTPUT_DIR)
        
        return model
    
    def create_baseline_predictor(self, dataset: pd.DataFrame, model_type: str) -> Dict:
        """Create baseline predictor using previous month's optimal window - NO FALLBACKS"""
        
        if model_type == 'macro':
            # For macro model, use overall optimal windows - REQUIRED
            oracle_path = LOOKBACK_RESULTS_1M / 'optimal_windows_overall.csv'
            if not oracle_path.exists():
                raise FileNotFoundError(
                    f" CRITICAL: Overall oracle data missing at {oracle_path}\n"
                    f"This file is REQUIRED for baseline comparison.\n"
                    f"Please run the lookback analysis first to generate oracle data."
                )
            
            oracle_data = pd.read_csv(oracle_path)
            oracle_data['date'] = pd.to_datetime(oracle_data['date'])
            oracle_data = oracle_data.set_index('date')
            
            return {
                'type': 'previous_month_oracle',
                'oracle_data': oracle_data,
                'method': 'overall'
            }
        else:
            # For portfolio-aware model, use per-portfolio time-series oracle
            oracle_path = LOOKBACK_RESULTS_1M / 'oracle_results_portfolio_specific.csv'
            if not oracle_path.exists():
                raise FileNotFoundError(
                    f" CRITICAL: Portfolio-specific oracle data missing at {oracle_path}\n"
                    f"This file is REQUIRED for portfolio-aware baseline comparison.\n"
                    f"Please run the lookback analysis first to generate per-portfolio oracle data."
                )
            
            oracle_data = pd.read_csv(oracle_path)
            oracle_data['date'] = pd.to_datetime(oracle_data['date'])
            # Keep as DataFrame with date column for easier filtering
            
            return {
                'type': 'previous_month_oracle_per_portfolio',
                'oracle_data': oracle_data,
                'method': 'per_portfolio'
            }
    
    def predict_baseline(self, baseline_predictor: Dict, eval_date: pd.Timestamp, 
                        portfolio: str = None) -> float:
        """Make baseline prediction using previous month's optimal window - NO FALLBACKS"""
        
        # Ensure eval_date is a pandas Timestamp
        eval_date = pd.to_datetime(eval_date)
        
        if baseline_predictor['type'] == 'previous_month_oracle':
            # Macro model - use overall oracle
            oracle_data = baseline_predictor['oracle_data']
            
            # Find previous month's optimal window
            prev_month = eval_date - pd.DateOffset(months=1)
            prev_month_end = prev_month + pd.offsets.MonthEnd(0)
            
            if prev_month_end in oracle_data.index:
                baseline_pred = float(oracle_data.loc[prev_month_end, 'optimal_window'])
                # Ensure baseline also uses integer window sizes
                return round_to_nearest_integer(np.array([baseline_pred]))[0]
            else:
                raise ValueError(
                    f" BASELINE ERROR: No oracle data for {prev_month_end.strftime('%Y-%m-%d')}\n"
                    f"Oracle data range: {oracle_data.index.min()} to {oracle_data.index.max()}\n"
                    f"Cannot proceed without baseline comparison data."
                )
                
        elif baseline_predictor['type'] == 'previous_month_oracle_per_portfolio':
            # Portfolio-aware model - use per-portfolio oracle
            oracle_data = baseline_predictor['oracle_data']
            
            prev_month = eval_date - pd.DateOffset(months=1)
            prev_month_end = prev_month + pd.offsets.MonthEnd(0)
            
            # Filter for specific portfolio and date - ensure date comparison is robust
            portfolio_oracle = oracle_data[
                (oracle_data['portfolio'] == portfolio) &
                (oracle_data['date'] == prev_month_end)
            ]
            
            if len(portfolio_oracle) > 0:
                baseline_pred = float(portfolio_oracle.iloc[0]['optimal_window'])
                # Ensure baseline also uses integer window sizes
                return round_to_nearest_integer(np.array([baseline_pred]))[0]
            else:
                raise ValueError(
                    f" BASELINE ERROR: No oracle data for portfolio '{portfolio}' on {prev_month_end.strftime('%Y-%m-%d')}\n"
                    f"Available portfolios: {sorted(oracle_data['portfolio'].unique())}\n"
                    f"Date range: {oracle_data['date'].min()} to {oracle_data['date'].max()}\n"
                    f"Cannot proceed without baseline comparison data."
                )
        else:
            raise ValueError(f"Unknown baseline predictor type: {baseline_predictor['type']}")
    
    def evaluate_baseline_performance(self, baseline_predictor: Dict, 
                                    dataset: pd.DataFrame, period: Dict, 
                                    model_type: str) -> Dict:
        """Evaluate baseline performance for comparison"""
        
        test_start = pd.to_datetime(f'{period["test_year"]}-01-01')
        test_end = pd.to_datetime(f'{period["test_year"]}-12-31')
        
        test_data = dataset[
            (dataset['date'] >= test_start) & 
            (dataset['date'] <= test_end)
        ].copy()
        
        if len(test_data) == 0:
            return {}
        
        predictions = []
        actuals = []
        test_dates = []
        portfolios = []
        
        for _, row in test_data.iterrows():
            eval_date = row['date']
            actual_window = row['optimal_window']
            
            try:
                if model_type == 'macro':
                    pred_window = self.predict_baseline(baseline_predictor, eval_date)
                else:
                    # Portfolio-aware model - use portfolio-specific baseline
                    portfolio = row.get('portfolio', 'Unknown')
                    pred_window = self.predict_baseline(baseline_predictor, eval_date, portfolio)
                
                predictions.append(pred_window)
                actuals.append(actual_window)
                test_dates.append(eval_date)
                
                # Store portfolio info for portfolio-aware models
                if model_type == 'portfolio_aware':
                    portfolios.append(portfolio)
                else:
                    portfolios.append(None)
                
            except ValueError as e:
                # Log the error but continue with other observations
                self.logger.warning(f"Baseline prediction failed for {eval_date}: {e}")
                continue
        
        if not predictions:
            self.logger.warning("No valid baseline predictions could be made")
            return {}
        
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        
        # Calculate metrics
        mae = mean_absolute_error(actuals, predictions)
        mse = mean_squared_error(actuals, predictions)
        
        result = {
            'predictions': predictions,
            'actual': actuals,
            'mae': mae,
            'mse': mse,
            'method': baseline_predictor['method'],
            'n_predictions': len(predictions),
            'test_dates': np.array(test_dates)
        }
        
        # Add portfolio info for portfolio-aware models
        if model_type == 'portfolio_aware':
            result['portfolios'] = np.array(portfolios)
        
        return result
    
    def train_ets(self, y_train: np.ndarray, dates_train: np.ndarray, 
                  y_val: np.ndarray, dates_val: np.ndarray, model_type: str) -> ETSWrapper:
        
        # ETS uses ALL available data up to test period (combine train + validation)
        combined_y = np.concatenate([y_train, y_val])
        combined_dates = np.concatenate([dates_train, dates_val])
        
        # Sort by date to ensure temporal order
        sort_idx = np.argsort(combined_dates)
        combined_y = combined_y[sort_idx]
        combined_dates = combined_dates[sort_idx]
        
        # Convert to pandas datetime if needed
        if not isinstance(combined_dates[0], pd.Timestamp):
            combined_dates = pd.to_datetime(combined_dates)
        
        # Create time series with monthly frequency
        try:
            # Create a proper time series with regular monthly frequency
            date_range = pd.date_range(start=combined_dates[0], end=combined_dates[-1], freq='M')
            
            # Map data to monthly endpoints
            time_series_data = []
            time_series_index = []
            
            for date in date_range:
                # Find closest data point to this month-end
                closest_idx = np.argmin(np.abs(combined_dates - date))
                time_series_data.append(combined_y[closest_idx])
                time_series_index.append(date)
            
            # Create pandas Series
            time_series = pd.Series(data=time_series_data, index=pd.DatetimeIndex(time_series_index))
            
            # Remove duplicates and ensure monotonic index
            time_series = time_series[~time_series.index.duplicated(keep='first')]
            time_series = time_series.sort_index()
            
        except Exception as e:
            # Fallback: use raw data as-is
            print(f"Time series preparation failed: {e}, using raw data")
            time_series = pd.Series(data=combined_y, index=combined_dates)
            time_series = time_series[~time_series.index.duplicated(keep='first')]
            time_series = time_series.sort_index()
        
        # Ensure minimum data length for ETS
        if len(time_series) < 24:  # Need at least 2 years of monthly data
            print(f"Warning: Only {len(time_series)} time points available for ETS. Adding padding.")
            # Pad with median value if insufficient data
            median_value = time_series.median()
            needed_points = 24 - len(time_series)
            
            # Add points before the first date
            start_date = time_series.index[0]
            padding_dates = pd.date_range(end=start_date - pd.DateOffset(months=1), 
                                        periods=needed_points, freq='M')
            padding_series = pd.Series([median_value] * needed_points, index=padding_dates)
            
            time_series = pd.concat([padding_series, time_series]).sort_index()
        
        # Initialize and fit ETS model
        model = ETSWrapper(**MODEL_CONFIGS['ets'])
        
        try:
            start_time = time.time()
            model.fit(time_series)
            training_time = time.time() - start_time
            
            # Store performance metrics
            model.training_time = training_time
            model.training_samples = len(time_series)
            model.model_type = model_type
            
            # Get performance info
            perf_info = model.get_training_performance()
            model.aic = perf_info.get('aic', np.nan)
            model.bic = perf_info.get('bic', np.nan)
            
            return model
            
        except Exception as e:
            print(f"ETS training failed: {e}")
            # Return a fallback model
            model.fitted_model = 'simple_fallback'
            model.training_time = 0.1
            model.training_samples = len(time_series)
            model.model_type = model_type
            model.aic = np.nan
            model.bic = np.nan
            return model
    
    def train_enhanced_random_forest(self, X_train: np.ndarray, y_train: np.ndarray,
                                   X_val: np.ndarray, y_val: np.ndarray) -> RandomForestRegressor:
        """Train Random Forest with enhanced configuration"""
        
        scaler = StandardizedFeatureScaler('robust')
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # Initialize model with enhanced parameters
        model = RandomForestRegressor(**MODEL_CONFIGS['random_forest'])
        
        # Train model
        model.fit(X_train_scaled, y_train)
        
        # Validation scoring
        val_pred = model.predict(X_val_scaled)
        val_mae = mean_absolute_error(y_val, val_pred)
        
        model.scaler = scaler
        model.validation_mae = val_mae
        
        return model
    
    def calculate_feature_importance_shap(self, model, X_sample: np.ndarray, 
                                        model_name: str, model_type: str) -> Dict[str, np.ndarray]:
        """Calculate SHAP feature importance values"""
        
        # Get correct feature names based on model type
        if model_type == 'macro':
            feature_names = self.macro_feature_columns
        else:
            feature_names = self.portfolio_feature_columns
        
        try:
            # ETS models don't use features, so return zero importance
            if model_name == 'ets':
                return {
                    'shap_values': np.array([]),
                    'feature_importance': np.zeros(len(feature_names)),
                    'feature_names': feature_names
                }
            
            # Ensure we have enough samples for SHAP
            if len(X_sample) < 5:
                self.logger.warning(f"Not enough samples for SHAP calculation ({len(X_sample)})")
                return {}
            
            if model_name == 'lightgbm':
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_sample)
            elif model_name == 'random_forest':
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_sample)
            else:
                # For neural networks, use a different approach
                def model_predict(X):
                    if hasattr(model, 'scaler'):
                        X_scaled = model.scaler.transform(X)
                    else:
                        X_scaled = X
                    
                    if model_name == 'lstm':
                        # Handle LSTM prediction - need proper sequence format
                        if X_scaled.ndim == 2 and len(X_scaled) > 1:
                            # For multiple samples, predict each one individually
                            predictions = []
                            seq_length = min(12, len(X_scaled))
                            
                            for i in range(len(X_scaled)):
                                # Create sequence for this sample
                                if i >= seq_length - 1:
                                    X_seq = np.array([X_scaled[i-seq_length+1:i+1]])
                                else:
                                    # Pad with first available sample
                                    padding_needed = seq_length - (i + 1)
                                    padding = np.tile(X_scaled[0], (padding_needed, 1))
                                    X_seq = np.array([np.vstack([padding, X_scaled[:i+1]])])
                                
                                X_tensor = torch.FloatTensor(X_seq).to(DEVICE)
                                with torch.no_grad():
                                    pred = model(X_tensor).cpu().numpy()
                                    predictions.append(float(pred.item() if pred.size == 1 else pred.flatten()[0]))
                            
                            return np.array(predictions)
                        else:
                            # Single sample case
                            seq_length = min(12, 1)
                            if X_scaled.ndim == 1:
                                X_scaled = X_scaled.reshape(1, -1)
                            
                            # Repeat the single sample to create a sequence
                            X_seq = np.tile(X_scaled[0], (seq_length, 1)).reshape(1, seq_length, -1)
                            X_tensor = torch.FloatTensor(X_seq).to(DEVICE)
                            
                            with torch.no_grad():
                                pred = model(X_tensor).cpu().numpy()
                                return np.array([float(pred.item() if pred.size == 1 else pred.flatten()[0])])
                        
                        return pred
                    else:
                        # ElasticNet
                        X_tensor = torch.FloatTensor(X_scaled).to(DEVICE)
                        with torch.no_grad():
                            pred = model(X_tensor).cpu().numpy()
                            # Handle scalar outputs
                            if pred.ndim == 0:
                                pred = np.array([pred])
                            elif len(pred.shape) == 1 and len(X_scaled) > 1:
                                pred = pred.reshape(-1)
                        return pred
                
                # Use a smaller background sample for neural networks
                background_size = min(10, len(X_sample))
                background = X_sample[:background_size]
                
                # Test if model_predict works
                try:
                    test_pred = model_predict(background[:1])
                    if len(test_pred) == 0:
                        raise ValueError("Model prediction returned empty array")
                except Exception as pred_error:
                    self.logger.warning(f"Model prediction test failed for {model_name}: {pred_error}")
                    return {}
                
                explainer = shap.KernelExplainer(model_predict, background)
                sample_size = min(20, len(X_sample))
                shap_values = explainer.shap_values(X_sample[:sample_size])
            
            # Handle the case where shap_values might be 0-dimensional or have unexpected shape
            if np.isscalar(shap_values) or shap_values.ndim == 0:
                feature_importance = np.zeros(len(feature_names))
            elif shap_values.ndim == 1:
                # 1D case - single sample
                if len(shap_values) == len(feature_names):
                    feature_importance = np.abs(shap_values)
                else:
                    # Mismatch in dimensions, create zero importance
                    feature_importance = np.zeros(len(feature_names))
            else:
                # 2D case - multiple samples
                feature_importance = np.abs(shap_values).mean(axis=0)
                # Ensure correct length
                if len(feature_importance) != len(feature_names):
                    feature_importance = np.zeros(len(feature_names))
            
            return {
                'shap_values': shap_values,
                'feature_importance': feature_importance,
                'feature_names': feature_names
            }
            
        except Exception as e:
            self.logger.warning(f"SHAP calculation failed for {model_name}: {e}")
            # Return empty feature importance with correct shape
            return {
                'shap_values': np.array([]),
                'feature_importance': np.zeros(len(feature_names)),
                'feature_names': feature_names
            }
    
    def predict_window(self, model, X_test: np.ndarray, model_name: str) -> np.ndarray:
        """Enhanced prediction function with proper preprocessing and discrete window rounding"""
        
        if model_name == 'elasticnet':
            X_test_scaled = model.scaler.transform(X_test)
            X_test_tensor = torch.FloatTensor(X_test_scaled).to(DEVICE)
            
            with torch.no_grad():
                predictions = model(X_test_tensor).cpu().numpy()
            
        elif model_name in ['lightgbm', 'xgboost']:
            predictions = model.predict(X_test)
            
        elif model_name == 'random_forest':
            X_test_scaled = model.scaler.transform(X_test)
            predictions = model.predict(X_test_scaled)
        
        elif model_name == 'ets':
            # ETS models predict based on number of steps, not features
            n_steps = len(X_test)  # Use length of test set to determine prediction steps
            predictions = model.predict(steps=n_steps)
        
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        predictions = round_to_nearest_integer(predictions)
        
        predictions = constrain_to_valid_window_range(predictions)
        
        return predictions
    
    def train_models_for_period(self, period: Dict, model_type: str) -> Dict:
        """Train all models for a specific annual period following GKX methodology"""
        
        try:
            dataset = self.macro_dataset if model_type == 'macro' else self.portfolio_aware_dataset
            
            self.logger.info(f"Starting {model_type} training for {period['test_year']}")
            self.logger.info(f"Dataset shape: {dataset.shape}")
            self.logger.info(f"Dataset columns: {list(dataset.columns)}")
            self.logger.info(f"Dataset date range: {dataset['date'].min()} to {dataset['date'].max()}")
            
            # Prepare data splits
            self.logger.info("Preparing data splits...")
            data_splits = self.prepare_data_splits(dataset, period, model_type)
            if data_splits[0] is None:
                self.logger.warning(f"No valid data for {model_type} {period['test_year']}")
                return {}
            
            X_train, y_train, dates_train, X_val, y_val, dates_val, X_test, y_test, portfolios_test, dates_test = data_splits
            
            self.logger.info(f"Training {model_type} models for {period['test_year']}")
            self.logger.info(f"  Train: {len(X_train)} samples, Val: {len(X_val)} samples, Test: {len(X_test)} samples")
            self.logger.info(f"  Train period: {dates_train[0] if len(dates_train) > 0 else 'N/A'} to {dates_train[-1] if len(dates_train) > 0 else 'N/A'}")
            self.logger.info(f"  Validation period: {dates_val[0] if len(dates_val) > 0 else 'N/A'} to {dates_val[-1] if len(dates_val) > 0 else 'N/A'}")
            self.logger.info(f"   Using validation set for model selection and early stopping")
            
            models = {}
            results = {}
            feature_importance = {}
            validation_scores = {}  # Track validation performance for model selection
            
            # Create baseline predictor for comparison
            self.logger.info("Creating baseline predictor...")
            baseline_predictor = self.create_baseline_predictor(dataset, model_type)
            
            # Evaluate baseline performance
            self.logger.info("Evaluating baseline performance...")
            baseline_results = self.evaluate_baseline_performance(
                baseline_predictor, dataset, period, model_type
            )
            if baseline_results:
                results['baseline_previous_month'] = baseline_results
                self.logger.info(f"  BASELINE: Test_MAE={baseline_results['mae']:.3f}, Method={baseline_results['method']}")
            
            # Train ML models
            model_trainers = {
                'elasticnet': self.train_enhanced_elasticnet,
                'lightgbm': self.train_enhanced_lightgbm,
                'ets': self.train_ets,
                'random_forest': self.train_enhanced_random_forest
            }
            
            for model_name, trainer_func in model_trainers.items():
                try:
                    self.logger.info(f"Training {model_name}...")
                    start_time = time.time()
                    
                    # Train model with validation set
                    if model_name == 'ets':
                        model = trainer_func(y_train, dates_train, y_val, dates_val, model_type)
                    elif model_name in ['lightgbm']:
                        model = trainer_func(X_train, y_train, X_val, y_val, model_type, period['test_year'])
                    elif model_name == 'elasticnet':
                        model = trainer_func(X_train, y_train, X_val, y_val, period['test_year'], model_type)
                    else:
                        model = trainer_func(X_train, y_train, X_val, y_val)
                    
                    if model is not None:
                        models[model_name] = model
                        training_time = time.time() - start_time
                        
                        # Calculate training performance
                        try:
                            train_predictions = self.predict_window(model, X_train, model_name)
                            if len(train_predictions) != len(y_train):
                                raise ValueError(f"Training prediction length mismatch for {model_name}")
                            train_mae = mean_absolute_error(y_train, train_predictions)
                        except Exception as e:
                            train_mae = np.nan
                            self.logger.warning(f"Training performance calculation failed for {model_name}: {e}")
                        
                        try:
                            val_predictions = self.predict_window(model, X_val, model_name)
                            if len(val_predictions) != len(y_val):
                                raise ValueError(f"Validation prediction length mismatch for {model_name}")
                            val_mae = mean_absolute_error(y_val, val_predictions)
                            validation_scores[model_name] = val_mae
                        except Exception as e:
                            val_mae = np.nan
                            validation_scores[model_name] = np.nan
                            self.logger.warning(f"Validation scoring failed for {model_name}: {e}")
                        
                        predictions = self.predict_window(model, X_test, model_name)
                        
                        if len(predictions) != len(y_test):
                            raise ValueError(
                                f"Prediction length mismatch for {model_name}: "
                                f"got {len(predictions)} predictions for {len(y_test)} test samples. "
                                f"This indicates a fundamental data preparation issue."
                            )
                        
                        unique_preds = len(np.unique(predictions))
                        unique_targets = len(np.unique(y_test))
                        if unique_preds <= 12 and unique_targets <= 12:
                            self.logger.debug(f"  {model_name}: Predictions properly discretized ({unique_preds} unique values)")
                        
                        # Calculate test metrics
                        test_mae = mean_absolute_error(y_test, predictions)
                        test_mse = mean_squared_error(y_test, predictions)
                        
                        # Store comprehensive results with portfolio attribution
                        results[model_name] = {
                            'predictions': predictions,
                            'actual': y_test,
                            'mae': test_mae,
                            'mse': test_mse,
                            'train_mae': train_mae,
                            'validation_mae': val_mae,
                            'training_time': training_time,
                            'train_samples': len(X_train),
                            'val_samples': len(X_val),
                            'test_samples': len(y_test)
                        }
                        
                        if model_type == 'portfolio_aware' and portfolios_test is not None:
                            results[model_name]['portfolios'] = portfolios_test
                        
                        results[model_name]['test_dates'] = dates_test
                        
                        # Store learning progress
                        if model_name not in self.learning_progress[model_type]:
                            self.learning_progress[model_type][model_name] = {
                                'years': [],
                                'train_mae': [],
                                'val_mae': [],
                                'test_mae': [],
                                'training_time': []
                            }
                        
                        progress = self.learning_progress[model_type][model_name]
                        progress['years'].append(period['test_year'])
                        progress['train_mae'].append(train_mae)
                        progress['val_mae'].append(val_mae)
                        progress['test_mae'].append(test_mae)
                        progress['training_time'].append(training_time)
                        
                        # Calculate feature importance
                        importance_results = self.calculate_feature_importance_shap(
                            model, X_val[:min(100, len(X_val))], model_name, model_type
                        )
                        if importance_results:
                            feature_importance[model_name] = importance_results
                        
                        # Enhanced logging with train/val/test errors
                        self.logger.info(f"  {model_name.upper()}: Train_MAE={train_mae:.3f}, Val_MAE={val_mae:.3f}, Test_MAE={test_mae:.3f}, Time={training_time:.1f}s")
                    
                except Exception as e:
                    self.logger.error(f"Failed to train {model_name} for {period['test_year']}: {e}")
                    continue
            
            # Report validation set usage and baseline comparison
            if validation_scores:
                best_val_model = min(validation_scores.keys(), key=lambda x: validation_scores[x] if not np.isnan(validation_scores[x]) else float('inf'))
                best_val_score = validation_scores[best_val_model]
                if not np.isnan(best_val_score):
                    self.logger.info(f"  Best validation performance: {best_val_model.upper()} (Val_MAE={best_val_score:.3f})")
                    self.logger.info(f"  Validation set successfully used for model comparison")
                    
                    # Compare to baseline
                    if 'baseline_previous_month' in results:
                        baseline_mae = results['baseline_previous_month']['mae']
                        if best_val_score < baseline_mae:
                            improvement = ((baseline_mae - best_val_score) / baseline_mae) * 100
                            self.logger.info(f"  Best ML model outperforms baseline by {improvement:.1f}%")
                        else:
                            degradation = ((best_val_score - baseline_mae) / baseline_mae) * 100
                            self.logger.info(f"  Best ML model underperforms baseline by {degradation:.1f}%")
            
            # Store models and feature importance
            period_key = f"{model_type}_{period['test_year']}"
            self.trained_models[period_key] = models
            self.feature_importance_results[period_key] = feature_importance
            
            return results
        
        except Exception as e:
            self.logger.error(f"{model_type.title()} training failed for {period['test_year']}: {e}")
            import traceback
            self.logger.error(f"Full traceback: {traceback.format_exc()}")
            return {}
    
    def run_gkx_validation(self) -> Dict:
        """Run complete GKX 2020 methodology validation"""
        
        self.logger.info("Starting GKX 2020 methodology validation...")
        
        periods = self.generate_gkx_periods()
        total_periods = len(periods)
        
        results = {
            'macro': {},
            'portfolio_aware': {}
        }
        
        start_time = time.time()
        
        # Process each annual period
        for i, period in enumerate(tqdm(periods, desc="Annual GKX Validation")):
            year = period['test_year']
            
            self.logger.info(f"Processing year {year} ({i+1}/{total_periods})")
            
            # Train macro models
            try:
                macro_results = self.train_models_for_period(period, 'macro')
                if macro_results:
                    results['macro'][year] = macro_results
            except Exception as e:
                self.logger.error(f"Macro training failed for {year}: {e}")
            
            # Train portfolio-aware models
            try:
                portfolio_results = self.train_models_for_period(period, 'portfolio_aware')
                if portfolio_results:
                    results['portfolio_aware'][year] = portfolio_results
            except Exception as e:
                self.logger.error(f"Portfolio-aware training failed for {year}: {e}")
            
            # Display learning progress after each year
            if (i + 1) % 1 == 0:  # Show after every year
                self.display_learning_progress(year, 'macro')
                self.display_learning_progress(year, 'portfolio_aware')
            
            # Intermediate checkpoint saving every 10 years
            if (i + 1) % 10 == 0:
                self.logger.info(f"Saving intermediate checkpoint at year {year}...")
                self.annual_results = results
                try:
                    self.save_enhanced_results()
                    self.logger.info(f"Checkpoint saved successfully after {i+1} years")
                except Exception as e:
                    self.logger.warning(f"Checkpoint saving failed: {e}")
            
            if USE_GPU:
                torch.cuda.empty_cache()
            
            # Progress update
            if (i + 1) % 5 == 0 or i == total_periods - 1:
                elapsed = time.time() - start_time
                avg_time = elapsed / (i + 1)
                remaining = (total_periods - i - 1) * avg_time
                
                self.logger.info(f"Progress: {i+1}/{total_periods} periods completed")
                self.logger.info(f"Elapsed: {elapsed/60:.1f}min, Remaining: {remaining/60:.1f}min")
        
        total_time = time.time() - start_time
        self.logger.info(f"GKX validation completed in {total_time/60:.1f} minutes")
        
        self.annual_results = results
        return results
    
    def create_enhanced_visualizations(self):
        """Create individual high-quality PDF visualizations with GKX methodology insights"""
        
        self.logger.info("Creating enhanced visualizations...")
        
        # Ensure output directory exists
        OUTPUT_DIR.mkdir(exist_ok=True)
        
        # 1. MAE Evolution Over Time
        fig, ax = plt.subplots(figsize=(14, 8))
        
        color_idx = 0
        for model_type in ['macro', 'portfolio_aware']:
            if model_type in self.annual_results:
                years = []
                model_maes = {model_name: [] for model_name in ['elasticnet', 'lightgbm', 'xgboost', 'ets', 'random_forest']}
                
                for year, year_results in sorted(self.annual_results[model_type].items()):
                    years.append(year)
                    for model_name in model_maes.keys():
                        if model_name in year_results:
                            model_maes[model_name].append(year_results[model_name]['mae'])
                        else:
                            model_maes[model_name].append(np.nan)
                
                # Plot best performing models
                for model_name, maes in model_maes.items():
                    if any(not np.isnan(mae) for mae in maes):
                        ax.plot(years, maes, label=f'{model_type.title()} {model_name.title()}', 
                               marker='o', linewidth=2, markersize=6, 
                               color=DMH_SEQUENCE[color_idx % len(DMH_SEQUENCE)])
                        color_idx += 1
        
        ax.set_title('Model Performance Evolution (MAE)', fontweight='bold')
        ax.set_xlabel('Year')
        ax.set_ylabel('Mean Absolute Error (months)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'model_mae_evolution.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Validation MAE Evolution
        fig, ax = plt.subplots(figsize=(14, 8))
        
        color_idx = 0
        for model_type in ['macro', 'portfolio_aware']:
            if model_type in self.annual_results:
                years = []
                model_val_maes = {model_name: [] for model_name in ['elasticnet', 'lightgbm', 'xgboost', 'ets', 'random_forest']}
                
                for year, year_results in sorted(self.annual_results[model_type].items()):
                    years.append(year)
                    for model_name in model_val_maes.keys():
                        if model_name in year_results:
                            val_mae = year_results[model_name]['validation_mae']
                            model_val_maes[model_name].append(val_mae)
                        else:
                            model_val_maes[model_name].append(np.nan)
                
                # Plot best performing models
                for model_name, val_maes in model_val_maes.items():
                    if any(not np.isnan(val_mae) for val_mae in val_maes):
                        ax.plot(years, val_maes, label=f'{model_type.title()} {model_name.title()}', 
                               marker='s', linewidth=2, markersize=6,
                               color=DMH_SEQUENCE[color_idx % len(DMH_SEQUENCE)])
                        color_idx += 1
        
        ax.set_title('Validation MAE Evolution', fontweight='bold')
        ax.set_xlabel('Year')
        ax.set_ylabel('Validation MAE (months)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, None)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'validation_mae_evolution.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Average Performance Comparison
        fig, ax = plt.subplots(figsize=(12, 8))
        
        avg_performance = {}
        for model_type in ['macro', 'portfolio_aware']:
            avg_performance[model_type] = {}
            if model_type in self.annual_results:
                for model_name in ['elasticnet', 'lightgbm', 'xgboost', 'ets', 'random_forest']:
                    maes = []
                    for year_results in self.annual_results[model_type].values():
                        if model_name in year_results:
                            maes.append(year_results[model_name]['mae'])
                    
                    if maes:
                        avg_performance[model_type][model_name] = np.mean(maes)
        
        # Create bar plot
        model_names = []
        macro_maes = []
        portfolio_maes = []
        
        all_models = set()
        for model_type in avg_performance.values():
            all_models.update(model_type.keys())
        
        for model_name in sorted(all_models):
            model_names.append(model_name.title())
            macro_maes.append(avg_performance.get('macro', {}).get(model_name, 0))
            portfolio_maes.append(avg_performance.get('portfolio_aware', {}).get(model_name, 0))
        
        x = np.arange(len(model_names))
        width = 0.35
        
        ax.bar(x - width/2, macro_maes, width, label='Macro Models', alpha=0.8, 
               color=DMH_COLORS['primary_blue'])
        ax.bar(x + width/2, portfolio_maes, width, label='Portfolio-Aware Models', alpha=0.8,
               color=DMH_COLORS['primary_red'])
        
        ax.set_title('Average Model Performance Comparison', fontweight='bold')
        ax.set_xlabel('Model Architecture')
        ax.set_ylabel('Average MAE (months)')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'average_model_performance.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Training Efficiency
        fig, ax = plt.subplots(figsize=(12, 8))
        
        training_times = {}
        for model_type in ['macro', 'portfolio_aware']:
            training_times[model_type] = {}
            if model_type in self.annual_results:
                for model_name in ['elasticnet', 'lightgbm', 'xgboost', 'ets', 'random_forest']:
                    times = []
                    for year_results in self.annual_results[model_type].values():
                        if model_name in year_results:
                            times.append(year_results[model_name]['training_time'])
                    
                    if times:
                        training_times[model_type][model_name] = np.mean(times)
        
        # Plot training times
        model_names = []
        avg_times = []
        
        dmh_color_map = {
            'elasticnet': DMH_COLORS['primary_blue'], 
            'lightgbm': DMH_COLORS['secondary_green'], 
            'xgboost': DMH_COLORS['primary_red'],
            'ets': DMH_COLORS['secondary_orange'], 
            'random_forest': DMH_COLORS['neutral_gray']
        }
        
        colors = []
        for model_type in training_times.values():
            for model_name, avg_time in model_type.items():
                model_names.append(model_name.title())
                avg_times.append(avg_time)
                colors.append(dmh_color_map.get(model_name, DMH_COLORS['neutral_gray']))
        
        bars = ax.bar(model_names, avg_times, color=colors, alpha=0.8)
        ax.set_title('Training Efficiency (Average Time per Year)', fontweight='bold')
        ax.set_xlabel('Model Architecture')
        ax.set_ylabel('Training Time (seconds)')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
            
        # Add value labels
        if avg_times:  # Check if list is not empty
            max_time = max(avg_times)
            for bar, time_val in zip(bars, avg_times):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max_time*0.01,
                        f'{time_val:.1f}s', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'training_efficiency.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Feature Importance Visualization
        self._create_feature_importance_plots()
        
        self.logger.info("Individual enhanced PDF visualizations created successfully:")
        self.logger.info("  • model_mae_evolution.pdf")
        self.logger.info("  • validation_mae_evolution.pdf") 
        self.logger.info("  • average_model_performance.pdf")
        self.logger.info("  • training_efficiency.pdf")
    
    def _create_feature_importance_plots(self):
        """Create individual high-quality PDF feature importance visualizations"""
        
        if not self.feature_importance_results:
            return
        
        feature_importance_agg = {}
        
        for period_key, period_importance in self.feature_importance_results.items():
            for model_name, importance_data in period_importance.items():
                if 'feature_importance' not in importance_data:
                    continue
                
                feature_importance = importance_data['feature_importance']
                
                # Skip empty or invalid feature importance arrays
                if len(feature_importance) == 0 or not isinstance(feature_importance, np.ndarray):
                    continue
                    
                if model_name not in feature_importance_agg:
                    feature_importance_agg[model_name] = []
                
                feature_importance_agg[model_name].append(feature_importance)
        
        # Create individual plots for each model
        dmh_feature_colors = [
            DMH_COLORS['primary_blue'],
            DMH_COLORS['primary_red'],
            DMH_COLORS['secondary_green'],
            DMH_COLORS['secondary_orange']
        ]
        
        for idx, (model_name, importance_list) in enumerate(feature_importance_agg.items()):
            try:
                # Validate that all arrays have the same shape
                if not importance_list:
                    continue
                
                # Get the expected shape from the first array
                expected_shape = importance_list[0].shape
                valid_arrays = []
                
                for imp_array in importance_list:
                    if isinstance(imp_array, np.ndarray) and imp_array.shape == expected_shape:
                        valid_arrays.append(imp_array)
                
                if len(valid_arrays) == 0:
                    self.logger.warning(f"No valid feature importance arrays for {model_name}")
                    continue
                
                # Average importance across years - only for valid arrays
                avg_importance = np.mean(valid_arrays, axis=0)
                
                # Get feature names from the first available importance data
                feature_names = None
                for period_key, period_importance in self.feature_importance_results.items():
                    if (model_name in period_importance and 
                        'feature_names' in period_importance[model_name]):
                        feature_names = period_importance[model_name]['feature_names']
                        break
                
                if feature_names is None or len(feature_names) != len(avg_importance):
                    self.logger.warning(f"Feature names mismatch for {model_name}: "
                                      f"got {len(feature_names) if feature_names else 0} names "
                                      f"for {len(avg_importance)} features")
                    continue
                
                # Get top 15 features
                if len(avg_importance) < 15:
                    # Use all available features if less than 15
                    top_indices = np.argsort(avg_importance)
                else:
                    top_indices = np.argsort(avg_importance)[-15:]
                
                top_features = [feature_names[i] for i in top_indices]
                top_importance = avg_importance[top_indices]
                
                # Clean feature names for display
                clean_features = [feat.replace('_lag1', '').replace('_', ' ').title() 
                                 for feat in top_features]
                
                # Create individual horizontal bar plot
                fig, ax = plt.subplots(figsize=(12, 10))
                
                # Use gradient coloring from light to dark based on importance
                max_imp = max(top_importance) if len(top_importance) > 0 else 1
                colors = []
                base_color = dmh_feature_colors[idx % len(dmh_feature_colors)]
                
                # Create gradient from light to full intensity
                from matplotlib.colors import to_rgba
                base_rgba = to_rgba(base_color)
                
                for imp in top_importance:
                    intensity = 0.3 + 0.7 * (imp / max_imp)  # Range from 0.3 to 1.0
                    colors.append((base_rgba[0], base_rgba[1], base_rgba[2], intensity))
                
                bars = ax.barh(range(len(clean_features)), top_importance, color=colors)
                ax.set_yticks(range(len(clean_features)))
                ax.set_yticklabels(clean_features)
                ax.set_xlabel('Average Feature Importance')
                ax.set_title(f'{model_name.title()} - Top Feature Importance', fontweight='bold')
                ax.grid(True, alpha=0.3, axis='x')
                
                plt.tight_layout()
                plt.savefig(OUTPUT_DIR / f'feature_importance_{model_name}.pdf', 
                           dpi=300, bbox_inches='tight')
                plt.close()
            
            except Exception as e:
                self.logger.warning(f"Failed to create feature importance plot for {model_name}: {e}")
                continue
        
        self.logger.info("Individual feature importance PDFs created:")
        for model_name in feature_importance_agg.keys():
            self.logger.info(f"  • feature_importance_{model_name}.pdf")
    
    def save_enhanced_results(self):
        
        self.logger.info("Saving enhanced results...")
        
        # Ensure output directory exists
        OUTPUT_DIR.mkdir(exist_ok=True)
        
        # Save annual results
        with open(OUTPUT_DIR / 'gkx_annual_results.pkl', 'wb') as f:
            pickle.dump(self.annual_results, f)
        
        # Save feature importance
        with open(OUTPUT_DIR / 'feature_importance_results.pkl', 'wb') as f:
            pickle.dump(self.feature_importance_results, f)
        
        # Save learning progress
        with open(OUTPUT_DIR / 'learning_progress.pkl', 'wb') as f:
            pickle.dump(self.learning_progress, f)
        
        # Save trained models (latest year only to save space)
        latest_models = {}
        for key, models in self.trained_models.items():
            if any(str(TEST_END_YEAR) in key for key in [key]):
                latest_models[key] = models
        
        with open(OUTPUT_DIR / 'latest_trained_models.pkl', 'wb') as f:
            pickle.dump(latest_models, f)
        
        # Create detailed CSV results
        detailed_results = []
        
        for model_type in ['macro', 'portfolio_aware']:
            if model_type not in self.annual_results:
                continue
                
            for year, year_results in self.annual_results[model_type].items():
                for model_name, results in year_results.items():
                    
                    # Handle predictions and actuals
                    predictions = results['predictions']
                    actuals = results['actual']
                    
                    # Get portfolio and date information if available
                    portfolios = results.get('portfolios', None)
                    test_dates = results.get('test_dates', None)
                    
                    # Create one row per prediction
                    for i, (pred, actual) in enumerate(zip(predictions, actuals)):
                        row = {
                            'model_type': model_type,
                            'model_name': model_name,
                            'prediction': pred,
                            'actual': actual,
                            'error': abs(pred - actual),
                            'mae': results.get('mae', np.nan),
                            'mse': results.get('mse', np.nan),
                            'training_time': results.get('training_time', np.nan),
                            'train_samples': results.get('train_samples', np.nan),
                            'val_samples': results.get('val_samples', np.nan),
                            'test_samples': results.get('test_samples', np.nan)
                        }
                        
                        # Add test date (available for ALL models now)
                        if test_dates is not None and i < len(test_dates):
                            row['test_date'] = test_dates[i]
                        else:
                            row['test_date'] = None
                        
                        # Add portfolio-specific information if available
                        if portfolios is not None and i < len(portfolios):
                            row['portfolio'] = portfolios[i]
                        else:
                            row['portfolio'] = None
                        
                        detailed_results.append(row)
        
        if detailed_results:
            results_df = pd.DataFrame(detailed_results)
            results_df.to_csv(OUTPUT_DIR / 'gkx_detailed_results.csv', index=False)
        
        # Create performance summary
        performance_summary = {}
        
        for model_type in ['macro', 'portfolio_aware']:
            performance_summary[model_type] = {}
            
            if model_type not in self.annual_results:
                continue
            
            # Aggregate metrics across years
            model_metrics = {}
            for year, year_results in self.annual_results[model_type].items():
                for model_name, results in year_results.items():
                    if model_name not in model_metrics:
                        model_metrics[model_name] = {'mae': [], 'mse': [], 'training_time': []}
                    
                    model_metrics[model_name]['mae'].append(results.get('mae', np.nan))
                    model_metrics[model_name]['mse'].append(results.get('mse', np.nan))
                    model_metrics[model_name]['training_time'].append(results.get('training_time', np.nan))
            
            # Calculate summary statistics
            for model_name, metrics in model_metrics.items():
                performance_summary[model_type][model_name] = {
                    'mean_mae': np.mean(metrics['mae']),
                    'std_mae': np.std(metrics['mae']),
                    'mean_mse': np.mean(metrics['mse']),
                    'std_mse': np.std(metrics['mse']),
                    'mean_training_time': np.mean(metrics['training_time']),
                    'n_years': len(metrics['mae'])
                }
        
        with open(OUTPUT_DIR / 'gkx_performance_summary.pkl', 'wb') as f:
            pickle.dump(performance_summary, f)
        
        # Save as CSV
        summary_rows = []
        for model_type, type_summary in performance_summary.items():
            for model_name, model_summary in type_summary.items():
                summary_rows.append({
                    'model_type': model_type,
                    'model_name': model_name,
                    'mean_mae': model_summary['mean_mae'],
                    'std_mae': model_summary['std_mae'],
                    'mean_mse': model_summary['mean_mse'],
                    'std_mse': model_summary['std_mse'],
                    'mean_training_time': model_summary['mean_training_time'],
                    'n_years': model_summary['n_years']
                })
        
        if summary_rows:
            summary_df = pd.DataFrame(summary_rows)
            summary_df.to_csv(OUTPUT_DIR / 'gkx_performance_summary.csv', index=False)
        
        # Create learning progress CSV
        learning_progress_data = []
        for model_type in ['macro', 'portfolio_aware']:
            if model_type in self.learning_progress:
                for model_name, progress in self.learning_progress[model_type].items():
                    for i, year in enumerate(progress['years']):
                        learning_progress_data.append({
                            'model_type': model_type,
                            'model_name': model_name,
                            'year': year,
                            'train_mae': progress.get('train_mae', [np.nan])[i] if i < len(progress.get('train_mae', [])) else np.nan,
                            'val_mae': progress.get('val_mae', [np.nan])[i] if i < len(progress.get('val_mae', [])) else np.nan,
                            'test_mae': progress.get('test_mae', [np.nan])[i] if i < len(progress.get('test_mae', [])) else np.nan,
                            'training_time': progress.get('training_time', [np.nan])[i] if i < len(progress.get('training_time', [])) else np.nan
                        })
        
        if learning_progress_data:
            progress_df = pd.DataFrame(learning_progress_data)
            progress_df.to_csv(OUTPUT_DIR / 'learning_progress.csv', index=False)
        
        self.logger.info(f"Enhanced results saved to {OUTPUT_DIR}")
    
    def generate_gkx_report(self):
        """Generate comprehensive GKX methodology report"""
        
        print("\n" + "="*100)
        print("DMH-FF5 PHASE 2A: GKX 2020 METHODOLOGY IMPLEMENTATION")
        print("="*100)
        print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Methodology: Gu, Kelly, Xiu (2020) Annual Rolling Window")
        print(f"GPU Device: {DEVICE}")
        print(f"Test Period: {TEST_START_YEAR}-{TEST_END_YEAR}")
        
        # Performance Summary
        print(f"\nPERFORMANCE SUMMARY:")
        print(f"{'='*90}")
        print(f"{'Model Type':<15} {'Model':<20} {'Test MAE':<12} {'Val MAE':<12} {'Train Time':<12}")
        print("-"*90)
        
        best_models = {}
        
        for model_type in ['macro', 'portfolio_aware']:
            if model_type not in self.annual_results:
                continue
                
            type_performances = []
            
            for year, year_results in self.annual_results[model_type].items():
                for model_name, results in year_results.items():
                    model_display = f"{model_type}_{model_name}".replace('_', ' ').title()
                    
                    print(f"{model_type:<15} {model_name:<20} {results.get('mae', np.nan):>10.3f}  "
                          f"{results.get('validation_mae', np.nan):>10.3f}  {results.get('training_time', np.nan):>10.1f}s")
                    
                    type_performances.append((model_name, results.get('mae', np.nan)))
            
            if type_performances:
                best_model = min(type_performances, key=lambda x: x[1])
                best_models[model_type] = best_model
        
        # Best Models
        print(f"\nBEST PERFORMING MODELS:")
        print(f"{'='*60}")
        
        if best_models:
            for model_type, (best_model, best_mae) in best_models.items():
                print(f"{model_type}: {best_model}")
                print(f"  Mean MAE: {best_mae:.4f} months")
        
        
        # Key Findings
        print(f"\nKEY FINDINGS:")
        print(f"{'='*60}")
        
        if best_models:
            # Compare model types
            if 'macro' in best_models and 'portfolio_aware' in best_models:
                macro_mae = best_models['macro'][1]
                portfolio_mae = best_models['portfolio_aware'][1]
                
                if portfolio_mae < macro_mae:
                    improvement = ((macro_mae - portfolio_mae) / macro_mae) * 100
                    print(f" Portfolio-aware models outperform macro models by {improvement:.1f}%")
                else:
                    degradation = ((portfolio_mae - macro_mae) / macro_mae) * 100
                    print(f" Portfolio-aware models underperform macro models by {degradation:.1f}%")
            
            # Overall best model
            all_models = [(f"{k}_{v[0]}", v[1]) for k, v in best_models.items()]
            overall_best = min(all_models, key=lambda x: x[1])
            print(f" Overall best model: {overall_best[0]} (MAE: {overall_best[1]:.4f})")
            
            # Performance assessment
            best_mae = overall_best[1]
            if best_mae < 12:
                print(" EXCELLENT: Window predictions within 1-year accuracy")
            elif best_mae < 24:
                print(" GOOD: Window predictions within 2-year accuracy")
            elif best_mae < 36:
                print(" MODERATE: Window predictions within 3-year accuracy")
            else:
                print(" POOR: Window predictions exceed 3-year accuracy")
        
        print(f"\nGENERATED OUTPUTS:")
        print(f"{'='*60}")
        print("• gkx_model_performance_evolution.png - Performance over time")
        print("• feature_importance_analysis.png - SHAP feature analysis")
        print("• gkx_detailed_results.csv - Complete prediction results")
        print("• gkx_annual_results.pkl - Full results for Phase 2B")
        print("• gkx_performance_summary.csv - Summary statistics")
        print("• feature_importance_results.pkl - SHAP values and importance")
                
        print("="*100)
    
    def run_complete_gkx_pipeline(self):        
        try:
            self.logger.info("Starting GKX 2020 methodology pipeline...")
            
            if USE_GPU:
                torch.backends.cudnn.benchmark = True
                torch.backends.cudnn.deterministic = False
                torch.cuda.set_per_process_memory_fraction(0.95)
                torch.cuda.empty_cache()
                        
            # Load data
            self.load_data()
            
            # Run GKX validation
            self.run_gkx_validation()
            
            # Create visualizations
            self.create_enhanced_visualizations()
            
            # Save results
            self.save_enhanced_results()
            
            # Generate report
            self.generate_gkx_report()
            
            self.logger.info("GKX 2020 methodology pipeline completed successfully!")
            
        except Exception as e:
            self.logger.error(f"GKX pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def display_learning_progress(self, current_year: int, model_type: str):
        """Display learning progress for current model type"""
        
        if model_type not in self.learning_progress:
            return
        
        print(f"\n {model_type.upper()} LEARNING PROGRESS (through {current_year}):")
        print(f"{'='*80}")
        print(f"{'Model':<15} {'Years':<8} {'Latest Test MAE':<15} {'Avg Test MAE':<15} {'Trend':<10}")
        print("-"*80)
        
        for model_name, progress in self.learning_progress[model_type].items():
            if not progress['years']:
                continue
                
            years_trained = len(progress['years'])
            latest_mae = progress['test_mae'][-1] if progress['test_mae'] else np.nan
            avg_mae = np.nanmean(progress['test_mae']) if progress['test_mae'] else np.nan
            
            # Calculate trend (last 3 years vs first 3 years)
            if len(progress['test_mae']) >= 6:
                early_mae = np.nanmean(progress['test_mae'][:3])
                recent_mae = np.nanmean(progress['test_mae'][-3:])
                if not np.isnan(early_mae) and not np.isnan(recent_mae):
                    if recent_mae < early_mae * 0.95:
                        trend = "Improving"
                    elif recent_mae > early_mae * 1.05:
                        trend = "Declining"
                    else:
                        trend = "Stable"
                else:
                    trend = "Unknown"
            else:
                trend = "Too Few"
            
            print(f"{model_name:<15} {years_trained:<8} {latest_mae:<15.3f} {avg_mae:<15.3f} {trend:<10}")
        
        print(f"{'='*80}")
        
        # Show yearly progression for best model
        if self.learning_progress[model_type]:
            best_model = min(self.learning_progress[model_type].keys(),
                           key=lambda x: np.nanmean(self.learning_progress[model_type][x]['test_mae']) 
                           if self.learning_progress[model_type][x]['test_mae'] else float('inf'))
            
            progress = self.learning_progress[model_type][best_model]
            if progress['years'] and len(progress['years']) > 1:
                print(f"\n {best_model.upper()} YEARLY PROGRESSION:")
                print(f"{'Year':<8} {'Test MAE':<12} {'Val MAE':<12} {'Training Time':<15}")
                print("-"*50)
                
                for i, year in enumerate(progress['years']):
                    test_mae = progress['test_mae'][i] if i < len(progress['test_mae']) else np.nan
                    val_mae = progress['val_mae'][i] if i < len(progress['val_mae']) else np.nan
                    train_time = progress['training_time'][i] if i < len(progress['training_time']) else np.nan
                    
                    print(f"{year:<8} {test_mae:<12.3f} {val_mae:<12.3f} {train_time:<15.1f}s")

if __name__ == "__main__":
    if USE_GPU:
        torch.cuda.empty_cache()
    
    trainer = GKXMethodologyTrainer()
    trainer.run_complete_gkx_pipeline()
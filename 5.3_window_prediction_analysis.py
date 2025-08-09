#!/usr/bin/env python3
"""
comprehensive ml analysis: window prediction + economic value assessment
analyzes both window prediction accuracy and economic return prediction performance

this script analyzes two distinct mae metrics:

1. window prediction mae:
   - how well do ml models predict optimal window sizes?
   - units: months
   - comparison: predicted_window vs actual_optimal_window
   - example: if optimal=36mo, predicted=48mo → mae=12 months

2. return prediction mae: 
   - how well do ml-predicted windows perform in return prediction?
   - units: return percentages
   - comparison: predicted_return vs actual_return
   - example: if actual=5%, predicted=3% → mae=2%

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
from typing import Dict, List, Tuple, Optional
from scipy import stats
from matplotlib.backends.backend_pdf import PdfPages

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


DMH_MODEL_COLORS = {
    'elasticnet': DMH_COLORS['primary_blue'], 
    'lightgbm': DMH_COLORS['secondary_green'], 
    'xgboost': DMH_COLORS['primary_red'],
    'ets': DMH_COLORS['secondary_orange'], 
    'random_forest': DMH_COLORS['neutral_gray'],
    'baseline_previous_month': DMH_COLORS['primary_red'],
    'baseline_120mo': DMH_COLORS['primary_red']
}


PHASE2A_DIR = Path('phase2a_gkx_results')
PHASE2B_DIR = Path('phase2b_economic_evaluation')
LOOKBACK_RESULTS_1M = Path('look_back_analysis_1month')
OUTPUT_DIR = Path('phase2c_window_prediction_analysis')
OUTPUT_DIR.mkdir(exist_ok=True)


PROBLEMATIC_PORTFOLIOS = [
    'Small_S1B1', 'Small_S1I5', 'Small_O1I4', 'Small_B1O1', 'Small_B1I4'
]

WELL_EXPLAINED_PORTFOLIOS = [
    'Small_S1O5', 'Small_O4I1', 'Big_O4I1', 'Big_S5O5', 'Small_S1I1'
]

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(OUTPUT_DIR / 'window_analysis.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class ComprehensiveMLAnalyzer:
    """comprehensive analysis of both window prediction accuracy and economic value"""
    
    def __init__(self):

        self.window_predictions = None
        self.oracle_data = None
        
 
        self.return_predictions = None
        self.economic_performance = None
        self.baseline_120mo_economic = None
        

        self.ml_macro_dataset = None
        self.ml_portfolio_dataset = None
        

        self.analysis_results = {
            'window_prediction': {},
            'economic_performance': {}
        }
        
    def get_portfolio_classification(self, portfolio: str) -> str:
        """classify portfolio as problematic, well-explained, or other"""
        if portfolio in PROBLEMATIC_PORTFOLIOS:
            return 'problematic'
        elif portfolio in WELL_EXPLAINED_PORTFOLIOS:
            return 'well_explained'
        else:
            return 'other'
    
    def get_120mo_baseline_mae_stats(self):
        """Get MAE statistics for 120mo fixed baseline"""
        if self.baseline_120mo_data is None:
            return None
        
        # Calculate MAE statistics for 120mo fixed baseline
        mae_stats = {
            'overall_mae': self.baseline_120mo_data['absolute_error'].mean(),
            'problematic_mae': None,
            'well_explained_mae': None
        }
        
        # Calculate by portfolio classification
        for portfolio_class in ['problematic', 'well_explained']:
            class_data = self.baseline_120mo_data[
                self.baseline_120mo_data['portfolio_class'] == portfolio_class
            ]
            if len(class_data) > 0:
                mae_stats[f'{portfolio_class}_mae'] = class_data['absolute_error'].mean()
        
        return mae_stats
        
    def load_window_predictions(self):
        """Load window prediction data from Phase 2A (5.1 results)"""
        logger.info("Loading ML window predictions from 5.1...")
        
        # Load detailed results from 5.1
        detailed_results_path = PHASE2A_DIR / 'gkx_detailed_results.csv'
        if not detailed_results_path.exists():
            raise FileNotFoundError(f"Window predictions not found at {detailed_results_path}")

        self.window_predictions = pd.read_csv(detailed_results_path)
        self.window_predictions['test_date'] = pd.to_datetime(self.window_predictions['test_date'])
        
        # Validate data
        required_columns = ['model_type', 'model_name', 'test_date', 'prediction', 'actual']
        missing_columns = [col for col in required_columns if col not in self.window_predictions.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
            
        logger.info(f"Loaded {len(self.window_predictions)} window predictions")
        logger.info(f"  Models: {sorted(self.window_predictions['model_name'].unique())}")
        logger.info(f"  Model types: {sorted(self.window_predictions['model_type'].unique())}")
        logger.info(f"  Date range: {self.window_predictions['test_date'].min()} to {self.window_predictions['test_date'].max()}")
        
        # Check if portfolio column exists (for portfolio-aware models)
        if 'portfolio' in self.window_predictions.columns:
            unique_portfolios = self.window_predictions['portfolio'].nunique()
            logger.info(f"  Portfolios: {unique_portfolios} unique portfolios")
    
    def load_economic_evaluation_data(self):
        """Load economic evaluation data from Phase 2B (5.2 results)"""
        logger.info("Loading economic evaluation data from 5.2...")
        
        # Load model performance comparison (this contains the return prediction MAE)
        performance_path = PHASE2B_DIR / 'model_performance_comparison.csv'
        if not performance_path.exists():
            raise FileNotFoundError(f"Economic evaluation data not found at {performance_path}")
        
        self.economic_performance = pd.read_csv(performance_path)
        
        # Load 120mo fixed baseline economic performance
        baseline_120mo_path = PHASE2B_DIR / 'baseline_120mo_detailed_predictions.csv'
        if baseline_120mo_path.exists():
            self.baseline_120mo_economic = pd.read_csv(baseline_120mo_path)
            self.baseline_120mo_economic['date'] = pd.to_datetime(self.baseline_120mo_economic['date'])
            
            # Add portfolio classification
            self.baseline_120mo_economic['portfolio_class'] = self.baseline_120mo_economic['portfolio'].apply(
                self.get_portfolio_classification)
            
            logger.info(f"Loaded 120mo baseline economic data: {len(self.baseline_120mo_economic)} records")
        else:
            logger.warning("120mo baseline economic data not found")
            self.baseline_120mo_economic = None
        
        logger.info(f"Loaded economic performance data: {len(self.economic_performance)} model comparisons")
        logger.info(f"  Available metrics: {list(self.economic_performance.columns)}")
        
        # Try to load detailed return predictions for analysis
        return_prediction_files = list(PHASE2B_DIR.glob('*_detailed_predictions.csv'))
        logger.info(f"  Found {len(return_prediction_files)} detailed prediction files")
        
        # Load the most comprehensive detailed predictions file
        detailed_files = [f for f in return_prediction_files if 'macro_' in f.name or 'portfolio_aware_' in f.name]
        if detailed_files:
            # Load one example file to understand structure
            sample_file = detailed_files[0]
            sample_data = pd.read_csv(sample_file, nrows=5)
            logger.info(f"  Sample detailed predictions structure: {list(sample_data.columns)}")
            
            # Store path for later use
            self.return_predictions_paths = detailed_files
        
    def load_oracle_data(self):
        """Load oracle analysis data for MAE comparison"""
        logger.info("Loading oracle analysis data...")
        
        # Try to load oracle analysis results
        oracle_files = [
            LOOKBACK_RESULTS_1M / 'oracle_analysis_summary.csv',
            LOOKBACK_RESULTS_1M / 'rolling_window_analysis_detailed.csv',
            LOOKBACK_RESULTS_1M / 'monthly_analysis_summary.csv'
        ]
        
        for oracle_file in oracle_files:
            if oracle_file.exists():
                logger.info(f"Loading oracle data from {oracle_file}")
                self.oracle_data = pd.read_csv(oracle_file)
                if 'date' in self.oracle_data.columns:
                    self.oracle_data['date'] = pd.to_datetime(self.oracle_data['date'])
                elif 'month' in self.oracle_data.columns:
                    self.oracle_data['date'] = pd.to_datetime(self.oracle_data['month'])
                logger.info(f"Loaded oracle data: {len(self.oracle_data)} records")
                return
        
        logger.warning("No oracle analysis data found - skipping oracle MAE analysis")
        self.oracle_data = None
    
    def load_baseline_120mo_data(self):
        """Load 120-month fixed baseline predictions for proper comparison"""
        logger.info("Loading 120-month fixed baseline predictions...")
        
        baseline_path = Path('phase2b_economic_evaluation/baseline_120mo_detailed_predictions.csv')
        if baseline_path.exists():
            self.baseline_120mo_data = pd.read_csv(baseline_path)
            self.baseline_120mo_data['date'] = pd.to_datetime(self.baseline_120mo_data['date'])
            
            # Add portfolio classification
            self.baseline_120mo_data['portfolio_class'] = self.baseline_120mo_data['portfolio'].apply(
                self.get_portfolio_classification)
            
            logger.info(f" Loaded 120-month baseline data: {len(self.baseline_120mo_data)} records")
            logger.info(f"  Date range: {self.baseline_120mo_data['date'].min()} to {self.baseline_120mo_data['date'].max()}")
            logger.info(f"  Mean absolute error: {self.baseline_120mo_data['absolute_error'].mean():.3f}")
        else:
            logger.warning(" 120-month baseline data not found - using baseline_previous_month from predictions")
            self.baseline_120mo_data = None
    
    def load_ml_datasets(self):
        """Load ML datasets for correlation analysis"""
        logger.info(" Loading ML datasets for correlation analysis...")
        
        ML_DATA_DIR = Path('ml_data')
        
        # Load macro model dataset
        macro_path = ML_DATA_DIR / 'macro_model_dataset.csv'
        if macro_path.exists():
            self.ml_macro_dataset = pd.read_csv(macro_path)
            self.ml_macro_dataset['date'] = pd.to_datetime(self.ml_macro_dataset['date'])
            logger.info(f" Loaded macro ML dataset: {self.ml_macro_dataset.shape}")
        else:
            logger.warning(f" Macro ML dataset not found at {macro_path}")
            self.ml_macro_dataset = None
        
        # Load portfolio-aware model dataset
        portfolio_path = ML_DATA_DIR / 'portfolio_aware_dataset.csv'
        if portfolio_path.exists():
            self.ml_portfolio_dataset = pd.read_csv(portfolio_path)
            self.ml_portfolio_dataset['date'] = pd.to_datetime(self.ml_portfolio_dataset['date'])
            logger.info(f" Loaded portfolio-aware ML dataset: {self.ml_portfolio_dataset.shape}")
        else:
            logger.warning(f" Portfolio-aware ML dataset not found at {portfolio_path}")
            self.ml_portfolio_dataset = None
        
    def analyze_window_prediction_accuracy(self):
        """Analyze window prediction accuracy (5.1 results) - MAE in MONTHS"""
        logger.info(" Analyzing window prediction accuracy (5.1 results)...")
        
        if self.window_predictions is None:
            logger.error(" Window predictions not loaded")
            return {}
        
        results = {}
        
        for model_type in ['macro', 'portfolio_aware']:
            models_of_type = self.window_predictions[self.window_predictions['model_type'] == model_type]
            
            if len(models_of_type) == 0:
                continue
                
            results[model_type] = {}
            
            for model_name in models_of_type['model_name'].unique():
                model_data = models_of_type[models_of_type['model_name'] == model_name]
                
                # Round predictions to nearest valid window
                predictions = np.array([max(12, min(180, round(pred))) for pred in model_data['prediction']])
                actuals = model_data['actual'].values
                
                # Calculate statistics
                stats_info = {
                    'count': len(predictions),
                    'mean_predicted': np.mean(predictions),
                    'std_predicted': np.std(predictions),
                    'min_predicted': np.min(predictions),
                    'max_predicted': np.max(predictions),
                    'median_predicted': np.median(predictions),
                    'unique_windows': len(np.unique(predictions)),
                    'mean_actual': np.mean(actuals),
                    'std_actual': np.std(actuals),
                    'prediction_mae': np.mean(np.abs(predictions - actuals)),
                    'prediction_rmse': np.sqrt(np.mean((predictions - actuals)**2)),
                    'prediction_correlation': np.corrcoef(predictions, actuals)[0, 1],
                    'baseline_120_freq': np.sum(predictions == 120) / len(predictions) * 100,
                    'window_distribution': {str(w): np.sum(predictions == w) for w in np.unique(predictions)}
                }
                
                # Identify most common window
                unique_vals, counts = np.unique(predictions, return_counts=True)
                most_common_idx = np.argmax(counts)
                stats_info['most_common_window'] = unique_vals[most_common_idx]
                stats_info['most_common_freq'] = counts[most_common_idx] / len(predictions) * 100
                
                results[model_type][model_name] = stats_info
                
                # Log key findings
                logger.info(f"\n WINDOW PREDICTION - {model_type.upper()} - {model_name}:")
                logger.info(f"  Mean predicted window: {stats_info['mean_predicted']:.1f} months")
                logger.info(f"  Std deviation: {stats_info['std_predicted']:.1f} months")
                logger.info(f"  Range: [{stats_info['min_predicted']:.0f}, {stats_info['max_predicted']:.0f}] months")
                logger.info(f"  Unique windows: {stats_info['unique_windows']}")
                logger.info(f"  Most common: {stats_info['most_common_window']:.0f} months ({stats_info['most_common_freq']:.1f}%)")
                logger.info(f"  120mo baseline freq: {stats_info['baseline_120_freq']:.1f}%")
                logger.info(f"  📏 WINDOW PREDICTION MAE: {stats_info['prediction_mae']:.1f} MONTHS")
                logger.info(f"  Prediction correlation: {stats_info['prediction_correlation']:.3f}")
                
                # Flag problematic patterns
                if stats_info['std_predicted'] < 5:
                    logger.warning(f"    Very low prediction variation (std={stats_info['std_predicted']:.1f})")
                if stats_info['baseline_120_freq'] > 50:
                    logger.warning(f"    High 120mo baseline frequency ({stats_info['baseline_120_freq']:.1f}%)")
                if stats_info['unique_windows'] < 10:
                    logger.warning(f"    Limited window diversity ({stats_info['unique_windows']} unique windows)")
                if stats_info['prediction_correlation'] < 0.3:
                    logger.warning(f"    Poor prediction correlation ({stats_info['prediction_correlation']:.3f})")
        
        self.analysis_results['window_prediction']['distributions'] = results
        return results
    
    def analyze_economic_performance(self):
        """Analyze economic return prediction performance (5.2 results) - MAE in RETURN %"""
        logger.info(" Analyzing economic return prediction performance (5.2 results)...")
        
        if self.economic_performance is None:
            logger.error(" Economic performance data not loaded")
            return {}
        
        results = {}
        
        # Analyze overall model performance comparison
        logger.info("\n ECONOMIC PERFORMANCE ANALYSIS:")
        logger.info("="*60)
        
        for _, row in self.economic_performance.iterrows():
            model_info = f"{row.get('Model Type', 'Unknown')} - {row.get('Model Name', 'Unknown')}"
            
            mae_problematic = row.get('Problematic Portfolios MAE (%)', np.nan)
            mae_well_explained = row.get('Well Explained Portfolios MAE (%)', np.nan)
            mae_overall = row.get('MAE (%)', np.nan)
            r2_improvement = row.get('R² Improvement vs Baseline', np.nan)
            sharpe_improvement = row.get('Sharpe Improvement vs Baseline', np.nan)
            
            # Store results
            results[model_info] = {
                'mae_problematic': mae_problematic,
                'mae_well_explained': mae_well_explained, 
                'mae_overall': mae_overall,
                'r2_improvement': r2_improvement,
                'sharpe_improvement': sharpe_improvement
            }
            
            logger.info(f"\n RETURN PREDICTION - {model_info}:")
            logger.info(f"   RETURN PREDICTION MAE (Overall): {mae_overall:.3f}%")
            logger.info(f"   RETURN PREDICTION MAE (Problematic): {mae_problematic:.3f}%")
            logger.info(f"   RETURN PREDICTION MAE (Well-Explained): {mae_well_explained:.3f}%")
            logger.info(f"   R² Improvement vs 120mo Baseline: {r2_improvement:.3f}")
            logger.info(f"   Sharpe Improvement vs 120mo Baseline: {sharpe_improvement:.3f}")
            
            # Flag economic performance insights
            if not np.isnan(r2_improvement):
                if r2_improvement > 0.05:
                    logger.info(f"   Strong economic improvement over 120mo baseline")
                elif r2_improvement > 0:
                    logger.info(f"   Modest economic improvement over 120mo baseline")
                else:
                    logger.warning(f"   Economic underperformance vs 120mo baseline")
        
        self.analysis_results['economic_performance']['model_comparison'] = results
        return results
    
    def analyze_temporal_patterns(self):
        """Analyze how window predictions change over time"""
        logger.info(" Analyzing temporal patterns in window predictions...")
        
        if self.window_predictions is None:
            logger.error(" Window predictions not loaded")
            return {}
        
        results = {}
        
        # Group by model and analyze time series
        for model_type in ['macro', 'portfolio_aware']:
            models_of_type = self.window_predictions[self.window_predictions['model_type'] == model_type]
            
            if len(models_of_type) == 0:
                continue
                
            results[model_type] = {}
            
            for model_name in models_of_type['model_name'].unique():
                model_data = models_of_type[models_of_type['model_name'] == model_name]
                
                # Create time series of predictions
                if model_type == 'macro':
                    # For macro models, one prediction per date
                    time_series = model_data.groupby('test_date')['prediction'].first().reset_index()
                else:
                    # For portfolio-aware, average across portfolios per date
                    time_series = model_data.groupby('test_date')['prediction'].mean().reset_index()
                
                time_series['prediction_rounded'] = time_series['prediction'].apply(lambda x: max(12, min(180, round(x))))
                time_series = time_series.sort_values('test_date')
                
                # Calculate temporal statistics
                temporal_stats = {
                    'time_series_length': len(time_series),
                    'mean_over_time': time_series['prediction_rounded'].mean(),
                    'std_over_time': time_series['prediction_rounded'].std(),
                    'trend_slope': None,
                    'trend_pvalue': None,
                    'autocorrelation_1': None,
                    'window_switches': 0,
                    'time_series_data': time_series.copy()
                }
                
                # Calculate trend
                if len(time_series) > 3:
                    x = np.arange(len(time_series))
                    y = time_series['prediction_rounded'].values
                    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
                    temporal_stats['trend_slope'] = slope
                    temporal_stats['trend_pvalue'] = p_value
                    
                    # Calculate autocorrelation
                    if len(y) > 5:
                        autocorr = np.corrcoef(y[:-1], y[1:])[0, 1]
                        temporal_stats['autocorrelation_1'] = autocorr if not np.isnan(autocorr) else 0
                    
                    # Count window switches
                    switches = np.sum(np.diff(y) != 0)
                    temporal_stats['window_switches'] = switches
                
                results[model_type][model_name] = temporal_stats
                
                logger.info(f"\n TEMPORAL - {model_type.upper()} - {model_name}:")
                logger.info(f"  Time series length: {temporal_stats['time_series_length']} periods")
                logger.info(f"  Mean window over time: {temporal_stats['mean_over_time']:.1f} months")
                logger.info(f"  Temporal std: {temporal_stats['std_over_time']:.1f} months")
                if temporal_stats['trend_slope'] is not None:
                    logger.info(f"  Trend slope: {temporal_stats['trend_slope']:.3f} months/period")
                    logger.info(f"  Trend p-value: {temporal_stats['trend_pvalue']:.3f}")
                if temporal_stats['autocorrelation_1'] is not None:
                    logger.info(f"  Autocorrelation (lag-1): {temporal_stats['autocorrelation_1']:.3f}")
                logger.info(f"  Window switches: {temporal_stats['window_switches']}")
                
                # Flag concerning patterns
                if temporal_stats['window_switches'] < 5:
                    logger.warning(f"    Very few window switches ({temporal_stats['window_switches']})")
                if temporal_stats['autocorrelation_1'] and temporal_stats['autocorrelation_1'] > 0.9:
                    logger.warning(f"    Very high autocorrelation ({temporal_stats['autocorrelation_1']:.3f}) - predictions too persistent")
        
        self.analysis_results['window_prediction']['temporal'] = results
        return results
    
    def create_distribution_plots(self):
        """Create individual high-quality PDF distribution plots for window predictions"""
        logger.info(" Creating window distribution plots...")
        
        if self.window_predictions is None:
            logger.warning(" Window predictions not loaded - skipping distribution plots")
            return
        
        def get_model_color(model_name):
            return DMH_MODEL_COLORS.get(model_name, DMH_COLORS['neutral_gray'])
        
        for model_type in ['macro', 'portfolio_aware']:
            models_of_type = self.window_predictions[self.window_predictions['model_type'] == model_type]
            
            if len(models_of_type) == 0:
                continue
            
            # 1. Histogram Distribution Plot
            fig, ax = plt.subplots(figsize=(12, 8))
            for model_name in models_of_type['model_name'].unique():
                if model_name == 'baseline_previous_month':
                    continue
                    
                model_data = models_of_type[models_of_type['model_name'] == model_name]
                predictions = [max(12, min(180, round(pred))) for pred in model_data['prediction']]
                    
                ax.hist(predictions, bins=range(12, 181, 6), alpha=0.7, 
                       label=f'{model_name.title()}', color=get_model_color(model_name), density=True)
            
            ax.axvline(x=120, color=DMH_COLORS['primary_red'], linestyle='--', alpha=0.8, linewidth=2, 
                      label='120mo Fixed Baseline')
            ax.set_xlabel('Predicted Window (months)')
            ax.set_ylabel('Density')
            ax.set_title(f'{model_type.title()} Models - Window Prediction Distributions', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f'window_distributions_{model_type}.pdf', dpi=300, bbox_inches='tight')
            plt.close()
            
            # 2. Box Plot
            fig, ax = plt.subplots(figsize=(12, 8))
            box_data = []
            box_labels = []
            box_colors = []
            
            for model_name in models_of_type['model_name'].unique():
                if model_name == 'baseline_previous_month':
                    continue  # Skip baseline_previous_month - focus on ML models only
                model_data = models_of_type[models_of_type['model_name'] == model_name]
                predictions = [max(12, min(180, round(pred))) for pred in model_data['prediction']]
                box_data.append(predictions)
                box_labels.append(model_name.title())
                box_colors.append(get_model_color(model_name))
            
            bp = ax.boxplot(box_data, labels=box_labels, patch_artist=True)
            for patch, color in zip(bp['boxes'], box_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            # Add 120mo fixed baseline reference line
            ax.axhline(y=120, color=DMH_COLORS['primary_red'], linestyle='--', alpha=0.8, linewidth=2, 
                      label='120mo Fixed Baseline')
            ax.set_ylabel('Predicted Window (months)')
            ax.set_title(f'{model_type.title()} Models - Window Prediction Box Plots', fontweight='bold')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
            ax.legend()
            
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f'window_boxplots_{model_type}.pdf', dpi=300, bbox_inches='tight')
            plt.close()
        
        logger.info(f" Saved individual distribution plots:")
        logger.info(f"  • {OUTPUT_DIR}/window_distributions_macro.pdf")
        logger.info(f"  • {OUTPUT_DIR}/window_distributions_portfolio_aware.pdf")
        logger.info(f"  • {OUTPUT_DIR}/window_boxplots_macro.pdf")
        logger.info(f"  • {OUTPUT_DIR}/window_boxplots_portfolio_aware.pdf")
    
    def create_temporal_plots(self):
        """Create individual high-quality PDF temporal plots for window predictions"""
        logger.info(" Creating temporal analysis plots...")
        
        if self.window_predictions is None:
            logger.warning(" Window predictions not loaded - skipping temporal plots")
            return
        
        def get_model_color(model_name):
            return DMH_MODEL_COLORS.get(model_name, DMH_COLORS['neutral_gray'])
        
        for model_type in ['macro', 'portfolio_aware']:
            models_of_type = self.window_predictions[self.window_predictions['model_type'] == model_type]
            
            if len(models_of_type) == 0:
                continue
            
            # Calculate oracle average for this model type
            if model_type == 'macro':
                # For macro: overall oracle average across all data points
                oracle_average = models_of_type['actual'].mean()
                oracle_description = "Overall Oracle Average"
            else:
                # For portfolio-aware: overall oracle average across portfolios 
                oracle_average = models_of_type['actual'].mean()
                oracle_description = "Overall Oracle Average (Across Portfolios)"
            
            logger.info(f" {model_type.title()} Oracle Average: {oracle_average:.1f} months")
            
            fig, ax = plt.subplots(figsize=(16, 8))
            
            for model_name in models_of_type['model_name'].unique():
                # Skip baseline_previous_month - focus on ML models only
                if model_name == 'baseline_previous_month':
                    continue
                    
                model_data = models_of_type[models_of_type['model_name'] == model_name]
                
                if model_type == 'macro':
                    time_series = model_data.groupby('test_date')['prediction'].first().reset_index()
                else:
                    time_series = model_data.groupby('test_date')['prediction'].mean().reset_index()
                
                time_series['prediction_rounded'] = time_series['prediction'].apply(lambda x: max(12, min(180, round(x))))
                time_series = time_series.sort_values('test_date')
                
                ax.plot(time_series['test_date'], time_series['prediction_rounded'], 
                       label=model_name.title(), marker='o', markersize=3, linewidth=2, 
                       color=get_model_color(model_name), alpha=0.8)
            
            # Add oracle average reference line instead of 120mo baseline
            ax.axhline(y=oracle_average, color=DMH_COLORS['primary_red'], linestyle='--', alpha=0.8, linewidth=2, 
                      label=f'{oracle_description} ({oracle_average:.1f}mo)')
            ax.set_ylabel('Predicted Window (months)')
            ax.set_xlabel('Date')
            ax.set_title(f'{model_type.title()} Models - Window Predictions Over Time', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f'temporal_analysis_{model_type}.pdf', dpi=300, bbox_inches='tight')
            plt.close()
        
        logger.info(f" Saved individual temporal plots:")
        logger.info(f"  • {OUTPUT_DIR}/temporal_analysis_macro.pdf")
        logger.info(f"  • {OUTPUT_DIR}/temporal_analysis_portfolio_aware.pdf")
    
    def create_prediction_accuracy_plots(self):
        """Create individual high-quality PDF prediction accuracy plots for window predictions"""
        logger.info(" Creating prediction accuracy analysis...")
        
        if self.window_predictions is None:
            logger.warning(" Window predictions not loaded - skipping accuracy plots")
            return
        
        def get_model_color(model_name):
            return DMH_MODEL_COLORS.get(model_name, DMH_COLORS['neutral_gray'])
        
        for model_type in ['macro', 'portfolio_aware']:
            models_of_type = self.window_predictions[self.window_predictions['model_type'] == model_type]
            
            if len(models_of_type) == 0:
                continue
            
            # 1. Scatter plot: Predicted vs Actual
            fig, ax = plt.subplots(figsize=(12, 10))
            for model_name in models_of_type['model_name'].unique():
                if model_name == 'baseline_previous_month':
                    continue
                    
                model_data = models_of_type[models_of_type['model_name'] == model_name]
                
                predictions = [max(12, min(180, round(pred))) for pred in model_data['prediction']]
                actuals = model_data['actual'].values
                
                ax.scatter(actuals, predictions, alpha=0.7, label=model_name.title(), 
                         s=30, color=get_model_color(model_name))
            
            # Add perfect prediction line
            min_val = min(ax.get_xlim()[0], ax.get_ylim()[0])
            max_val = max(ax.get_xlim()[1], ax.get_ylim()[1])
            ax.plot([min_val, max_val], [min_val, max_val], color=DMH_COLORS['dark_gray'], 
                   linestyle='--', alpha=0.8, linewidth=2, label='Perfect Prediction')
            
            ax.set_xlabel('Actual Optimal Window (months)')
            ax.set_ylabel('Predicted Window (months)')
            ax.set_title(f'{model_type.title()} Models - Predicted vs Actual Optimal Windows', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f'prediction_accuracy_scatter_{model_type}.pdf', dpi=300, bbox_inches='tight')
            plt.close()
            
            # 2. Error distribution
            fig, ax = plt.subplots(figsize=(12, 8))
            for model_name in models_of_type['model_name'].unique():
                if model_name == 'baseline_previous_month':
                    continue
                    
                model_data = models_of_type[models_of_type['model_name'] == model_name]
                
                predictions = np.array([max(12, min(180, round(pred))) for pred in model_data['prediction']])
                actuals = model_data['actual'].values
                errors = predictions - actuals
                
                ax.hist(errors, bins=30, alpha=0.7, label=model_name.title(), 
                       density=True, color=get_model_color(model_name))
            
            ax.axvline(x=0, color=DMH_COLORS['dark_gray'], linestyle='--', alpha=0.8, linewidth=2, label='Perfect Prediction')
            ax.set_xlabel('Prediction Error (months)')
            ax.set_ylabel('Density')
            ax.set_title(f'{model_type.title()} Models - Prediction Error Distribution', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f'prediction_errors_{model_type}.pdf', dpi=300, bbox_inches='tight')
            plt.close()
        
        logger.info(f" Saved individual prediction accuracy plots:")
        logger.info(f"  • {OUTPUT_DIR}/prediction_accuracy_scatter_macro.pdf")
        logger.info(f"  • {OUTPUT_DIR}/prediction_accuracy_scatter_portfolio_aware.pdf")
        logger.info(f"  • {OUTPUT_DIR}/prediction_errors_macro.pdf")
        logger.info(f"  • {OUTPUT_DIR}/prediction_errors_portfolio_aware.pdf")
    
    def create_portfolio_classification_plots(self):
        """Create plots comparing good portfolios vs problematic portfolios"""
        logger.info("🏢 Creating portfolio classification analysis...")
        
        if self.window_predictions is None:
            logger.warning(" Window predictions not loaded - skipping portfolio plots")
            return
        
        # Check if portfolio column exists
        if 'portfolio' not in self.window_predictions.columns:
            logger.warning(" No portfolio column in window predictions - skipping portfolio analysis")
            return
        
        # Add portfolio classification to predictions
        self.window_predictions['portfolio_class'] = self.window_predictions['portfolio'].apply(self.get_portfolio_classification)
        
        classified_data = self.window_predictions[
            self.window_predictions['portfolio_class'].isin(['problematic', 'well_explained'])
        ].copy()
        
        if len(classified_data) == 0:
            logger.warning(" No classified portfolio data found - skipping portfolio analysis")
            return
        
        colors = {'problematic': DMH_COLORS['primary_red'], 'well_explained': DMH_COLORS['secondary_green']}
        
        # 1. Actual optimal windows comparison
        fig, ax = plt.subplots(figsize=(12, 8))
        
        for portfolio_class in ['problematic', 'well_explained']:
            class_data = classified_data[classified_data['portfolio_class'] == portfolio_class]
            if len(class_data) > 0:
                ax.hist(class_data['actual'], bins=range(12, 181, 6), alpha=0.7, 
                       label=f'{portfolio_class.title()} Portfolios', 
                       color=colors[portfolio_class], density=True)
        
                    # Add baseline performance for comparison if 120mo baseline data available
            if self.baseline_120mo_data is not None:
                baseline_120_actual = []
                for portfolio_class in ['problematic', 'well_explained']:
                    class_baseline = self.baseline_120mo_data[
                        self.baseline_120mo_data['portfolio_class'] == portfolio_class
                    ]
                    if len(class_baseline) > 0:
                        baseline_120_actual.extend(class_baseline['predicted_window'].tolist())
                
                if baseline_120_actual:
                    ax.hist(baseline_120_actual, bins=range(12, 181, 6), alpha=0.5, 
                           label='120mo Fixed Baseline', color=DMH_COLORS['neutral_gray'], 
                           histtype='step', linewidth=2, density=True)
        ax.set_xlabel('Actual Optimal Window (months)')
        ax.set_ylabel('Density')
        ax.set_title('Actual Optimal Windows: Problematic vs Well-Explained Portfolios', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'portfolio_classification_actual_windows.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Return prediction MAE by portfolio class for each model (from economic evaluation)
        if self.economic_performance is not None:
            self._create_portfolio_mae_performance_plots()
        else:
            logger.warning(" No economic performance data - skipping portfolio MAE plots")
        
        # 3. Summary statistics table
        logger.info("\n PORTFOLIO CLASSIFICATION SUMMARY:")
        logger.info("-" * 50)
        
        for portfolio_class in ['problematic', 'well_explained']:
            class_data = classified_data[classified_data['portfolio_class'] == portfolio_class]
            if len(class_data) > 0:
                actual_mean = class_data['actual'].mean()
                actual_std = class_data['actual'].std()
                pred_mean = np.mean([max(12, min(180, round(pred))) for pred in class_data['prediction']])
                pred_std = np.std([max(12, min(180, round(pred))) for pred in class_data['prediction']])
                
                logger.info(f"{portfolio_class.title()} Portfolios:")
                logger.info(f"  Actual optimal windows: {actual_mean:.1f} ± {actual_std:.1f} months")
                logger.info(f"  Predicted windows: {pred_mean:.1f} ± {pred_std:.1f} months")
        
        logger.info(f" Saved portfolio classification plots:")
        logger.info(f"  • {OUTPUT_DIR}/portfolio_classification_actual_windows.pdf")
        logger.info(f"  • {OUTPUT_DIR}/portfolio_classification_predictions_macro.pdf")
        logger.info(f"  • {OUTPUT_DIR}/portfolio_classification_predictions_portfolio_aware.pdf")
    
    def _create_portfolio_mae_performance_plots(self):
        """Create plots showing return prediction MAE by portfolio classification for each model"""
        logger.info(" Creating portfolio MAE performance plots...")
        
        # Separate models by type
        macro_models = self.economic_performance[self.economic_performance['Model Type'] == 'Macro']
        portfolio_models = self.economic_performance[self.economic_performance['Model Type'] == 'Portfolio Aware']
        
        colors = {'problematic': DMH_COLORS['primary_red'], 'well_explained': DMH_COLORS['secondary_green']}
        
        for model_type, models_df in [('macro', macro_models), ('portfolio_aware', portfolio_models)]:
            if len(models_df) == 0:
                continue
            
            fig, ax = plt.subplots(figsize=(14, 8))
            
            # Extract model names and MAE data
            model_names = []
            overall_maes = []
            problematic_maes = []
            well_explained_maes = []
            
            for _, row in models_df.iterrows():
                model_name = row['Model Name'].replace('_', ' ').title()
                if 'baseline' in model_name.lower():
                    continue
                    
                model_names.append(model_name)
                overall_maes.append(row.get('MAE (%)', 0))
                problematic_maes.append(row.get('Problematic Portfolios MAE (%)', 0))
                well_explained_maes.append(row.get('Well Explained Portfolios MAE (%)', 0))
            
            if len(model_names) == 0:
                continue
                
            # Create grouped bar chart
            x_pos = np.arange(len(model_names))
            width = 0.25
            
            bars1 = ax.bar(x_pos - width, overall_maes, width, 
                          label='Overall MAE', color=DMH_COLORS['primary_blue'], alpha=0.8)
            bars2 = ax.bar(x_pos, problematic_maes, width,
                          label='Problematic Portfolios MAE', color=colors['problematic'], alpha=0.8)
            bars3 = ax.bar(x_pos + width, well_explained_maes, width,
                          label='Well-Explained Portfolios MAE', color=colors['well_explained'], alpha=0.8)
            
            # Add value labels on bars
            for bars in [bars1, bars2, bars3]:
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                           f'{height:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=9)
            
            # Find 120mo baseline MAE for reference
            baseline_mae = None
            baseline_data = self.economic_performance[
                (self.economic_performance['Model Type'] == 'Baseline') & 
                (self.economic_performance['Model Name'].str.contains('120Mo', case=False))
            ]
            if len(baseline_data) > 0:
                baseline_mae = baseline_data.iloc[0].get('MAE (%)', None)
                if baseline_mae:
                    ax.axhline(y=baseline_mae, color=DMH_COLORS['neutral_gray'], 
                             linestyle='--', alpha=0.8, linewidth=2, 
                             label=f'120mo Fixed Baseline ({baseline_mae:.2f}%)')
            
            ax.set_xlabel('Model')
            ax.set_ylabel('Return Prediction MAE (%)')
            ax.set_title(f'{model_type.title()} Models - Return Prediction MAE by Portfolio Classification', 
                        fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(model_names, rotation=45, ha='right')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Set reasonable y-axis limits
            max_mae = max(max(overall_maes), max(problematic_maes), max(well_explained_maes))
            ax.set_ylim(0, max_mae * 1.1)
            
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f'portfolio_classification_predictions_{model_type}.pdf', dpi=300, bbox_inches='tight')
            plt.close()
        
            # Log the performance data
            logger.info(f"\n {model_type.upper()} MODELS - RETURN PREDICTION MAE BY PORTFOLIO:")
            logger.info("-" * 60)
            for i, name in enumerate(model_names):
                logger.info(f"{name}:")
                logger.info(f"  Overall MAE: {overall_maes[i]:.3f}%")
                logger.info(f"  Problematic Portfolios MAE: {problematic_maes[i]:.3f}%")
                logger.info(f"  Well-Explained Portfolios MAE: {well_explained_maes[i]:.3f}%")
                
                # Calculate performance difference
                prob_vs_well = problematic_maes[i] - well_explained_maes[i]
                if prob_vs_well > 0:
                    logger.info(f"   Problematic portfolios are {prob_vs_well:.3f}% HARDER to predict")
                else:
                    logger.info(f"   Well-explained portfolios are {abs(prob_vs_well):.3f}% HARDER to predict")
                
                if baseline_mae:
                    improvement = baseline_mae - overall_maes[i]
                    if improvement > 0:
                        logger.info(f"   {improvement:.3f}% improvement over 120mo baseline")
                    else:
                        logger.info(f"   {abs(improvement):.3f}% worse than 120mo baseline")
    
    def load_oracle_window_data(self):
        """Load oracle window data for stress period analysis"""
        logger.info(" Loading oracle window data for stress analysis...")
        
        # Load overall oracle (macro) data
        overall_oracle_path = LOOKBACK_RESULTS_1M / 'optimal_windows_overall.csv'
        portfolio_oracle_path = LOOKBACK_RESULTS_1M / 'oracle_results_portfolio_specific.csv'
        
        self.oracle_overall = None
        self.oracle_portfolio_specific = None
        
        if overall_oracle_path.exists():
            self.oracle_overall = pd.read_csv(overall_oracle_path)
            self.oracle_overall['date'] = pd.to_datetime(self.oracle_overall['date'])
            logger.info(f" Loaded overall oracle data: {len(self.oracle_overall)} records")
        else:
            logger.warning(" Overall oracle data not found")
            
        if portfolio_oracle_path.exists():
            self.oracle_portfolio_specific = pd.read_csv(portfolio_oracle_path)
            self.oracle_portfolio_specific['date'] = pd.to_datetime(self.oracle_portfolio_specific['date'])
            logger.info(f" Loaded portfolio-specific oracle data: {len(self.oracle_portfolio_specific)} records")
        else:
            logger.warning(" Portfolio-specific oracle data not found")
    
    def analyze_oracle_stress_period_direction_changes(self):
        """Analyze the hardness of predicting window direction changes during stress periods for oracles"""
        logger.info(" Analyzing oracle window direction changes during stress periods...")
        
        # Define NBER recession periods (stress periods) 
        recession_periods = [
            ('1973-11-01', '1975-03-01', 'Oil Crisis'),
            ('1980-01-01', '1980-07-01', 'Early 1980s Recession I'),
            ('1981-07-01', '1982-11-01', 'Early 1980s Recession II'),
            ('1990-07-01', '1991-03-01', 'Gulf War Recession'),
            ('2001-03-01', '2001-11-01', 'Dot-com/9-11 Recession'),
            ('2007-12-01', '2009-06-01', 'Great Financial Crisis'),
            ('2020-02-01', '2020-04-01', 'COVID-19 Recession')
        ]
        
        # Convert to datetime
        recession_periods = [(pd.to_datetime(start), pd.to_datetime(end), name) 
                           for start, end, name in recession_periods]
        
        results = {}
        
        # Analyze macro oracle (overall)
        if self.oracle_overall is not None:
            logger.info("\n MACRO ORACLE - Stress Period Direction Analysis:")
            macro_results = self._analyze_oracle_direction_changes(
                self.oracle_overall, recession_periods, 'macro'
            )
            results['macro'] = macro_results
        
        # Analyze portfolio-specific oracle  
        if self.oracle_portfolio_specific is not None:
            logger.info("\n🏢 PORTFOLIO-SPECIFIC ORACLE - Stress Period Direction Analysis:")
            portfolio_results = self._analyze_oracle_direction_changes(
                self.oracle_portfolio_specific, recession_periods, 'portfolio_specific'
            )
            results['portfolio_specific'] = portfolio_results
        
        self.oracle_stress_results = results
        return results
    
    def _analyze_oracle_direction_changes(self, oracle_data, recession_periods, oracle_type):
        """Helper function to analyze direction changes for a specific oracle type"""
        
        results = {
            'recession_analysis': {},
            'overall_stats': {},
            'direction_changes': []
        }
        
        if oracle_type == 'macro':
            # For macro oracle, analyze overall optimal window changes
            oracle_data_sorted = oracle_data.sort_values('date')
            oracle_data_sorted['window_change'] = oracle_data_sorted['optimal_window'].diff()
            oracle_data_sorted['direction'] = oracle_data_sorted['window_change'].apply(
                lambda x: 'increase' if x > 0 else ('decrease' if x < 0 else 'no_change')
            )
            analysis_data = oracle_data_sorted
            
        else:  # portfolio_specific
            # For portfolio-specific, analyze average window changes across portfolios per date
            avg_windows = oracle_data.groupby('date')['optimal_window'].mean().reset_index()
            avg_windows = avg_windows.sort_values('date')
            avg_windows['window_change'] = avg_windows['optimal_window'].diff()
            avg_windows['direction'] = avg_windows['window_change'].apply(
                lambda x: 'increase' if x > 0 else ('decrease' if x < 0 else 'no_change')
            )
            analysis_data = avg_windows
        
        # Overall statistics
        total_changes = len(analysis_data[analysis_data['direction'] != 'no_change'])
        increases = len(analysis_data[analysis_data['direction'] == 'increase'])
        decreases = len(analysis_data[analysis_data['direction'] == 'decrease'])
        
        results['overall_stats'] = {
            'total_periods': len(analysis_data),
            'total_changes': total_changes,
            'increases': increases,
            'decreases': decreases,
            'increase_pct': (increases / total_changes * 100) if total_changes > 0 else 0,
            'decrease_pct': (decreases / total_changes * 100) if total_changes > 0 else 0
        }
        
        logger.info(f"  Overall Stats ({oracle_type.upper()}):")
        logger.info(f"    Total periods: {results['overall_stats']['total_periods']}")
        logger.info(f"    Total direction changes: {total_changes}")
        logger.info(f"    Increases: {increases} ({results['overall_stats']['increase_pct']:.1f}%)")
        logger.info(f"    Decreases: {decreases} ({results['overall_stats']['decrease_pct']:.1f}%)")
        
        # Analyze each recession period
        for start_date, end_date, recession_name in recession_periods:
            # Filter data for recession period
            recession_data = analysis_data[
                (analysis_data['date'] >= start_date) & 
                (analysis_data['date'] <= end_date)
            ].copy()
            
            if len(recession_data) == 0:
                continue
                
            # Calculate direction changes during recession
            recession_changes = len(recession_data[recession_data['direction'] != 'no_change'])
            recession_increases = len(recession_data[recession_data['direction'] == 'increase'])
            recession_decreases = len(recession_data[recession_data['direction'] == 'decrease'])
            
            recession_stats = {
                'name': recession_name,
                'start_date': start_date,
                'end_date': end_date,
                'total_periods': len(recession_data),
                'total_changes': recession_changes,
                'increases': recession_increases,
                'decreases': recession_decreases,
                'increase_pct': (recession_increases / recession_changes * 100) if recession_changes > 0 else 0,
                'decrease_pct': (recession_decreases / recession_changes * 100) if recession_changes > 0 else 0,
                'avg_window': recession_data['optimal_window'].mean(),
                'window_volatility': recession_data['optimal_window'].std()
            }
            
            results['recession_analysis'][recession_name] = recession_stats
            
            logger.info(f"\n  {recession_name} ({start_date.strftime('%Y-%m')} to {end_date.strftime('%Y-%m')}):")
            logger.info(f"    Periods in recession: {len(recession_data)}")
            logger.info(f"    Direction changes: {recession_changes}")
            logger.info(f"    Increases: {recession_increases} ({recession_stats['increase_pct']:.1f}%)")
            logger.info(f"    Decreases: {recession_decreases} ({recession_stats['decrease_pct']:.1f}%)")
            logger.info(f"    Average window: {recession_stats['avg_window']:.1f} months")
            logger.info(f"    Window volatility: {recession_stats['window_volatility']:.1f} months")
            
            balance_score = abs(recession_stats['increase_pct'] - 50)  
            if balance_score < 20:
                logger.info(f"    🚨 HIGH DIRECTIONAL UNPREDICTABILITY (balance score: {balance_score:.1f})")
            elif balance_score < 35:
                logger.info(f"      Moderate directional unpredictability (balance score: {balance_score:.1f})")
            else:
                logger.info(f"     Clear directional bias (balance score: {balance_score:.1f})")
        
        return results
    
    def create_oracle_stress_direction_plots(self):
        """Create visualization of oracle window direction changes during stress periods"""
        logger.info(" Creating oracle stress period direction change plots...")
        
        if not hasattr(self, 'oracle_stress_results'):
            logger.warning(" Oracle stress analysis not completed - skipping plots")
            return
        
        oracle_types = ['macro', 'portfolio_specific']
        colors = {'increase': DMH_COLORS['secondary_green'], 'decrease': DMH_COLORS['primary_red']}
        
        for oracle_type in oracle_types:
            if oracle_type not in self.oracle_stress_results:
                continue
                
            results = self.oracle_stress_results[oracle_type]
            
            fig, axes = plt.subplots(1, 2, figsize=(16, 8))
            
            # Plot 1: Overall vs Recession Direction Changes (Bar Chart)
            ax1 = axes[0]
            
            # Overall stats
            overall = results['overall_stats']
            recession_data = results['recession_analysis']
            
            # Aggregate recession stats
            total_recession_increases = sum([r['increases'] for r in recession_data.values()])
            total_recession_decreases = sum([r['decreases'] for r in recession_data.values()])
            total_recession_changes = total_recession_increases + total_recession_decreases
            
            recession_increase_pct = (total_recession_increases / total_recession_changes * 100) if total_recession_changes > 0 else 0
            recession_decrease_pct = (total_recession_decreases / total_recession_changes * 100) if total_recession_changes > 0 else 0
            
            categories = ['Overall Period', 'Recession Periods']
            increase_pcts = [overall['increase_pct'], recession_increase_pct]
            decrease_pcts = [overall['decrease_pct'], recession_decrease_pct]
            
            x_pos = np.arange(len(categories))
            width = 0.35
            
            bars1 = ax1.bar(x_pos - width/2, increase_pcts, width, label='Increases', 
                           color=colors['increase'], alpha=0.8)
            bars2 = ax1.bar(x_pos + width/2, decrease_pcts, width, label='Decreases',
                           color=colors['decrease'], alpha=0.8)
            
            # Add percentage labels on bars
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                           f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
            
            ax1.set_ylabel('Percentage of Direction Changes')
            ax1.set_title(f'{oracle_type.title().replace("_", " ")} Oracle - Direction Changes: Overall vs Recession Periods', 
                         fontweight='bold')
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels(categories)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.set_ylim(0, 100)
            
            ax1.axhline(y=50, color=DMH_COLORS['dark_gray'], linestyle='--', alpha=0.8, linewidth=1)
            ax1.text(0.5, 52, 'Perfect Unpredictability', ha='center', va='bottom', 
                    color=DMH_COLORS['dark_gray'], fontsize=10, alpha=0.8)
            
            # Plot 2: Individual Recession Periods (Horizontal Bar Chart)
            ax2 = axes[1]
            
            recession_names = list(recession_data.keys())
            y_pos = np.arange(len(recession_names))
            increase_values = [recession_data[name]['increase_pct'] for name in recession_names]
            decrease_values = [recession_data[name]['decrease_pct'] for name in recession_names]
            
            bars1 = ax2.barh(y_pos - 0.2, increase_values, 0.4, label='Increases', 
                            color=colors['increase'], alpha=0.8)
            bars2 = ax2.barh(y_pos + 0.2, decrease_values, 0.4, label='Decreases',
                            color=colors['decrease'], alpha=0.8)
            
            # Add percentage labels
            for i, (inc, dec) in enumerate(zip(increase_values, decrease_values)):
                ax2.text(inc + 2, i - 0.2, f'{inc:.1f}%', va='center', fontweight='bold', fontsize=9)
                ax2.text(dec + 2, i + 0.2, f'{dec:.1f}%', va='center', fontweight='bold', fontsize=9)
            
            ax2.set_xlabel('Percentage of Direction Changes')
            ax2.set_title(f'{oracle_type.title().replace("_", " ")} Oracle - Direction Changes by Recession', 
                         fontweight='bold')
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels([name.replace(' Recession', '') for name in recession_names])
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            ax2.set_xlim(0, 100)
            
            # Add 50% reference line
            ax2.axvline(x=50, color=DMH_COLORS['dark_gray'], linestyle='--', alpha=0.8, linewidth=1)
            
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f'oracle_stress_period_direction_analysis_{oracle_type}.pdf', dpi=300, bbox_inches='tight')
            plt.close()
        
        # Create detailed hardness analysis plot
        self._create_hardness_analysis_plot()
        
        # Create average window levels during recessions plot
        self._create_oracle_recession_window_levels_plot()
        
        logger.info(f" Saved oracle stress period direction plots:")
        logger.info(f"  • {OUTPUT_DIR}/oracle_stress_period_direction_analysis_macro.pdf")
        logger.info(f"  • {OUTPUT_DIR}/oracle_stress_period_direction_analysis_portfolio_specific.pdf")
        logger.info(f"  • {OUTPUT_DIR}/oracle_directional_hardness_analysis.pdf")
        logger.info(f"  • {OUTPUT_DIR}/oracle_recession_window_levels.pdf")
    
    def _create_hardness_analysis_plot(self):
        """Create a detailed hardness analysis plot showing unpredictability scores"""
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        oracle_types = ['macro', 'portfolio_specific']
        hardness_data = {}
        
        for oracle_type in oracle_types:
            if oracle_type not in self.oracle_stress_results:
                continue
                
            results = self.oracle_stress_results[oracle_type]
            recession_data = results['recession_analysis']
            
            hardness_scores = []
            recession_names = []
            
            for name, stats in recession_data.items():
                balance_score = abs(stats['increase_pct'] - 50)
                hardness_score = 50 - balance_score  
                hardness_scores.append(hardness_score)
                recession_names.append(name.replace(' Recession', ''))
            
            hardness_data[oracle_type] = {
                'names': recession_names,
                'scores': hardness_scores
            }
        
        # Create grouped bar chart
        if len(hardness_data) == 2:
            x_pos = np.arange(len(hardness_data['macro']['names'])) 
            width = 0.35
            
            bars1 = ax.bar(x_pos - width/2, hardness_data['macro']['scores'], width,
                          label='Macro Oracle', color=DMH_COLORS['primary_blue'], alpha=0.8)
            bars2 = ax.bar(x_pos + width/2, hardness_data['portfolio_specific']['scores'], width,
                          label='Portfolio-Specific Oracle', color=DMH_COLORS['secondary_green'], alpha=0.8)
            
            # Add value labels
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                           f'{height:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
            
            ax.set_xticks(x_pos)
            ax.set_xticklabels(hardness_data['macro']['names'], rotation=45, ha='right')
        
        ax.set_ylabel('Directional Unpredictability Score')
        ax.set_title('Oracle Window Direction Prediction Hardness During Recessions\n(Higher Score = More Unpredictable)', 
                    fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 50)
        
        # Add interpretation zones
        ax.axhspan(40, 50, alpha=0.2, color=DMH_COLORS['primary_red'], label='Very Hard to Predict')
        ax.axhspan(30, 40, alpha=0.2, color=DMH_COLORS['secondary_orange'], label='Moderately Hard')
        ax.axhspan(0, 30, alpha=0.2, color=DMH_COLORS['secondary_green'], label='Clear Directional Bias')
        
        # Add text annotations for interpretation 
        ax.text(0.02, 0.95, 'Interpretation:', transform=ax.transAxes, fontweight='bold', va='top')
        ax.text(0.02, 0.90, '• High scores (>40): Very unpredictable direction changes', transform=ax.transAxes, va='top', fontsize=10)
        ax.text(0.02, 0.86, '• Medium scores (30-40): Moderate unpredictability', transform=ax.transAxes, va='top', fontsize=10)
        ax.text(0.02, 0.82, '• Low scores (<30): Clear directional bias exists', transform=ax.transAxes, va='top', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'oracle_directional_hardness_analysis.pdf', dpi=300, bbox_inches='tight')
        plt.close()

    def _create_oracle_recession_window_levels_plot(self):
        """Create a plot showing average oracle window levels during each recession period"""
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))
        
        oracle_types = ['macro', 'portfolio_specific']
        colors = {'macro': DMH_COLORS['primary_blue'], 'portfolio_specific': DMH_COLORS['secondary_green']}
        
        # Extract recession data
        recession_names = []
        macro_avg_windows = []
        portfolio_avg_windows = []
        overall_macro_avg = None
        overall_portfolio_avg = None
        
        if 'macro' in self.oracle_stress_results:
            macro_results = self.oracle_stress_results['macro']
            overall_macro_avg = self.oracle_stress_results['macro']['overall_stats']['total_periods']  
            
            for name, stats in macro_results['recession_analysis'].items():
                if name not in recession_names:
                    recession_names.append(name)
                macro_avg_windows.append(stats['avg_window'])
        
        if 'portfolio_specific' in self.oracle_stress_results:
            portfolio_results = self.oracle_stress_results['portfolio_specific']
            
            for name, stats in portfolio_results['recession_analysis'].items():
                if name not in [r for r in recession_names]:  
                    recession_names.append(name)
                portfolio_avg_windows.append(stats['avg_window'])
        
        # Calculate overall averages from the oracle data
        if self.oracle_overall is not None:
            overall_macro_avg = self.oracle_overall['optimal_window'].mean()
        if self.oracle_portfolio_specific is not None:
            overall_portfolio_avg = self.oracle_portfolio_specific.groupby('date')['optimal_window'].mean().mean()
        
        # Create the main comparison plot
        x_pos = np.arange(len(recession_names))
        width = 0.35
        
        bars1 = ax1.bar(x_pos - width/2, macro_avg_windows, width,
                       label='Macro Oracle', color=colors['macro'], alpha=0.8)
        bars2 = ax1.bar(x_pos + width/2, portfolio_avg_windows, width,
                       label='Portfolio-Specific Oracle', color=colors['portfolio_specific'], alpha=0.8)
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{height:.0f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        # Add overall average reference lines
        if overall_macro_avg:
            ax1.axhline(y=overall_macro_avg, color=colors['macro'], linestyle='--', alpha=0.6, linewidth=2,
                       label=f'Macro Overall Avg ({overall_macro_avg:.0f}mo)')
        if overall_portfolio_avg:
            ax1.axhline(y=overall_portfolio_avg, color=colors['portfolio_specific'], linestyle='--', alpha=0.6, linewidth=2,
                       label=f'Portfolio Overall Avg ({overall_portfolio_avg:.0f}mo)')
        
        ax1.set_ylabel('Average Optimal Window (months)')
        ax1.set_title('Oracle Window Levels During Recession Periods vs Overall Average', fontweight='bold')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels([name.replace(' Recession', '') for name in recession_names], rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Create a difference plot showing how recession windows differ from overall average
        macro_differences = []
        portfolio_differences = []
        
        for avg_window in macro_avg_windows:
            if overall_macro_avg:
                macro_differences.append(avg_window - overall_macro_avg)
            else:
                macro_differences.append(0)
                
        for avg_window in portfolio_avg_windows:
            if overall_portfolio_avg:
                portfolio_differences.append(avg_window - overall_portfolio_avg)
            else:
                portfolio_differences.append(0)
        
        # Color bars based on positive/negative differences
        macro_colors = [colors['macro'] if x >= 0 else DMH_COLORS['primary_red'] for x in macro_differences]
        portfolio_colors = [colors['portfolio_specific'] if x >= 0 else DMH_COLORS['primary_red'] for x in portfolio_differences]
        
        bars3 = ax2.bar(x_pos - width/2, macro_differences, width,
                       label='Macro Oracle', color=macro_colors, alpha=0.8)
        bars4 = ax2.bar(x_pos + width/2, portfolio_differences, width,
                       label='Portfolio-Specific Oracle', color=portfolio_colors, alpha=0.8)
        
        # Add value labels on difference bars
        for bars in [bars3, bars4]:
            for bar in bars:
                height = bar.get_height()
                label_y = height + 1 if height >= 0 else height - 1
                ax2.text(bar.get_x() + bar.get_width()/2., label_y,
                        f'{height:+.0f}', ha='center', va='bottom' if height >= 0 else 'top', 
                        fontweight='bold', fontsize=10)
        
        # Add zero reference line
        ax2.axhline(y=0, color=DMH_COLORS['dark_gray'], linestyle='-', alpha=0.8, linewidth=1)
        
        ax2.set_ylabel('Window Difference from Overall Average (months)')
        ax2.set_title('Recession Window Deviations from Overall Average\n(Positive = Longer Windows, Negative = Shorter Windows)', 
                     fontweight='bold')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels([name.replace(' Recession', '') for name in recession_names], rotation=45, ha='right')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add interpretation text
        ax2.text(0.02, 0.95, 'Interpretation:', transform=ax2.transAxes, fontweight='bold', va='top')
        ax2.text(0.02, 0.90, '• Positive values: Recessions favor longer windows than normal', transform=ax2.transAxes, va='top', fontsize=10)
        ax2.text(0.02, 0.86, '• Negative values: Recessions favor shorter windows than normal', transform=ax2.transAxes, va='top', fontsize=10)
        ax2.text(0.02, 0.82, '• Large absolute values: Strong recession-specific patterns', transform=ax2.transAxes, va='top', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'oracle_recession_window_levels.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Log the findings
        logger.info(f"\n ORACLE WINDOW LEVELS DURING RECESSIONS:")
        logger.info("-" * 50)
        if overall_macro_avg:
            logger.info(f"Macro Oracle Overall Average: {overall_macro_avg:.1f} months")
        if overall_portfolio_avg:
            logger.info(f"Portfolio Oracle Overall Average: {overall_portfolio_avg:.1f} months")
            
        logger.info("\nRecession Period Averages:")
        for i, name in enumerate(recession_names):
            logger.info(f"\n{name}:")
            if i < len(macro_avg_windows):
                macro_diff = macro_differences[i] if i < len(macro_differences) else 0
                logger.info(f"  Macro Oracle: {macro_avg_windows[i]:.1f} months ({macro_diff:+.1f} vs overall)")
            if i < len(portfolio_avg_windows):
                portfolio_diff = portfolio_differences[i] if i < len(portfolio_differences) else 0
                logger.info(f"  Portfolio Oracle: {portfolio_avg_windows[i]:.1f} months ({portfolio_diff:+.1f} vs overall)")
    
    def create_oracle_mae_analysis(self):
        """Create plots showing best vs worst Oracle MAE years"""
        logger.info(" Creating Oracle MAE analysis...")
        
        if self.oracle_data is None:
            logger.warning(" No oracle data available - skipping Oracle MAE analysis")
            return
        
        # Try to find MAE column in oracle data
        mae_columns = [col for col in self.oracle_data.columns if 'mae' in col.lower() or 'error' in col.lower()]
        
        if not mae_columns:
            logger.warning(" No MAE column found in oracle data - skipping Oracle MAE analysis")
            return
        
        mae_col = mae_columns[0]  # Use first MAE column found
        logger.info(f"Using MAE column: {mae_col}")
        
        # Calculate annual MAE
        if 'date' in self.oracle_data.columns:
            self.oracle_data['year'] = self.oracle_data['date'].dt.year
            annual_mae = self.oracle_data.groupby('year')[mae_col].mean().reset_index()
        else:
            logger.warning(" No date column in oracle data - skipping Oracle MAE analysis")
            return
        
        # Identify best and worst years
        annual_mae = annual_mae.sort_values(mae_col)
        n_years = len(annual_mae)
        n_top = max(3, n_years // 10)  # Top 10% or at least 3 years
        
        best_years = annual_mae.head(n_top)
        worst_years = annual_mae.tail(n_top)
        
        # 1. Annual MAE over time
        fig, ax = plt.subplots(figsize=(16, 8))
        
        bars = ax.bar(annual_mae['year'], annual_mae[mae_col], alpha=0.7, color=DMH_COLORS['light_blue'])
        
        # Highlight best and worst years
        for year in best_years['year']:
            idx = annual_mae[annual_mae['year'] == year].index[0]
            bars[idx].set_color(DMH_COLORS['secondary_green'])
            bars[idx].set_alpha(0.8)
        
        for year in worst_years['year']:
            idx = annual_mae[annual_mae['year'] == year].index[0]
            bars[idx].set_color(DMH_COLORS['primary_red'])
            bars[idx].set_alpha(0.8)
        
        ax.set_xlabel('Year')
        ax.set_ylabel(f'Oracle {mae_col} (%)')
        ax.set_title('Oracle MAE Performance Over Time', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=DMH_COLORS['secondary_green'], alpha=0.8, label=f'Best {n_top} Years'),
            Patch(facecolor=DMH_COLORS['primary_red'], alpha=0.8, label=f'Worst {n_top} Years'),
            Patch(facecolor=DMH_COLORS['light_blue'], alpha=0.7, label='Other Years')
        ]
        ax.legend(handles=legend_elements)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'oracle_mae_over_time.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Compare actual optimal windows in best vs worst years
        if 'actual' in self.predictions.columns and 'test_date' in self.predictions.columns:
            self.predictions['year'] = self.predictions['test_date'].dt.year
            
            best_year_predictions = self.predictions[self.predictions['year'].isin(best_years['year'])]
            worst_year_predictions = self.predictions[self.predictions['year'].isin(worst_years['year'])]
            
            fig, ax = plt.subplots(figsize=(12, 8))
            
            if len(best_year_predictions) > 0:
                ax.hist(best_year_predictions['actual'], bins=range(12, 181, 6), 
                       alpha=0.7, label=f'Best MAE Years (n={len(best_years)})', 
                       color=DMH_COLORS['secondary_green'], density=True)
            
            if len(worst_year_predictions) > 0:
                ax.hist(worst_year_predictions['actual'], bins=range(12, 181, 6), 
                       alpha=0.7, label=f'Worst MAE Years (n={len(worst_years)})', 
                       color=DMH_COLORS['primary_red'], density=True)
            
            # Add 120mo fixed baseline comparison if available
            if self.baseline_120mo_data is not None:
                baseline_120_windows = []
                best_baseline = self.baseline_120mo_data[
                    self.baseline_120mo_data['date'].dt.year.isin(best_years['year'])
                ]
                worst_baseline = self.baseline_120mo_data[
                    self.baseline_120mo_data['date'].dt.year.isin(worst_years['year'])
                ]
                
                if len(best_baseline) > 0:
                    ax.hist(best_baseline['predicted_window'], bins=range(12, 181, 6), 
                           alpha=0.5, label='120mo Fixed (Best Years)', 
                           color=DMH_COLORS['light_green'], density=True, histtype='step', linewidth=2)
                
                if len(worst_baseline) > 0:
                    ax.hist(worst_baseline['predicted_window'], bins=range(12, 181, 6), 
                           alpha=0.5, label='120mo Fixed (Worst Years)', 
                           color=DMH_COLORS['light_red'], density=True, histtype='step', linewidth=2)
            ax.set_xlabel('Actual Optimal Window (months)')
            ax.set_ylabel('Density')
            ax.set_title('Actual Optimal Windows: Best vs Worst Oracle MAE Years', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / 'oracle_mae_optimal_windows_comparison.pdf', dpi=300, bbox_inches='tight')
            plt.close()
        
        # Log findings
        logger.info(f"\n ORACLE MAE ANALYSIS:")
        logger.info("-" * 40)
        logger.info(f"Best {n_top} years (lowest MAE): {list(best_years['year'])}")
        logger.info(f"  Mean MAE: {best_years[mae_col].mean():.3f}%")
        logger.info(f"Worst {n_top} years (highest MAE): {list(worst_years['year'])}")
        logger.info(f"  Mean MAE: {worst_years[mae_col].mean():.3f}%")
        logger.info(f"Overall MAE range: {annual_mae[mae_col].min():.3f}% - {annual_mae[mae_col].max():.3f}%")
        
        logger.info(f" Saved Oracle MAE analysis plots:")
        logger.info(f"  • {OUTPUT_DIR}/oracle_mae_over_time.pdf")
        logger.info(f"  • {OUTPUT_DIR}/oracle_mae_optimal_windows_comparison.pdf")
    
    def analyze_portfolio_mae_performance(self):
        """Analyze MAE performance of ML models vs 120mo fixed baseline on problematic/well-explained portfolios"""
        logger.info(" Analyzing MAE performance vs 120mo Fixed Baseline by portfolio classification...")
        
        # Add portfolio classification to predictions
        if 'portfolio_class' not in self.predictions.columns:
            self.predictions['portfolio_class'] = self.predictions['portfolio'].apply(self.get_portfolio_classification)
        
        # Filter for classified portfolios and exclude baseline_previous_month
        classified_data = self.predictions[
            (self.predictions['portfolio_class'].isin(['problematic', 'well_explained'])) &
            (self.predictions['model_name'] != 'baseline_previous_month')
        ].copy()
        
        if len(classified_data) == 0:
            logger.warning(" No classified portfolio data found")
            return
        
        # Get 120mo fixed baseline MAE stats
        baseline_120mo_stats = self.get_120mo_baseline_mae_stats()
        
        results = {}
        
        for model_type in ['macro', 'portfolio_aware']:
            models_of_type = classified_data[classified_data['model_type'] == model_type]
            
            if len(models_of_type) == 0:
                continue
            
            results[model_type] = {}
            
            # Calculate MAE for each ML model by portfolio class
            for model_name in models_of_type['model_name'].unique():
                model_data = models_of_type[models_of_type['model_name'] == model_name]
                
                model_mae = {}
                for portfolio_class in ['problematic', 'well_explained']:
                    class_data = model_data[model_data['portfolio_class'] == portfolio_class]
                    if len(class_data) > 0:
                        # Calculate MAE from predictions vs actual
                        predictions = np.array([max(12, min(180, round(pred))) for pred in class_data['prediction']])
                        actuals = class_data['actual'].values
                        mae = np.mean(np.abs(predictions - actuals))
                        model_mae[portfolio_class] = {
                            'mae': mae,
                            'count': len(class_data),
                            'mean_predicted': np.mean(predictions),
                            'mean_actual': np.mean(actuals)
                        }
                    else:
                        model_mae[portfolio_class] = {'mae': np.nan, 'count': 0}
                
                results[model_type][model_name] = model_mae
            
            # Find best performing ML model
            if results[model_type]:
                # Find best model based on average MAE across both portfolio classes
                best_model_name = min(results[model_type].keys(), 
                                    key=lambda x: np.nanmean([
                                        results[model_type][x]['problematic']['mae'],
                                        results[model_type][x]['well_explained']['mae']
                                    ]))
                
                results[model_type]['best_model'] = best_model_name
                
                # Log results comparing to 120mo fixed baseline
                logger.info(f"\n {model_type.upper()} - MAE vs 120mo Fixed Baseline:")
                logger.info("-" * 60)
                logger.info(f"Best performing ML model: {best_model_name}")
                
                best_results = results[model_type][best_model_name]
                
                for portfolio_class in ['problematic', 'well_explained']:
                    logger.info(f"\n{portfolio_class.title()} Portfolios:")
                    
                    # 120mo fixed baseline MAE
                    if baseline_120mo_stats and baseline_120mo_stats[f'{portfolio_class}_mae'] is not None:
                        baseline_120mo_mae = baseline_120mo_stats[f'{portfolio_class}_mae']
                        logger.info(f"  120mo Fixed Baseline MAE: {baseline_120mo_mae:.2f} months")
                    else:
                        baseline_120mo_mae = np.nan
                        logger.info(f"  120mo Fixed Baseline MAE: N/A")
                    
                    # Best ML model MAE
                    if portfolio_class in best_results and not np.isnan(best_results[portfolio_class]['mae']):
                        best_mae = best_results[portfolio_class]['mae']
                        logger.info(f"  {best_model_name} MAE: {best_mae:.2f} months (n={best_results[portfolio_class]['count']})")
                        
                        if not np.isnan(baseline_120mo_mae):
                            improvement = ((baseline_120mo_mae - best_mae) / baseline_120mo_mae) * 100
                            if improvement > 0:
                                logger.info(f"   Improvement over 120mo baseline: {improvement:.1f}%")
                            else:
                                logger.info(f"   Performance vs 120mo baseline: {improvement:.1f}% (worse)")
                    else:
                        logger.info(f"  {best_model_name} MAE: N/A")
        
        # Add 120mo baseline stats to results
        results['baseline_120mo_stats'] = baseline_120mo_stats
        self.analysis_results['portfolio_mae'] = results
        
        # Create visualization
        self.create_mae_comparison_plot(results)
        
        return results
    
    def create_mae_comparison_plot(self, mae_results):
        """Create MAE comparison plot for best ML models vs 120mo fixed baseline"""
        logger.info(" Creating MAE comparison visualization vs 120mo Fixed Baseline...")
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        # Get 120mo baseline stats
        baseline_120mo_stats = mae_results.get('baseline_120mo_stats')
        
        for idx, model_type in enumerate(['macro', 'portfolio_aware']):
            if model_type not in mae_results:
                continue
                
            ax = axes[idx]
            
            # Get data for plotting
            results = mae_results[model_type]
            if 'best_model' not in results:
                continue
                
            best_model = results['best_model']
            best_results = results[best_model]
            
            # Prepare data
            portfolio_classes = ['problematic', 'well_explained']
            x_pos = np.arange(len(portfolio_classes))
            width = 0.35
            
            baseline_120mo_maes = []
            best_maes = []
            
            for pc in portfolio_classes:
                # 120mo fixed baseline MAE
                if baseline_120mo_stats and baseline_120mo_stats[f'{pc}_mae'] is not None:
                    baseline_120mo_mae = baseline_120mo_stats[f'{pc}_mae']
                else:
                    baseline_120mo_mae = 0
                baseline_120mo_maes.append(baseline_120mo_mae)
                
                # Best ML model MAE
                best_mae = best_results.get(pc, {}).get('mae', np.nan)
                best_maes.append(best_mae if not np.isnan(best_mae) else 0)
            
            # Create bars
            bars1 = ax.bar(x_pos - width/2, baseline_120mo_maes, width, 
                          label='120mo Fixed Baseline', color=DMH_COLORS['primary_red'], alpha=0.8)
            bars2 = ax.bar(x_pos + width/2, best_maes, width,
                          label=f'Best ML Model ({best_model.title()})', color=DMH_COLORS['secondary_green'], alpha=0.8)
            
            # Add value labels on bars
            for i, (baseline_mae, best_mae) in enumerate(zip(baseline_120mo_maes, best_maes)):
                if baseline_mae > 0:
                    ax.text(i - width/2, baseline_mae + 0.5, f'{baseline_mae:.1f}', 
                           ha='center', va='bottom', fontweight='bold')
                if best_mae > 0:
                    ax.text(i + width/2, best_mae + 0.5, f'{best_mae:.1f}', 
                           ha='center', va='bottom', fontweight='bold')
                    
                    # Add improvement percentage
                    if baseline_mae > 0 and best_mae > 0:
                        improvement = ((baseline_mae - best_mae) / baseline_mae) * 100
                        color = DMH_COLORS['secondary_green'] if improvement > 0 else DMH_COLORS['primary_red']
                        ax.text(i, max(baseline_mae, best_mae) + 1.5, f'{improvement:+.1f}%', 
                               ha='center', va='bottom', fontweight='bold', color=color, fontsize=10)
            
            ax.set_xlabel('Portfolio Classification')
            ax.set_ylabel('MAE (months)')
            ax.set_title(f'{model_type.title()} Models - MAE vs 120mo Fixed Baseline', fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels([pc.title().replace('_', ' ') for pc in portfolio_classes])
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'mae_comparison_best_vs_120mo_baseline.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f" Saved MAE comparison plot:")
        logger.info(f"  • {OUTPUT_DIR}/mae_comparison_best_vs_120mo_baseline.pdf")
    
    def create_economic_performance_plots(self):
        """Create economic performance visualization plots"""
        logger.info(" Creating economic performance plots...")
        
        if self.economic_performance is None:
            logger.warning(" Economic performance data not loaded - skipping economic plots")
            return
        
        # Create economic performance comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Extract data for plotting
        model_names = []
        mae_values = []
        r2_improvements = []
        sharpe_improvements = []
        
        for _, row in self.economic_performance.iterrows():
            model_name = f"{row.get('Model Type', 'Unknown')}\n{row.get('Model Name', 'Unknown')}"
            model_names.append(model_name)
            mae_values.append(row.get('MAE (%)', 0))
            r2_improvements.append(row.get('R² Improvement vs Baseline', 0))
            sharpe_improvements.append(row.get('Sharpe Improvement vs Baseline', 0))
        
        # Plot 1: Overall MAE
        axes[0, 0].bar(range(len(model_names)), mae_values, color=DMH_COLORS['primary_blue'], alpha=0.8)
        axes[0, 0].set_title('Return Prediction MAE (Economic Performance)', fontweight='bold')
        axes[0, 0].set_ylabel('MAE (%)')
        axes[0, 0].set_xticks(range(len(model_names)))
        axes[0, 0].set_xticklabels(model_names, rotation=45, ha='right')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: R² Improvement
        colors_r2 = [DMH_COLORS['secondary_green'] if x > 0 else DMH_COLORS['primary_red'] for x in r2_improvements]
        axes[0, 1].bar(range(len(model_names)), r2_improvements, color=colors_r2, alpha=0.8)
        axes[0, 1].axhline(y=0, color=DMH_COLORS['dark_gray'], linestyle='--', alpha=0.8)
        axes[0, 1].set_title('R² Improvement vs 120mo Baseline', fontweight='bold')
        axes[0, 1].set_ylabel('R² Improvement')
        axes[0, 1].set_xticks(range(len(model_names)))
        axes[0, 1].set_xticklabels(model_names, rotation=45, ha='right')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Sharpe Improvement
        colors_sharpe = [DMH_COLORS['secondary_green'] if x > 0 else DMH_COLORS['primary_red'] for x in sharpe_improvements]
        axes[1, 0].bar(range(len(model_names)), sharpe_improvements, color=colors_sharpe, alpha=0.8)
        axes[1, 0].axhline(y=0, color=DMH_COLORS['dark_gray'], linestyle='--', alpha=0.8)
        axes[1, 0].set_title('Sharpe Ratio Improvement vs 120mo Baseline', fontweight='bold')
        axes[1, 0].set_ylabel('Sharpe Improvement')
        axes[1, 0].set_xticks(range(len(model_names)))
        axes[1, 0].set_xticklabels(model_names, rotation=45, ha='right')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Summary scatter plot
        axes[1, 1].scatter(mae_values, r2_improvements, s=100, alpha=0.7, 
                          c=[DMH_COLORS['secondary_green'] if x > 0 else DMH_COLORS['primary_red'] for x in r2_improvements])
        axes[1, 1].axhline(y=0, color=DMH_COLORS['dark_gray'], linestyle='--', alpha=0.5)
        axes[1, 1].set_xlabel('Return Prediction MAE (%)')
        axes[1, 1].set_ylabel('R² Improvement')
        axes[1, 1].set_title('Economic Performance: MAE vs R² Improvement', fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Add text labels for models
        for i, (mae, r2) in enumerate(zip(mae_values, r2_improvements)):
            model_short = model_names[i].split('\n')[1] if '\n' in model_names[i] else model_names[i]
            axes[1, 1].annotate(model_short, (mae, r2), xytext=(5, 5), 
                               textcoords='offset points', fontsize=8, alpha=0.8)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'economic_performance_analysis.pdf', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f" Saved economic performance plot:")
        logger.info(f"  • {OUTPUT_DIR}/economic_performance_analysis.pdf")
    
    def create_ml_correlation_heatmaps(self):
        """Create correlation heatmaps for the ML datasets"""
        logger.info("🔥 Creating ML dataset correlation heatmaps...")
        
        if self.ml_macro_dataset is None and self.ml_portfolio_dataset is None:
            logger.warning(" No ML datasets loaded - skipping correlation heatmaps")
            return
        
        # Create correlation heatmaps for both datasets
        datasets = []
        if self.ml_macro_dataset is not None:
            datasets.append(('macro', self.ml_macro_dataset))
        if self.ml_portfolio_dataset is not None:
            datasets.append(('portfolio_aware', self.ml_portfolio_dataset))
        
        for dataset_type, dataset in datasets:
            logger.info(f" Creating correlation heatmap for {dataset_type} dataset...")
            
            # Select only numeric features (exclude date, portfolio, optimal_window)
            exclude_cols = ['date', 'portfolio', 'optimal_window']
            numeric_cols = [col for col in dataset.columns 
                           if col not in exclude_cols and dataset[col].dtype in ['float64', 'int64']]
            
            if len(numeric_cols) < 2:
                logger.warning(f" Not enough numeric columns in {dataset_type} dataset for correlation")
                continue
            
            # Calculate correlation matrix
            correlation_matrix = dataset[numeric_cols].corr()
            
            # Create high-quality heatmap
            fig, ax = plt.subplots(figsize=(16, 14))
            
            # Create mask for upper triangle (optional - removes duplicate correlations)
            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
            
            # Create heatmap
            sns.heatmap(
                correlation_matrix,
                mask=mask,
                annot=True,
                fmt='.2f',
                cmap='RdBu_r',
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8},
                annot_kws={'size': 8},
                ax=ax
            )
            
            # Customize the plot
            ax.set_title(f'{dataset_type.title().replace("_", " ")} Model Dataset - Feature Correlation Matrix', 
                        fontweight='bold', fontsize=16, pad=20)
            ax.set_xlabel('Features', fontweight='bold')
            ax.set_ylabel('Features', fontweight='bold')
            
            # Rotate labels for better readability
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            
            # Adjust layout
            plt.tight_layout()
            
            # Save the plot
            output_path = OUTPUT_DIR / f'ml_correlation_heatmap_{dataset_type}.pdf'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f" Saved {dataset_type} correlation heatmap: {output_path}")
            
            # Log high correlations (|r| > 0.7)
            high_corr_pairs = []
            for i in range(len(correlation_matrix.columns)):
                for j in range(i+1, len(correlation_matrix.columns)):
                    corr_val = correlation_matrix.iloc[i, j]
                    if abs(corr_val) > 0.7:
                        high_corr_pairs.append((
                            correlation_matrix.columns[i], 
                            correlation_matrix.columns[j], 
                            corr_val
                        ))
            
            if high_corr_pairs:
                logger.info(f"\n High correlations (|r| > 0.7) in {dataset_type} dataset:")
                for feat1, feat2, corr in sorted(high_corr_pairs, key=lambda x: abs(x[2]), reverse=True):
                    logger.info(f"  {feat1} ↔ {feat2}: {corr:.3f}")
            else:
                logger.info(f"  No high correlations (|r| > 0.7) found in {dataset_type} dataset")
            
            # Additional summary statistics
            logger.info(f"\n {dataset_type.title()} correlation summary:")
            logger.info(f"  Features analyzed: {len(numeric_cols)}")
            logger.info(f"  Mean absolute correlation: {np.abs(correlation_matrix.values[mask]).mean():.3f}")
            logger.info(f"  Max correlation: {correlation_matrix.values[mask].max():.3f}")
            logger.info(f"  Min correlation: {correlation_matrix.values[mask].min():.3f}")
        
        logger.info(f"\n Correlation heatmap analysis completed!")
        logger.info(f" Saved correlation heatmaps to: {OUTPUT_DIR}/")
        
        # Create a combined feature importance vs correlation analysis if both datasets exist
        if len(datasets) == 2:
            self._create_correlation_comparison_plot(datasets)
    
    def _create_correlation_comparison_plot(self, datasets):
        """Create a comparison plot showing correlation differences between macro and portfolio-aware datasets"""
        logger.info(" Creating correlation comparison between macro and portfolio-aware datasets...")
        
        try:
            macro_data = datasets[0][1] if datasets[0][0] == 'macro' else datasets[1][1]
            portfolio_data = datasets[1][1] if datasets[1][0] == 'portfolio_aware' else datasets[0][1]
            
            # Get common features (exclude portfolio-specific features)
            exclude_cols = ['date', 'portfolio', 'optimal_window']
            macro_features = [col for col in macro_data.columns 
                             if col not in exclude_cols and macro_data[col].dtype in ['float64', 'int64']]
            portfolio_features = [col for col in portfolio_data.columns 
                                 if col not in exclude_cols and portfolio_data[col].dtype in ['float64', 'int64']]
            
            # Find common features
            common_features = list(set(macro_features) & set(portfolio_features))
            
            if len(common_features) < 2:
                logger.warning(" Not enough common features for correlation comparison")
                return
            
            # Calculate correlations for common features
            macro_corr = macro_data[common_features].corr()
            portfolio_corr = portfolio_data[common_features].corr()
            
            # Calculate correlation differences
            corr_diff = portfolio_corr - macro_corr
            
            # Create comparison plot
            fig, axes = plt.subplots(1, 3, figsize=(24, 8))
            
            # Plot 1: Macro correlations
            sns.heatmap(macro_corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                       square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                       annot_kws={'size': 8}, ax=axes[0])
            axes[0].set_title('Macro Model Dataset\nFeature Correlations', fontweight='bold')
            axes[0].tick_params(axis='x', rotation=45)
            
            # Plot 2: Portfolio-aware correlations
            sns.heatmap(portfolio_corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                       square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                       annot_kws={'size': 8}, ax=axes[1])
            axes[1].set_title('Portfolio-Aware Model Dataset\nFeature Correlations', fontweight='bold')
            axes[1].tick_params(axis='x', rotation=45)
            
            # Plot 3: Difference
            sns.heatmap(corr_diff, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                       square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                       annot_kws={'size': 8}, ax=axes[2])
            axes[2].set_title('Correlation Differences\n(Portfolio-Aware - Macro)', fontweight='bold')
            axes[2].tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / 'ml_correlation_comparison.pdf', dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f" Saved correlation comparison: {OUTPUT_DIR}/ml_correlation_comparison.pdf")
            
        except Exception as e:
            logger.warning(f" Could not create correlation comparison plot: {e}")
    
    def generate_summary_report(self):
        """Generate comprehensive summary report"""
        logger.info(" Generating comprehensive summary report...")
        
        report_lines = []
        report_lines.append("=" * 100)
        report_lines.append("DMH-FF5 COMPREHENSIVE ML ANALYSIS REPORT")
        report_lines.append("Window Prediction Accuracy (5.1) + Economic Performance (5.2)")
        report_lines.append("=" * 100)
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        # Overall summary
        report_lines.append("OVERALL SUMMARY:")
        report_lines.append("-" * 40)
        if self.window_predictions is not None:
            report_lines.append(f"Total window predictions analyzed: {len(self.window_predictions):,}")
            report_lines.append(f"Models evaluated: {len(self.window_predictions['model_name'].unique())}")
            report_lines.append(f"Model types: {', '.join(sorted(self.window_predictions['model_type'].unique()))}")
            report_lines.append(f"Date range: {self.window_predictions['test_date'].min().strftime('%Y-%m')} to {self.window_predictions['test_date'].max().strftime('%Y-%m')}")
            if 'portfolio' in self.window_predictions.columns:
                report_lines.append(f"Portfolios covered: {len(self.window_predictions['portfolio'].unique())}")
        
        if self.economic_performance is not None:
            report_lines.append(f"Economic model evaluations: {len(self.economic_performance):,}")
        report_lines.append("")
        
        # Model-by-model analysis
        if 'window_prediction' in self.analysis_results and 'distributions' in self.analysis_results['window_prediction']:
            report_lines.append("DETAILED WINDOW PREDICTION ANALYSIS:")
            report_lines.append("-" * 40)
            
            for model_type, models in self.analysis_results['window_prediction']['distributions'].items():
                report_lines.append(f"\n{model_type.upper()} MODELS:")
                report_lines.append("~" * 30)
                
                for model_name, stats in models.items():
                    report_lines.append(f"\n{model_name}:")
                    report_lines.append(f"  Prediction Statistics:")
                    report_lines.append(f"    Mean window: {stats['mean_predicted']:.1f} months")
                    report_lines.append(f"    Std deviation: {stats['std_predicted']:.1f} months")
                    report_lines.append(f"    Range: [{stats['min_predicted']:.0f}, {stats['max_predicted']:.0f}] months")
                    report_lines.append(f"    Median: {stats['median_predicted']:.1f} months")
                    report_lines.append(f"    Unique windows: {stats['unique_windows']}")
                    report_lines.append(f"    Most common: {stats['most_common_window']:.0f} months ({stats['most_common_freq']:.1f}%)")
                    report_lines.append(f"    120mo baseline freq: {stats['baseline_120_freq']:.1f}%")
                    
                    report_lines.append(f"  Prediction Accuracy:")
                    report_lines.append(f"    MAE vs actual: {stats['prediction_mae']:.1f} months")
                    report_lines.append(f"    RMSE vs actual: {stats['prediction_rmse']:.1f} months")
                    report_lines.append(f"    Correlation with actual: {stats['prediction_correlation']:.3f}")
                    
                    # Diagnostic flags
                    issues = []
                    if stats['std_predicted'] < 5:
                        issues.append("Very low prediction variation")
                    if stats['baseline_120_freq'] > 50:
                        issues.append(f"High 120mo baseline frequency ({stats['baseline_120_freq']:.1f}%)")
                    if stats['unique_windows'] < 10:
                        issues.append(f"Limited window diversity ({stats['unique_windows']} unique)")
                    if stats['prediction_correlation'] < 0.3:
                        issues.append(f"Poor prediction correlation ({stats['prediction_correlation']:.3f})")
                    
                    if issues:
                        report_lines.append(f"    Concerns: {'; '.join(issues)}")
        
        # Economic performance analysis
        if 'economic_performance' in self.analysis_results and 'model_comparison' in self.analysis_results['economic_performance']:
            report_lines.append("\n\nECONOMIC PERFORMANCE ANALYSIS:")
            report_lines.append("-" * 40)
            
            best_r2_model = None
            best_r2_value = -999
            
            for model_info, metrics in self.analysis_results['economic_performance']['model_comparison'].items():
                r2_improvement = metrics.get('r2_improvement', np.nan)
                mae_overall = metrics.get('mae_overall', np.nan)
                
                report_lines.append(f"\n{model_info}:")
                if not np.isnan(mae_overall):
                    report_lines.append(f"  Return Prediction MAE: {mae_overall:.3f}%")
                if not np.isnan(r2_improvement):
                    report_lines.append(f"  R² Improvement vs 120mo: {r2_improvement:.3f}")
                    
                    if r2_improvement > best_r2_value:
                        best_r2_value = r2_improvement
                        best_r2_model = model_info
            
            if best_r2_model and best_r2_value > -999:
                report_lines.append(f"\nBest Economic Performer: {best_r2_model}")
                report_lines.append(f"  Best R² Improvement: {best_r2_value:.3f}")
                if best_r2_value > 0:
                    report_lines.append(f"   Outperforms 120mo baseline")
                else:
                    report_lines.append(f"   Underperforms 120mo baseline")
        
        # Key insights and recommendations
        report_lines.append("\n\nKEY INSIGHTS & RECOMMENDATIONS:")
        report_lines.append("-" * 40)
        
        # Analyze patterns across all models
        all_stds = []
        all_corrs = []
        high_baseline_models = []
        
        if 'window_prediction' in self.analysis_results and 'distributions' in self.analysis_results['window_prediction']:
            for model_type, models in self.analysis_results['window_prediction']['distributions'].items():
                for model_name, stats in models.items():
                    all_stds.append(stats['std_predicted'])
                    all_corrs.append(stats['prediction_correlation'])
                    if stats['baseline_120_freq'] > 50:
                        high_baseline_models.append(f"{model_name} ({model_type})")
        
        avg_std = np.mean(all_stds) if all_stds else 0
        avg_corr = np.mean(all_corrs) if all_corrs else 0
        
        report_lines.append(f"1. WINDOW VARIATION ANALYSIS:")
        report_lines.append(f"   • Average prediction std across models: {avg_std:.1f} months")
        if avg_std < 10:
            report_lines.append(f"     CRITICAL: Very low window variation suggests models aren't learning")
            report_lines.append(f"      diverse optimal windows. This explains similar MAE results (~1.4%).")
        
        report_lines.append(f"\n2. PREDICTION ACCURACY:")
        report_lines.append(f"   • Average correlation with actual optimal windows: {avg_corr:.3f}")
        if avg_corr < 0.5:
            report_lines.append(f"     CONCERN: Low correlation suggests models struggle to predict")
            report_lines.append(f"      true optimal windows from macroeconomic features.")
        
        report_lines.append(f"\n3. BASELINE FREQUENCY:")
        if high_baseline_models:
            report_lines.append(f"     Models with high 120mo baseline frequency:")
            for model in high_baseline_models:
                report_lines.append(f"      • {model}")
            report_lines.append(f"   This suggests these models default to the baseline rather than learning.")
        
        report_lines.append(f"\n4. METHODOLOGY IMPLICATIONS:")
        if avg_std < 10 and avg_corr < 0.5:
            report_lines.append(f"   🚨 MAJOR FINDING: The clustering of MAE results around 1.4% is explained")
            report_lines.append(f"      by the fact that ML models are not learning to predict meaningfully")
            report_lines.append(f"      different optimal windows from the 120-month baseline.")
            report_lines.append(f"   ")
            report_lines.append(f"   POSSIBLE CAUSES:")
            report_lines.append(f"   • 120-month windows are genuinely near-optimal for most portfolios")
            report_lines.append(f"   • Macroeconomic features lack predictive power for optimal window selection")
            report_lines.append(f"   • Model architectures or training methodology needs improvement")
            report_lines.append(f"   • Oracle analysis may have overestimated potential improvements")
        
        # Save report
        report_text = "\n".join(report_lines)
        with open(OUTPUT_DIR / 'window_prediction_analysis_report.txt', 'w') as f:
            f.write(report_text)
        
        logger.info(f" Saved comprehensive report to {OUTPUT_DIR / 'window_prediction_analysis_report.txt'}")
        
        # Also log key findings
        logger.info("\n" + "=" * 60)
        logger.info(" KEY FINDINGS SUMMARY:")
        logger.info("=" * 60)
        logger.info(f"Average prediction std: {avg_std:.1f} months")
        logger.info(f"Average prediction correlation: {avg_corr:.3f}")
        logger.info(f"Models with high baseline frequency: {len(high_baseline_models)}")
        
        if avg_std < 10:
            logger.warning("🚨 CRITICAL: Low window variation explains MAE clustering!")
        if avg_corr < 0.5:
            logger.warning("  CONCERN: Poor prediction accuracy suggests methodology issues")
    
    def run_complete_analysis(self):
        """Run complete ML analysis covering both window prediction accuracy and economic value"""
        logger.info(" Starting Complete ML Analysis (Window Prediction + Economic Value)...")
        
        try:
            # Load both types of data
            logger.info("📥 PHASE 1: Loading Data...")
            self.load_window_predictions()  # 5.1 results (window prediction accuracy)
            self.load_economic_evaluation_data()  # 5.2 results (economic return prediction performance)
            self.load_oracle_data()
            self.load_baseline_120mo_data()
            self.load_oracle_window_data()  # Load oracle data for stress period analysis
            self.load_ml_datasets()  # Load ML datasets for correlation analysis
            
            # Run both types of analyses
            logger.info(" PHASE 2: Analyzing Window Prediction Accuracy (5.1)...")
            self.analyze_window_prediction_accuracy()
            self.analyze_temporal_patterns()
            
            logger.info(" PHASE 3: Analyzing Economic Performance (5.2)...")
            self.analyze_economic_performance()
            
            # Oracle stress period analysis
            logger.info("🚨 PHASE 3.5: Analyzing Oracle Stress Period Direction Changes...")
            self.analyze_oracle_stress_period_direction_changes()
            
            # Create visualizations - individual high-quality PDFs
            logger.info(" PHASE 4: Creating Visualizations...")
            self.create_distribution_plots()
            self.create_temporal_plots()
            self.create_prediction_accuracy_plots()
            self.create_portfolio_classification_plots()
            self.create_oracle_mae_analysis()
            self.create_oracle_stress_direction_plots()  # Oracle stress period direction analysis
            self.create_economic_performance_plots()
            self.create_ml_correlation_heatmaps()  # ML dataset correlation analysis
            
            # Generate comprehensive report
            logger.info(" PHASE 5: Generating Report...")
            self.generate_summary_report()
            
            logger.info(f"\n Analysis completed successfully!")
            logger.info(f" Results saved to: {OUTPUT_DIR}/")
            logger.info(f" Main report: {OUTPUT_DIR / 'window_prediction_analysis_report.txt'}")
            logger.info(f" High-Quality PDF Visualizations:")
            logger.info(f"   DISTRIBUTION PLOTS:")
            logger.info(f"   • window_distributions_macro.pdf")
            logger.info(f"   • window_distributions_portfolio_aware.pdf") 
            logger.info(f"   • window_boxplots_macro.pdf")
            logger.info(f"   • window_boxplots_portfolio_aware.pdf")
            logger.info(f"   TEMPORAL ANALYSIS:")
            logger.info(f"   • temporal_analysis_macro.pdf")
            logger.info(f"   • temporal_analysis_portfolio_aware.pdf")
            logger.info(f"   PREDICTION ACCURACY:")
            logger.info(f"   • prediction_accuracy_scatter_macro.pdf")
            logger.info(f"   • prediction_accuracy_scatter_portfolio_aware.pdf")
            logger.info(f"   • prediction_errors_macro.pdf")
            logger.info(f"   • prediction_errors_portfolio_aware.pdf")
            logger.info(f"   PORTFOLIO CLASSIFICATION:")
            logger.info(f"   • portfolio_classification_actual_windows.pdf")
            logger.info(f"   • portfolio_classification_predictions_macro.pdf")
            logger.info(f"   • portfolio_classification_predictions_portfolio_aware.pdf")
            logger.info(f"   ORACLE MAE ANALYSIS:")
            logger.info(f"   • oracle_mae_over_time.pdf")
            logger.info(f"   • oracle_mae_optimal_windows_comparison.pdf")
            logger.info(f"   ORACLE STRESS PERIOD ANALYSIS:")
            logger.info(f"   • oracle_stress_period_direction_analysis_macro.pdf")
            logger.info(f"   • oracle_stress_period_direction_analysis_portfolio_specific.pdf")
            logger.info(f"   • oracle_directional_hardness_analysis.pdf")
            logger.info(f"   • oracle_recession_window_levels.pdf")
            logger.info(f"   MAE PERFORMANCE COMPARISON:")
            logger.info(f"   • mae_comparison_best_vs_120mo_baseline.pdf")
            logger.info(f"   ML DATASET CORRELATION ANALYSIS:")
            logger.info(f"   • ml_correlation_heatmap_macro.pdf")
            logger.info(f"   • ml_correlation_heatmap_portfolio_aware.pdf")
            logger.info(f"   • ml_correlation_comparison.pdf")
            
        except Exception as e:
            logger.error(f" Analysis failed: {e}")
            raise

if __name__ == "__main__":
    analyzer = ComprehensiveMLAnalyzer()
    analyzer.run_complete_analysis()
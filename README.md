# FF5 Dynamic Window Optimization

This repository contains the research implementation and analysis for investigating whether machine learning methods can improve FF5 model portfolio return prediction by dynamically optimizing look-back windows using macroeconomic and portfolio-specific information.

## Overview

The Fama-French Five-Factor model has become the standard framework for explaining portfolio returns, yet practitioners typically use 60 to 120 months of historical data without much discussion on their reasoning for doing so. This research investigates a fundamental question in asset pricing: can machine learning improve upon the conventional practice of using fixed look-back windows in FF5 models?

Our analysis reveals a surprising finding that challenges initial expectations. Despite developing comprehensive machine learning frameworks and identifying substantial theoretical improvement potential through Oracle analysis (47% error reduction as an upper bound), complex ML models consistently converge toward simple, fixed-window solutions rather than the dynamic patterns suggested by theoretical bounds.

The exact code framework is in this repository, number-coded in terms of the order to run them.

## Methodology

### Phase 1: Oracle Framework Development
- Implements FF5 methodology following Fama and French (2015)
- Constructs portfolio splits with regards to the FF5 factor percentiles (191 total)
- Evaluates look-back windows from 9 to 120 months using rolling regressions across 1973-2023
- Establishes Oracle optimal windows that minimize mean absolute error (MAE) with perfect hindsight
- Demonstrates theoretical upper bound of 47% prediction error reduction through dynamic window selection

### Phase 2: Machine Learning Implementation
- **Code 5.1**: Trains diverse ML architectures (ElasticNet, LightGBM, ETS, Random Forest) using GKX (2020) methodology
- **Code 5.2**: Evaluates economic value through 34 years of out-of-sample rolling window analysis
- **Code 5.3**: Analyzes the relationship between window prediction accuracy and economic performance
- Tests both macro-only features (converging to 72-month windows) and portfolio-specific features (converging to 48-month windows)

### Data Sources
- **CRSP**: Monthly stock returns and market capitalizations
- **Compustat**: Annual accounting data for book equity, operating profitability, investment
- **FRED**: Macroeconomic indicators (unemployment, inflation, term spreads)
- **Kenneth French Library**: Benchmark FF5 factors



## Repository Structure

```
├── 1_create_dataset.py              # FF5 data construction and portfolio formation
├── 2_validate_and_calculate_returns.py  # Validation against FF5 benchmarks
├── 2.1_diagnosis_for_validate_and_calculate.py  # Data quality verification
├── 3_look_back_analysis_1month.py   # 1-month prediction horizon analysis
├── 3.1_look_back_analysis_3month.py # 3-month prediction horizon analysis  
├── 3.2_look_back_analysis_comparison.py  # Multi-horizon comparative analysis
├── 4_ml_dataset_pull.py             # Feature engineering for ML models
├── 4.1_ml_data_diagnosis.py         # ML pipeline diagnostics
├── 5.1_ml_training.py               # GKX methodology implementation
├── 5.2_ml_evaluate.py               # Economic value assessment
├── 5.3_window_prediction_analysis.py # Comprehensive results analysis
└── requirements.txt                 # Package dependencies
```

## Replication Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Execute Analysis Pipeline**:
   ```bash
   python 1_create_dataset.py          # Requires WRDS access
   python 2_validate_and_calculate_returns.py
   python 3_look_back_analysis_1month.py
   python 4_ml_dataset_pull.py
   python 5.1_ml_training.py
   python 5.2_ml_evaluate.py
   python 5.3_window_prediction_analysis.py
   ```

## Requirements

- Python 3.8+
- WRDS account for financial data access
- GPU recommended for ML training, specifically in 5.1 and 5.2 codes (optional)

## Academic Use

This research code is provided for academic and educational purposes. The findings contribute to the literature on market efficiency and the practical application of machine learning in asset pricing. Please cite appropriately if used in academic work.

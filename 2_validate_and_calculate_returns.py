#!/usr/bin/env python3
"""
complete ff5 validation and portfolio returns calculator
loads dataset outputs, validates against ff5 paper, calculates portfolio returns
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import warnings
from pandas.tseries.offsets import MonthEnd
warnings.filterwarnings('ignore')

# configuration
DATA_DIR = Path('ff5_data')
PAPER_START = '1963-07-01'
PAPER_END = '2023-12-31'
VALIDATION_END = '2013-12-31'
VALIDATION_OUTPUT_DIR = Path('ff5_validation')
VALIDATION_OUTPUT_DIR.mkdir(exist_ok=True)

class FF5Validator:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.factors = None
        self.stock_universe = None
        self.portfolio_files = {
            'size_bm': '1_size_bm_portfolios.csv',
            'size_op': '2_size_op_portfolios.csv', 
            'size_inv': '3_size_inv_portfolios.csv',
            'size_bm_op': '4_size_bm_op_portfolios.csv',
            'size_bm_inv': '5_size_bm_inv_portfolios.csv',
            'size_op_inv': '6_size_op_inv_portfolios.csv'
        }
        
    def load_data(self):
        """load all created datasets"""
        print("loading datasets...")
        
        self.factors = pd.read_csv(self.data_dir / 'ff5_factors.csv')
        self.factors['Date'] = pd.to_datetime(self.factors['Date'])
        print(f"  factors: {len(self.factors)} months")
        
        self.stock_universe = pd.read_csv(self.data_dir / 'stock_universe.csv')
        self.stock_universe['date'] = pd.to_datetime(self.stock_universe['date'])
        self.stock_universe['jdate'] = pd.to_datetime(self.stock_universe['jdate'])
        print(f"  stock universe: {len(self.stock_universe)} observations")
        
        print("data loaded successfully")
        
    def validate_factor_returns(self):
        """validate factor returns against table 4 from ff5 paper"""
        print("\n" + "="*70)
        print("factor returns validation - table 4")
        print("="*70)
        
        validation_factors = self.factors[
            (self.factors['Date'] >= PAPER_START) & 
            (self.factors['Date'] <= VALIDATION_END)
        ].copy()
        
        print(f"validation period: {PAPER_START} to {VALIDATION_END}")
        print(f"months: {len(validation_factors)} (expected: 486)")
        expected_stats = {
            'Mkt-RF': {'mean': 0.50, 'std': 4.49, 't_stat': 2.74},
            'SMB': {'mean': 0.29, 'std': 3.07, 't_stat': 2.31},
            'HML': {'mean': 0.37, 'std': 2.88, 't_stat': 3.20},
            'RMW': {'mean': 0.25, 'std': 2.14, 't_stat': 2.92},
            'CMA': {'mean': 0.33, 'std': 2.01, 't_stat': 4.07}
        }
        
        validation_results = []
        print(f"\n{'Factor':<8} {'Mean':<12} {'Expected':<12} {'Diff':<10} {'Status'}")
        print("-" * 60)
        
        for factor in ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']:
            if factor in validation_factors.columns:
                actual_mean = validation_factors[factor].mean()
                actual_std = validation_factors[factor].std()
                actual_t = actual_mean / (actual_std / np.sqrt(len(validation_factors)))
                
                expected = expected_stats[factor]
                mean_diff = actual_mean - expected['mean']
                
                status = "pass" if abs(mean_diff) < 0.02 else "fail"
                
                validation_results.append({
                    'Factor': factor,
                    'Actual_Mean': actual_mean,
                    'Expected_Mean': expected['mean'],
                    'Mean_Diff': mean_diff,
                    'Actual_Std': actual_std,
                    'Expected_Std': expected['std'],
                    'Actual_T': actual_t,
                    'Expected_T': expected['t_stat'],
                    'Status': status
                })
                
                status_icon = "✓" if status == "pass" else "✗"
                print(f"{factor:<8} {actual_mean:>8.3f}%    {expected['mean']:>8.3f}%    {mean_diff:>+7.3f}%   {status_icon}")
            else:
                print(f"{factor:<8} not found")
                
        validation_df = pd.DataFrame(validation_results)
        validation_df.to_csv(VALIDATION_OUTPUT_DIR / 'factor_validation.csv', index=False)
        
        if len(validation_results) > 0:
            max_diff = max([abs(r['Mean_Diff']) for r in validation_results])
            if max_diff < 0.02:
                print(f"\noverall: pass - max difference {max_diff:.4f}% (< 0.02% threshold)")
            else:
                print(f"\noverall: fail - max difference {max_diff:.4f}% (> 0.02% threshold)")
        
        return validation_df
        
    def calculate_portfolio_returns(self, portfolio_type: str):
        """calculate monthly value-weighted returns for a portfolio set"""
        
        portfolio_file = self.data_dir / self.portfolio_files[portfolio_type]
        print(f"\ncalculating returns for {portfolio_type}...")
        
        portfolios = pd.read_csv(portfolio_file)
        portfolios['date'] = pd.to_datetime(portfolios['date'])
        stock_data = self.stock_universe[
            (self.stock_universe['jdate'] >= PAPER_START) &
            (self.stock_universe['jdate'] <= PAPER_END)
        ].copy()
        paper_factors = self.factors[
            (self.factors['Date'] >= PAPER_START) & 
            (self.factors['Date'] <= PAPER_END)
        ].copy()
        rf_data = paper_factors.set_index('Date')['RF'] / 100
        
        portfolio_returns = []
        
        unique_dates = sorted(portfolios['date'].unique())
        print(f"  processing {len(unique_dates)} dates...")
        months_processed = 0
        months_with_data = 0
        months_no_stock_data = 0
        months_no_lag_data = 0
        total_portfolio_calculations = 0
        successful_portfolio_calculations = 0
        
        for i, date in enumerate(unique_dates):
            if i % 60 == 0:
                print(f"    progress: {i}/{len(unique_dates)} dates")
                
            months_processed += 1
            
            if date < pd.to_datetime(PAPER_START) or date > pd.to_datetime(PAPER_END):
                continue
                
            month_portfolios = portfolios[portfolios['date'] == date]
            expected_portfolios = len(month_portfolios['portfolio'].unique())
            
            month_returns = stock_data[stock_data['jdate'] == date]
            
            if len(month_returns) == 0:
                months_no_stock_data += 1
                print(f"    warning: no stock returns for {date.strftime('%Y-%m-%d')} - saving nan portfolios")
                
                rf_rate = rf_data.get(date, 0.0) if date in rf_data.index else 0.0
                for portfolio_name in month_portfolios['portfolio'].unique():
                    portfolio_returns.append({
                        'date': date,
                        'portfolio': portfolio_name,
                        'return_pct': np.nan,
                        'excess_return_pct': np.nan,
                        'rf_pct': rf_rate * 100,
                        'n_stocks': 0,
                        'total_me_millions': 0.0
                    })
                    total_portfolio_calculations += 1
                continue
                
            lag_date = (date - pd.DateOffset(months=1)) + pd.offsets.MonthEnd(0)
            
            lag_me = stock_data[stock_data['jdate'] == lag_date][['permno', 'me']]
            lag_me = lag_me.rename(columns={'me': 'me_lag'})
            
            month_returns = pd.merge(month_returns, lag_me, on='permno', how='inner')
            
            if len(month_returns) == 0:
                months_no_lag_data += 1
                print(f"    warning: no lagged market cap for {date.strftime('%Y-%m-%d')} - saving nan portfolios")
                
                rf_rate = rf_data.get(date, 0.0) if date in rf_data.index else 0.0
                for portfolio_name in month_portfolios['portfolio'].unique():
                    portfolio_returns.append({
                        'date': date,
                        'portfolio': portfolio_name,
                        'return_pct': np.nan,
                        'excess_return_pct': np.nan,
                        'rf_pct': rf_rate * 100,
                        'n_stocks': 0,
                        'total_me_millions': 0.0
                    })
                    total_portfolio_calculations += 1
                continue
                
            months_with_data += 1
            calculated_portfolios_this_month = 0
            for portfolio_name in month_portfolios['portfolio'].unique():
                total_portfolio_calculations += 1
                
                portfolio_stocks = month_portfolios[
                    month_portfolios['portfolio'] == portfolio_name
                ]['permno'].tolist()
                port_returns = month_returns[
                    month_returns['permno'].isin(portfolio_stocks)
                ].copy()
                
                if len(port_returns) == 0:
                    rf_rate = rf_data.get(date, 0.0) if date in rf_data.index else 0.0
                    portfolio_returns.append({
                        'date': date,
                        'portfolio': portfolio_name,
                        'return_pct': np.nan,
                        'excess_return_pct': np.nan,
                        'rf_pct': rf_rate * 100,
                        'n_stocks': 0,
                        'total_me_millions': 0.0
                    })
                    continue
                port_returns = port_returns[
                    port_returns['ret_adj'].notna() & 
                    port_returns['me_lag'].notna() & 
                    (port_returns['me_lag'] > 0) &
                    (port_returns['ret_adj'] > -0.95) &
                    (port_returns['ret_adj'] < 3.0)
                ]
                
                if len(port_returns) == 0:
                    rf_rate = rf_data.get(date, 0.0) if date in rf_data.index else 0.0
                    portfolio_returns.append({
                        'date': date,
                        'portfolio': portfolio_name,
                        'return_pct': np.nan,
                        'excess_return_pct': np.nan,
                        'rf_pct': rf_rate * 100,
                        'n_stocks': 0,
                        'total_me_millions': 0.0
                    })
                    continue
                total_me_lag = port_returns['me_lag'].sum()
                if total_me_lag > 0:
                    weights = port_returns['me_lag'] / total_me_lag
                    vw_return = (weights * port_returns['ret_adj']).sum()
                    
                    rf_rate = rf_data.get(date, 0.0) if date in rf_data.index else 0.0
                    excess_return = vw_return - rf_rate
                    
                    portfolio_returns.append({
                        'date': date,
                        'portfolio': portfolio_name,
                        'return_pct': vw_return * 100,
                        'excess_return_pct': excess_return * 100,
                        'rf_pct': rf_rate * 100,
                        'n_stocks': len(port_returns),
                        'total_me_millions': total_me_lag
                    })
                    
                    successful_portfolio_calculations += 1
                    calculated_portfolios_this_month += 1
                    
            if i < 10 or i % 60 == 0:
                print(f"    {date.strftime('%Y-%m-%d')}: {calculated_portfolios_this_month}/{expected_portfolios} portfolios calculated")
        
        print(f"\n  calculation summary:")
        print(f"    total months processed: {months_processed}")
        print(f"    months with stock data: {months_with_data}")
        print(f"    months missing stock data: {months_no_stock_data}")
        print(f"    months missing lag data: {months_no_lag_data}")
        print(f"    total portfolio calculations: {total_portfolio_calculations}")
        print(f"    successful calculations: {successful_portfolio_calculations}")
        print(f"    success rate: {successful_portfolio_calculations/total_portfolio_calculations*100:.1f}%")
        
        returns_df = pd.DataFrame(portfolio_returns)
        
        unique_return_dates = returns_df['date'].nunique()
        unique_expected_dates = len(unique_dates)
        
        print(f"    expected return dates: {unique_expected_dates}")
        print(f"    actual return dates: {unique_return_dates}")
        print(f"    date coverage: {unique_return_dates/unique_expected_dates*100:.1f}%")
        expected_dates_set = set(unique_dates)
        actual_dates_set = set(returns_df['date'].unique())
        missing_dates = expected_dates_set - actual_dates_set
        
        if missing_dates:
            print(f"    error: {len(missing_dates)} months completely missing from results!")
            print(f"    missing dates: {[d.strftime('%Y-%m-%d') for d in sorted(missing_dates)[:10]]}")
        else:
            print(f"    all assignment months have return data (may include nan)")
        
        output_file = VALIDATION_OUTPUT_DIR / f'{portfolio_type}_returns.csv'
        returns_df.to_csv(output_file, index=False)
        print(f"  saved {len(returns_df)} portfolio-month observations to {output_file}")
        
        return returns_df
        
    def create_return_matrix(self, returns_df, portfolio_type):
        """create return matrix for validation against paper tables"""
        validation_returns = returns_df[
            (returns_df['date'] >= PAPER_START) & 
            (returns_df['date'] <= VALIDATION_END)
        ].copy()
        
        avg_returns = validation_returns.groupby('portfolio')['excess_return_pct'].mean()
        
        if portfolio_type == 'size_bm':
            matrix = np.full((5, 5), np.nan)
            for i in range(1, 6):
                for j in range(1, 6):
                    portfolio_name_old = f"S{i}B{j}"
                    size_str = 'Small' if i <= 2 else 'Big'
                    portfolio_name_new = f"{size_str}_S{i}B{j}"
                    
                    if portfolio_name_new in avg_returns:
                        matrix[i-1, j-1] = avg_returns[portfolio_name_new]
                    elif portfolio_name_old in avg_returns:
                        matrix[i-1, j-1] = avg_returns[portfolio_name_old]
            
            row_labels = ['Small', '2', '3', '4', 'Big']
            col_labels = ['Low', '2', '3', '4', 'High']
            return matrix, row_labels, col_labels
            
        elif portfolio_type == 'size_op':
            # 5x5 matrix 
            matrix = np.full((5, 5), np.nan)
            for i in range(1, 6):
                for j in range(1, 6):
                    portfolio_name_old = f"S{i}O{j}"
                    size_str = 'Small' if i <= 2 else 'Big'
                    portfolio_name_new = f"{size_str}_S{i}O{j}"
                    
                    if portfolio_name_new in avg_returns:
                        matrix[i-1, j-1] = avg_returns[portfolio_name_new]
                    elif portfolio_name_old in avg_returns:
                        matrix[i-1, j-1] = avg_returns[portfolio_name_old]
            
            row_labels = ['Small', '2', '3', '4', 'Big']
            col_labels = ['Low', '2', '3', '4', 'High']
            return matrix, row_labels, col_labels
            
        elif portfolio_type == 'size_inv':
            # 5x5 matrix
            matrix = np.full((5, 5), np.nan)
            for i in range(1, 6):
                for j in range(1, 6):
                    portfolio_name_old = f"S{i}I{j}"
                    size_str = 'Small' if i <= 2 else 'Big'
                    portfolio_name_new = f"{size_str}_S{i}I{j}"
                    
                    if portfolio_name_new in avg_returns:
                        matrix[i-1, j-1] = avg_returns[portfolio_name_new]
                    elif portfolio_name_old in avg_returns:
                        matrix[i-1, j-1] = avg_returns[portfolio_name_old]
            
            row_labels = ['Small', '2', '3', '4', 'Big']
            col_labels = ['Low', '2', '3', '4', 'High']
            return matrix, row_labels, col_labels
            
        return None, None, None
        
    def validate_portfolio_returns(self):
        """validate portfolio returns against tables 1-2 from ff5 paper"""
        print("\n" + "="*70)
        print("portfolio returns validation - tables 1-2")
        print(f"validation period: {PAPER_START} to {VALIDATION_END}")
        print("="*70)

        expected_matrices = {
            'size_bm': np.array([
                [0.26, 0.81, 0.85, 1.01, 1.15],
                [0.48, 0.72, 0.94, 0.94, 1.02],
                [0.50, 0.78, 0.79, 0.88, 1.07],
                [0.60, 0.57, 0.71, 0.85, 0.86],
                [0.46, 0.51, 0.48, 0.56, 0.62]
            ]),
            'size_op': np.array([
                [0.56, 0.94, 0.90, 0.95, 0.88],
                [0.59, 0.78, 0.84, 0.81, 0.98],
                [0.53, 0.77, 0.72, 0.78, 0.94],
                [0.57, 0.65, 0.63, 0.70, 0.82],
                [0.39, 0.33, 0.43, 0.47, 0.57]
            ]),
            'size_inv': np.array([
                [1.01, 0.98, 0.99, 0.89, 0.35],
                [0.92, 0.91, 0.92, 0.90, 0.48],
                [0.90, 0.93, 0.81, 0.82, 0.50],
                [0.79, 0.72, 0.71, 0.75, 0.54],
                [0.71, 0.52, 0.49, 0.48, 0.42]
            ])
        }
        
        validation_summary = []
        
        for portfolio_type in ['size_bm', 'size_op', 'size_inv']:
            print(f"\n{portfolio_type.replace('_', '-')} portfolios:")
            print("-" * 50)
            
            returns_df = self.calculate_portfolio_returns(portfolio_type)
            actual_matrix, row_labels, col_labels = self.create_return_matrix(returns_df, portfolio_type)
            expected_matrix = expected_matrices[portfolio_type]
            
            if actual_matrix is not None:
                print("\nexpected (ff5 paper):")
                self.print_matrix(expected_matrix, row_labels, col_labels)
                
                print("\nactual (your data):")
                self.print_matrix(actual_matrix, row_labels, col_labels)
                
                print("\ndifferences (actual - expected):")
                diff_matrix = actual_matrix - expected_matrix
                self.print_matrix(diff_matrix, row_labels, col_labels, "{:+6.2f}")
                valid_diffs = diff_matrix[~np.isnan(diff_matrix)]
                if len(valid_diffs) > 0:
                    mean_abs_diff = np.mean(np.abs(valid_diffs))
                    max_abs_diff = np.max(np.abs(valid_diffs))
                    rmse = np.sqrt(np.mean(valid_diffs**2))
                    
                    print(f"\nvalidation metrics:")
                    print(f"  mean absolute difference: {mean_abs_diff:.3f}%")
                    print(f"  max absolute difference:  {max_abs_diff:.3f}%")
                    print(f"  rmse:                     {rmse:.3f}%")
                    
                    status = "pass" if mean_abs_diff < 0.10 else "fail"
                    status_icon = "✓" if status == "pass" else "✗"
                    print(f"  status: {status} ({status_icon})")
                    
                    validation_summary.append({
                        'Portfolio_Type': portfolio_type,
                        'Mean_Abs_Diff': mean_abs_diff,
                        'Max_Abs_Diff': max_abs_diff,
                        'RMSE': rmse,
                        'Status': status
                    })
                    
                    comparison_df = pd.DataFrame({
                        'Portfolio': [f"{row}_{col}" for row in row_labels for col in col_labels],
                        'Expected': expected_matrix.flatten(),
                        'Actual': actual_matrix.flatten(),
                        'Difference': diff_matrix.flatten()
                    })
                    comparison_df.to_csv(
                        VALIDATION_OUTPUT_DIR / f'{portfolio_type}_comparison.csv', 
                        index=False
                                        )
                    
        if validation_summary:
            summary_df = pd.DataFrame(validation_summary)
            summary_df.to_csv(VALIDATION_OUTPUT_DIR / 'portfolio_validation_summary.csv', index=False)
            
            passed = sum(1 for v in validation_summary if v['Status'] == 'pass')
            total = len(validation_summary)
            print(f"\n{'='*70}")
            print(f"overall portfolio validation: {passed}/{total} passed")
            if passed == total:
                print("✓ all portfolio validations passed")
            else:
                print("✗ some portfolio validations failed")
            print(f"{'='*70}")
        
        return validation_summary

    def validate_table2_portfolios(self):
        """validate 2x4x4 portfolio returns against table 2 from ff5 paper"""
        print("\n" + "="*70)
        print("table 2 validation - 2×4×4 portfolio returns")
        print(f"validation period: {PAPER_START} to {VALIDATION_END}")
        print("="*70)
        
        expected_values = {
            'size_bm_op': {
                'Small': {
                    'Low_OP': [0.03, 0.72, 0.84, 0.93],
                    '2': [0.67, 0.76, 0.88, 1.08],
                    '3': [0.66, 0.88, 1.07, 1.30],
                    'High_OP': [0.81, 1.13, 1.22, 1.63]
                },
                'Big': {
                    'Low_OP': [0.24, 0.23, 0.37, 0.60],
                    '2': [0.41, 0.50, 0.47, 0.69],
                    '3': [0.40, 0.59, 0.68, 0.91],
                    'High_OP': [0.53, 0.64, 0.79, 0.71]
                }
            },
            'size_bm_inv': {
                'Small': {
                    'Low_Inv': [0.69, 0.99, 1.18, 1.23],
                    '2': [0.87, 0.92, 0.93, 1.08],
                    '3': [0.84, 0.95, 1.01, 0.97],
                    'High_Inv': [0.39, 0.75, 0.87, 1.01]
                },
                'Big': {
                    'Low_Inv': [0.58, 0.70, 0.62, 0.77],
                    '2': [0.49, 0.54, 0.54, 0.60],
                    '3': [0.49, 0.54, 0.56, 0.72],
                    'High_Inv': [0.49, 0.44, 0.39, 0.64]
                }
            },
            'size_op_inv': {
                'Small': {
                    'Low_Inv': [0.85, 1.01, 1.19, 1.27],
                    '2': [0.94, 0.90, 0.92, 1.04],
                    '3': [0.61, 0.93, 0.94, 1.06],
                    'High_Inv': [-0.09, 0.58, 0.76, 0.76]
                },
                'Big': {
                    'Low_Inv': [0.63, 0.66, 0.79, 0.70],
                    '2': [0.32, 0.43, 0.64, 0.64],
                    '3': [0.52, 0.57, 0.48, 0.53],
                    'High_Inv': [0.29, 0.25, 0.38, 0.65]
                }
            }
        }
        
        validation_results = []
        portfolio_configs = [
            ('size_bm_op', '4_size_bm_op_portfolios.csv', expected_values['size_bm_op']),
            ('size_bm_inv', '5_size_bm_inv_portfolios.csv', expected_values['size_bm_inv']),
            ('size_op_inv', '6_size_op_inv_portfolios.csv', expected_values['size_op_inv'])
        ]
        
        for portfolio_type, filename, expected_dict in portfolio_configs:
            print(f"\n{portfolio_type.replace('_', '-')} portfolios:")
            print("-" * 50)
            
            returns_df = self.calculate_portfolio_returns(portfolio_type)
            
            if returns_df.empty:
                print(f"  no data for {portfolio_type}")
                continue
            validation_returns = returns_df[
                (returns_df['date'] >= PAPER_START) & 
                (returns_df['date'] <= VALIDATION_END)
            ].copy()
            avg_returns = validation_returns.groupby('portfolio')['excess_return_pct'].mean()
            
            actual_matrices = {'Small': {}, 'Big': {}}
            for portfolio_name, ret in avg_returns.items():
                try:

                    parts = portfolio_name.split('_')
                    size_group = parts[0]  
                    
                    if size_group in actual_matrices:

                        var_part = parts[1]  
                        
                        if portfolio_type == 'size_bm_op':
                            bm_group = int(var_part[1]) - 1
                            op_group = int(var_part[3]) - 1
                            op_keys = ['Low_OP', '2', '3', 'High_OP']
                            row_key = op_keys[op_group]
                            
                            if row_key not in actual_matrices[size_group]:
                                actual_matrices[size_group][row_key] = [None] * 4
                            actual_matrices[size_group][row_key][bm_group] = ret
                            
                        elif portfolio_type == 'size_bm_inv':
                            bm_group = int(var_part[1]) - 1
                            inv_group = int(var_part[3]) - 1  
                            inv_keys = ['Low_Inv', '2', '3', 'High_Inv']
                            row_key = inv_keys[inv_group]
                            
                            if row_key not in actual_matrices[size_group]:
                                actual_matrices[size_group][row_key] = [None] * 4
                            actual_matrices[size_group][row_key][bm_group] = ret
                            
                        elif portfolio_type == 'size_op_inv':
                            op_group = int(var_part[1]) - 1
                            inv_group = int(var_part[3]) - 1
                            inv_keys = ['Low_Inv', '2', '3', 'High_Inv']
                            row_key = inv_keys[inv_group]
                            
                            if row_key not in actual_matrices[size_group]:
                                actual_matrices[size_group][row_key] = [None] * 4
                            actual_matrices[size_group][row_key][op_group] = ret
                            
                except (IndexError, ValueError) as e:
                    print(f"    warning: could not parse portfolio {portfolio_name}: {e}")
                    continue
            
            for size_group in ['Small', 'Big']:
                print(f"\n  {size_group} portfolios:")
                
                expected_matrix = expected_dict[size_group]
                actual_matrix = actual_matrices[size_group]

                row_keys = list(expected_matrix.keys())
                expected_array = []
                actual_array = []
                
                for row_key in row_keys:
                    expected_row = expected_matrix[row_key]
                    actual_row = actual_matrix.get(row_key, [None] * 4)
                    expected_array.append(expected_row)
                    actual_array.append(actual_row)
                
                expected_array = np.array(expected_array)
                actual_array = np.array(actual_array, dtype=float)
                
                print(f"    expected (paper):")
                self._print_table2_matrix(expected_array, row_keys, portfolio_type)
                
                print(f"    actual (your data):")
                self._print_table2_matrix(actual_array, row_keys, portfolio_type)
                
                print(f"    differences (actual - expected):")
                diff_array = actual_array - expected_array
                self._print_table2_matrix(diff_array, row_keys, portfolio_type, "{:+6.2f}")
                valid_mask = ~np.isnan(diff_array)
                if np.any(valid_mask):
                    valid_diffs = diff_array[valid_mask]
                    mean_abs_diff = np.mean(np.abs(valid_diffs))
                    max_abs_diff = np.max(np.abs(valid_diffs))
                    rmse = np.sqrt(np.mean(valid_diffs**2))
                    
                    status = "pass" if mean_abs_diff < 0.15 else "fail" 
                    print(f"    metrics: mad={mean_abs_diff:.3f}%, max={max_abs_diff:.3f}%, rmse={rmse:.3f}% - {status}")
                    
                    validation_results.append({
                        'Portfolio_Type': f"{portfolio_type}_{size_group}",
                        'Mean_Abs_Diff': mean_abs_diff,
                        'Max_Abs_Diff': max_abs_diff,
                        'RMSE': rmse,
                        'Status': status
                    })
        
        if validation_results:
            table2_df = pd.DataFrame(validation_results)
            table2_df.to_csv(VALIDATION_OUTPUT_DIR / 'table2_validation.csv', index=False)
            
            passed = sum(1 for v in validation_results if v['Status'] == 'pass')
            total = len(validation_results)
            print(f"\n{'='*70}")
            print(f"table 2 validation summary: {passed}/{total} passed")
            if passed == total:
                print("✓ all table 2 validations passed")
            else:
                print("✗ some table 2 validations failed")
            print(f"{'='*70}")
            
        return validation_results

    def _print_table2_matrix(self, matrix, row_labels, portfolio_type, format_str="{:6.2f}"):
        """helper function to print table 2 matrices with proper column labels"""

        if portfolio_type == 'size_bm_op':
            col_labels = ['Low B/M', '2', '3', 'High B/M']
        elif portfolio_type == 'size_bm_inv':
            col_labels = ['Low B/M', '2', '3', 'High B/M']
        elif portfolio_type == 'size_op_inv':
            col_labels = ['Low OP', '2', '3', 'High OP']
        else:
            col_labels = ['1', '2', '3', '4']
        header_label = "Var2\\Var1"
        header = f"      {header_label:<12s}"
        for col in col_labels:
            header += f"{col:>8s}"
        print(header)
 
        for i, row_label in enumerate(row_labels):
            row_str = f"      {row_label:<12s}"
            for j in range(len(col_labels)):
                if i < len(matrix) and j < len(matrix[i]) and not np.isnan(matrix[i, j]):
                    row_str += format_str.format(matrix[i, j]) + "  "
                else:
                    row_str += "   NaN  "
            print(row_str)
        
    def print_matrix(self, matrix, row_labels, col_labels, format_str="{:6.2f}"):
        """helper function to print matrices"""
        header = "Size\\Var"
        for col in col_labels:
            header += f"{col:>8s}"
        print(header)
        
        for i, row in enumerate(row_labels):
            row_str = f"{row:<7s}"
            for j in range(len(col_labels)):
                if not np.isnan(matrix[i, j]):
                    row_str += format_str.format(matrix[i, j]) + "  "
                else:
                    row_str += "   NaN  "
            print(row_str)
            
    def calculate_all_portfolio_returns(self):
        """calculate returns for all portfolio types and save for research use"""
        print("\n" + "="*70)
        print("calculating all portfolio returns for research")
        print("="*70)
        
        all_returns = {}
        
        for portfolio_type in self.portfolio_files.keys():
            print(f"\nprocessing {portfolio_type}...")
            returns_df = self.calculate_portfolio_returns(portfolio_type)
            all_returns[portfolio_type] = returns_df
                    
        return all_returns
        
    def generate_summary_report(self):
        """generate comprehensive validation summary report"""
        print("\n" + "="*70)
        print("generating validation summary report")
        print("="*70)
        
        report_lines = [
            "ff5 methodology validation report",
            "=" * 50,
            f"generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"full dataset period: {PAPER_START} to {PAPER_END}",
            f"validation period: {PAPER_START} to {VALIDATION_END}",
            "",
            "dataset overview:",
            f"  factors: {len(self.factors)} months",
            f"  stock universe: {len(self.stock_universe):,} observations",
            f"  portfolio files: {len(self.portfolio_files)} sets",
            "",
            "note: portfolio returns calculated for full period,",
            "      but validations performed on validation period only.",
            ""
        ]
        
        if (VALIDATION_OUTPUT_DIR / 'factor_validation.csv').exists():
            factor_results = pd.read_csv(VALIDATION_OUTPUT_DIR / 'factor_validation.csv')
            report_lines.extend([
                "factor validation results:",
                "  " + "factor   mean_diff   status".ljust(30),
                "  " + "-" * 25
            ])
            for _, row in factor_results.iterrows():
                status_icon = "✓" if row['Status'] == 'pass' else "✗"
                report_lines.append(f"  {row['Factor']:<8} {row['Mean_Diff']:>+8.3f}%   {status_icon}")
            report_lines.append("")
        
        if (VALIDATION_OUTPUT_DIR / 'portfolio_validation_summary.csv').exists():
            port_results = pd.read_csv(VALIDATION_OUTPUT_DIR / 'portfolio_validation_summary.csv')
            report_lines.extend([
                "portfolio validation results:",
                "  " + "type        rmse      status".ljust(30),
                "  " + "-" * 25
            ])
            for _, row in port_results.iterrows():
                status_icon = "✓" if row['Status'] == 'pass' else "✗"
                report_lines.append(f"  {row['Portfolio_Type']:<10} {row['RMSE']:>6.3f}%   {status_icon}")
            report_lines.append("")
        
        if (VALIDATION_OUTPUT_DIR / 'table2_validation.csv').exists():
            table2_results = pd.read_csv(VALIDATION_OUTPUT_DIR / 'table2_validation.csv')
            report_lines.extend([
                "table 2 validation results:",
                "  " + "type             rmse      status".ljust(35),
                "  " + "-" * 30
            ])
            for _, row in table2_results.iterrows():
                status_icon = "✓" if row['Status'] == 'pass' else "✗"
                report_lines.append(f"  {row['Portfolio_Type']:<15} {row['RMSE']:>6.3f}%   {status_icon}")
            report_lines.append("")
        
        report_lines.extend([
            "generated files:",
            f"  validation outputs: {VALIDATION_OUTPUT_DIR}/",
            "  - factor_validation.csv",
            "  - portfolio_validation_summary.csv",
            "  - table2_validation.csv", 
            "  - *_returns.csv (paper period)",
            "  - *_returns_full.csv (full period)",
            "  - *_comparison.csv (detailed comparisons)",
            "",
            "files ready for research use:",
            "  paper period (1963-2023): *_returns.csv",
            "  full period (1963-2023): *_returns_full.csv"
        ])
        
        report_text = "\n".join(report_lines)
        
        with open(VALIDATION_OUTPUT_DIR / 'validation_report.txt', 'w') as f:
            f.write(report_text)
        
        print(report_text)
        print(f"\nvalidation report saved to: {VALIDATION_OUTPUT_DIR / 'validation_report.txt'}")
        
    def run_complete_validation(self):
        """run complete validation and portfolio return calculation pipeline"""
        print("="*80)
        print("ff5 complete validation and portfolio returns pipeline")
        print(f"portfolio returns: {PAPER_START} to {PAPER_END}")
        print(f"validations: {PAPER_START} to {VALIDATION_END}")
        print("="*80)
        
        self.load_data()
        
        factor_results = self.validate_factor_returns()
        
        portfolio_results = self.validate_portfolio_returns()
        
        table2_results = self.validate_table2_portfolios()
        
        all_returns = self.calculate_all_portfolio_returns()
        
        self.generate_summary_report()
        
        print("\n" + "="*80)
        print("validation pipeline complete")
        print("="*80)
        print(f"all outputs saved to: {VALIDATION_OUTPUT_DIR}")
        print("ready for dynamic ff5 research!")

if __name__ == "__main__":
    validator = FF5Validator(DATA_DIR)
    validator.run_complete_validation()
#!/usr/bin/env python3
"""
ff5 dataset creation following exact methodology
creates ff5 factors, filtered stock universe, and portfolio assignments
"""

import pandas as pd
import numpy as np
import wrds
import pandas_datareader.data as web
from pathlib import Path
from datetime import datetime
from pandas.tseries.offsets import MonthEnd
import warnings
from typing import Dict, Any, Tuple, Optional
warnings.filterwarnings('ignore')

# configuration
START_DATE = '1963-07-01'
END_DATE = '2023-12-31'
OUTPUT_DIR = Path('ff5_data')
OUTPUT_DIR.mkdir(exist_ok=True)

class FF5DatasetCreator:
    def __init__(self, start_date: str, end_date: str):
        self.start_date = start_date
        self.end_date = end_date
        self.wrds_conn: Optional[wrds.Connection] = None
        
    def connect_wrds(self) -> None:
        """establish wrds connection"""
        print("Connecting to WRDS...")
        try:
            self.wrds_conn = wrds.Connection()
        except Exception:
            username = input("WRDS Username: ")
            self.wrds_conn = wrds.Connection(wrds_username=username)
        print("Connected to WRDS")
        
    def get_ff5_factors(self) -> pd.DataFrame:
        """download ff5 factors from kenneth french library"""
        print("\n1. downloading ff5 factors from kenneth french library...")
        
        try:
            ff5_raw = web.DataReader(
                'F-F_Research_Data_5_Factors_2x3',
                'famafrench',
                start=self.start_date,
                end=self.end_date
            )[0]
            
            ff5_factors = ff5_raw.reset_index()
            ff5_factors['date'] = pd.to_datetime(ff5_factors['Date'].dt.to_timestamp())
            ff5_factors = ff5_factors.rename(columns={
                'Mkt-RF': 'Mkt-RF', 'SMB': 'SMB', 'HML': 'HML',
                'RMW': 'RMW', 'CMA': 'CMA', 'RF': 'RF'
            })
            
            ff5_factors = ff5_factors[['date', 'Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'RF']]
            ff5_factors['date'] = ff5_factors['date'] + MonthEnd(0)
            ff5_factors.columns = ['Date', 'Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'RF']
            ff5_factors.to_csv(OUTPUT_DIR / 'ff5_factors.csv', index=False)
            
            print(f"  saved ff5 factors: {len(ff5_factors)} months")
            return ff5_factors
            
        except Exception as e:
            print(f"error downloading ff5 factors: {e}")
            empty_df = pd.DataFrame({
                'Date': [], 'Mkt-RF': [], 'SMB': [], 
                'HML': [], 'RMW': [], 'CMA': [], 'RF': []
            })
            return empty_df
        
    def get_crsp_data(self) -> pd.DataFrame:
        """get crsp monthly data with ff5 filters"""
        print("\n2. extracting crsp monthly data...")
        
        if self.wrds_conn is None:
            raise ValueError("WRDS connection not established")
        
        # query for crsp monthly data
        crsp_query = f"""
            SELECT a.permno, a.permco, a.date, b.shrcd, b.exchcd,
                   a.ret, a.retx, a.shrout, a.prc, a.cfacpr, a.cfacshr,
                   b.ticker, b.comnam
            FROM crsp.msf AS a
            LEFT JOIN crsp.msenames AS b
                ON a.permno = b.permno
                AND b.namedt <= a.date
                AND a.date <= b.nameendt
            WHERE a.date BETWEEN '{self.start_date}' AND '{self.end_date}'
                AND b.exchcd BETWEEN 1 AND 3
                AND b.shrcd IN (10, 11)
        """
        
        crsp_monthly = self.wrds_conn.raw_sql(crsp_query, date_cols=['date'])
        numeric_columns = ['permco', 'permno', 'shrcd', 'exchcd', 'cfacpr', 'cfacshr']
        for column in numeric_columns:
            crsp_monthly[column] = pd.to_numeric(crsp_monthly[column], errors='coerce')
        
        crsp_monthly['jdate'] = crsp_monthly['date'] + MonthEnd(0)
        crsp_monthly['prc'] = pd.to_numeric(crsp_monthly['prc'], errors='coerce')
        crsp_monthly['shrout'] = pd.to_numeric(crsp_monthly['shrout'], errors='coerce')
        crsp_monthly['me'] = (crsp_monthly['prc'].abs() * crsp_monthly['shrout']) / 1000

        delisting_query = f"""
            SELECT permno, dlret, dlstdt 
            FROM crsp.msedelist
            WHERE dlstdt >= '{self.start_date}'
        """
        delisting_returns = self.wrds_conn.raw_sql(delisting_query, date_cols=['dlstdt'])
        delisting_returns['permno'] = pd.to_numeric(delisting_returns['permno'], errors='coerce')
        delisting_returns['jdate'] = delisting_returns['dlstdt'] + MonthEnd(0)
        crsp_monthly = pd.merge(
            crsp_monthly,
            delisting_returns[['permno', 'jdate', 'dlret']],
            on=['permno', 'jdate'],
            how='left'
        )
        crsp_monthly['dlret'] = pd.to_numeric(crsp_monthly['dlret'], errors='coerce').fillna(0)
        crsp_monthly['ret'] = pd.to_numeric(crsp_monthly['ret'], errors='coerce')
        crsp_monthly['ret_adj'] = crsp_monthly['ret'].fillna(0)

        delisting_mask = crsp_monthly['dlret'].notna() & (crsp_monthly['dlret'] != 0)
        crsp_monthly.loc[delisting_mask, 'ret_adj'] = (
            (1 + crsp_monthly.loc[delisting_mask, 'ret'].fillna(0)) * 
            (1 + crsp_monthly.loc[delisting_mask, 'dlret']) - 1
        )
        
        print(f"  crsp data: {len(crsp_monthly)} observations")
        return crsp_monthly
        
    def get_compustat_data(self) -> pd.DataFrame:
        """get compustat annual data"""
        print("\n3. extracting compustat annual data...")
        
        if self.wrds_conn is None:
            raise ValueError("WRDS connection not established")
        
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
                AND datadate <= '{self.end_date}'
        """
        
        comp = self.wrds_conn.raw_sql(comp_query, date_cols=['datadate'])
        numeric_cols = ['at', 'ceq', 'txdb', 'itcb', 'pstkrv', 'pstkl', 'pstk',
                       'revt', 'cogs', 'xsga', 'xint']
        for col in numeric_cols:
            comp[col] = pd.to_numeric(comp[col], errors='coerce')

        comp['be'] = comp['ceq'].fillna(0)
        comp['be'] = comp['be'] + comp['txdb'].fillna(0)
        comp['be'] = comp['be'] + comp['itcb'].fillna(0)
        
        ps = comp['pstkrv'].fillna(comp['pstkl'].fillna(comp['pstk'].fillna(0)))
        comp['be'] = comp['be'] - ps
        comp['be'] = comp['be'].where(comp['be'] > 0)
        comp['op_numerator'] = (comp['revt'].fillna(0) - 
                               comp['cogs'].fillna(0) - 
                               comp['xsga'].fillna(0) - 
                               comp['xint'].fillna(0))
        comp['op'] = comp['op_numerator'] / comp['be']
        comp['op'] = comp['op'].where(np.isfinite(comp['op']))
        comp = comp.sort_values(['gvkey', 'datadate'])
        comp['at_lag'] = comp.groupby('gvkey')['at'].shift(1)
        comp['inv'] = (comp['at'] - comp['at_lag']) / comp['at_lag']
        comp['inv'] = comp['inv'].where(
            (comp['at_lag'] > 0) & np.isfinite(comp['inv'])
        )
        
        print(f"  compustat data: {len(comp)} firm-years")
        return comp
        
    def merge_crsp_compustat(self, crsp: pd.DataFrame, comp: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """merge crsp and compustat using ccm link"""
        print("\n4. merging crsp and compustat data...")
        
        if self.wrds_conn is None:
            raise ValueError("WRDS connection not established")

        ccm_query = """
            SELECT gvkey, lpermno as permno, linkdt, linkenddt
            FROM crsp.ccmxpf_linktable
            WHERE linktype IN ('LU', 'LC', 'LD', 'LN', 'LS', 'LX')
                AND linkprim IN ('P', 'C')
        """
        
        ccm = self.wrds_conn.raw_sql(ccm_query, date_cols=['linkdt', 'linkenddt'])
        ccm['permno'] = pd.to_numeric(ccm['permno'], errors='coerce')
        ccm['linkenddt'] = ccm['linkenddt'].fillna(pd.to_datetime('2099-12-31'))
        
        comp_merged = pd.merge(comp, ccm, on='gvkey', how='inner')
        comp_merged = comp_merged[
            (comp_merged['datadate'] >= comp_merged['linkdt']) & 
            (comp_merged['datadate'] <= comp_merged['linkenddt'])
        ].copy()
        
        comp_merged['formation_date'] = pd.to_datetime(
            (comp_merged['datadate'].dt.year + 1).astype(str) + '-06-30'
        )
        comp_merged['formation_date'] = comp_merged['formation_date'] + MonthEnd(0)
        crsp_june = crsp[crsp['jdate'].dt.month == 6].copy()
        crsp_june = crsp_june[['permno', 'jdate', 'me', 'exchcd']].copy()
        crsp_june = crsp_june.rename(columns={'me': 'me_june'})
        
        crsp_dec = crsp[crsp['jdate'].dt.month == 12].copy()
        crsp_dec = crsp_dec[['permno', 'jdate', 'me']].copy()
        crsp_dec = crsp_dec.rename(columns={'me': 'me_dec'})
        crsp_dec['year'] = crsp_dec['jdate'].dt.year
        
        merged_data = []
        
        for year in range(1963, 2024):
            formation_date = pd.to_datetime(f'{year}-06-30') + MonthEnd(0)
            
            june_data = crsp_june[crsp_june['jdate'] == formation_date].copy()
            dec_data = crsp_dec[crsp_dec['year'] == year - 1][['permno', 'me_dec']].copy()
            comp_data = comp_merged[comp_merged['formation_date'] == formation_date][
                ['permno', 'be', 'op', 'inv']
            ].copy()
            
            if len(june_data) > 0 and len(dec_data) > 0 and len(comp_data) > 0:
                year_data = pd.merge(june_data, dec_data, on='permno', how='inner')
                year_data = pd.merge(year_data, comp_data, on='permno', how='inner')
                
                year_data['bm'] = year_data['be'] / year_data['me_dec']
                year_data['bm'] = year_data['bm'].where(year_data['bm'] > 0)
                
                if len(year_data) > 0:
                    merged_data.append(year_data)
        
        if merged_data:
            final_data = pd.concat(merged_data, ignore_index=True)
            stock_info = crsp.groupby('permno')[['ticker', 'comnam']].last().reset_index()
            final_data = pd.merge(final_data, stock_info, on='permno', how='left')
        else:
            final_data = pd.DataFrame()
        
        print(f"  merged data: {len(final_data)} observations")
        return final_data, crsp
        
    def calculate_breakpoints(self, data: pd.DataFrame) -> Dict[Any, Dict[str, Any]]:
        """calculate nyse breakpoints for each june"""
        print("\n5. calculating nyse breakpoints...")
        
        breakpoints = {}
        
        for date in data['jdate'].unique():
            nyse = data[(data['jdate'] == date) & (data['exchcd'] == 1)].copy()
            
            if len(nyse) < 100:
                continue
                
            bp = {'date': date}
            for var, var_name in [('me_june', 'size'), ('bm', 'bm'), ('op', 'op'), ('inv', 'inv')]:
                if var in nyse.columns:
                    clean_data = nyse[var].dropna()
                    if len(clean_data) > 0:
                        if var_name == 'size':
                            bp['size_median'] = clean_data.median()
                            bp['size_quintiles'] = [
                                clean_data.quantile(q) for q in [0.2, 0.4, 0.6, 0.8]
                            ]
                        else:
                            bp[f'{var_name}_30'] = clean_data.quantile(0.3)
                            bp[f'{var_name}_70'] = clean_data.quantile(0.7)
                            bp[f'{var_name}_quintiles'] = [
                                clean_data.quantile(q) for q in [0.2, 0.4, 0.6, 0.8]
                            ]
                            bp[f'{var_name}_quartiles'] = [
                                clean_data.quantile(q) for q in [0.25, 0.5, 0.75]
                            ]
            if 'size_median' in bp:
                small = nyse[nyse['me_june'] <= bp['size_median']].copy()
                big = nyse[nyse['me_june'] > bp['size_median']].copy()
                
                for stocks, label in [(small, 'small'), (big, 'big')]:
                    if len(stocks) > 10:
                        for var in ['bm', 'op', 'inv']:
                            if var in stocks.columns:
                                clean_data = stocks[var].dropna()
                                if len(clean_data) > 5:
                                    bp[f'{var}_quartiles_{label}'] = [
                                        clean_data.quantile(q) for q in [0.25, 0.5, 0.75]
                                    ]
            
            breakpoints[date] = bp
        
        print(f"  calculated breakpoints for {len(breakpoints)} formation dates")
        return breakpoints
        
    def assign_portfolios(self, data: pd.DataFrame, breakpoints: Dict[Any, Dict[str, Any]], crsp_full: pd.DataFrame) -> None:
        """assign stocks to portfolios and save mappings"""
        print("\n6. assigning stocks to portfolios...")
        
        if data.empty:
            print("  warning: no data available for portfolio assignment")
            return
        def create_assignments(portfolio_data, filename, portfolio_name):
            if portfolio_data:
                df = pd.DataFrame(portfolio_data)
                df.to_csv(OUTPUT_DIR / filename, index=False)
                print(f"    saved {len(df)} {portfolio_name} assignments")
            else:
                print(f"    warning: no {portfolio_name} portfolios created")
        
        print("  creating size-b/m portfolios (5x5)...")
        size_bm = []
        
        june_dates = sorted([date for date in data['jdate'].unique() if date.month == 6])
        print(f"  processing {len(june_dates)} june formation dates")

        for date in june_dates:
            if date not in breakpoints:
                continue
                
            bp = breakpoints[date]
            date_data = data[data['jdate'] == date].copy()
            
            valid_stocks = date_data[
                date_data['me_june'].notna() & 
                date_data['bm'].notna()
            ].copy()
            
            if len(valid_stocks) == 0 or 'size_quintiles' not in bp or len(bp['size_quintiles']) != 4:
                continue
            
            try:
                valid_stocks['size_group'] = pd.cut(
                    valid_stocks['me_june'],
                    bins=[-np.inf] + bp['size_quintiles'] + [np.inf],
                    labels=['1', '2', '3', '4', '5']
                )
                
                if 'bm_quintiles' in bp and len(bp['bm_quintiles']) == 4:
                    valid_stocks['bm_group'] = pd.cut(
                        valid_stocks['bm'],
                        bins=[-np.inf] + bp['bm_quintiles'] + [np.inf],
                        labels=['1', '2', '3', '4', '5']
                    )
                    
                    for _, stock_row in valid_stocks.iterrows():
                        if (not pd.isna(stock_row['size_group']) and 
                            not pd.isna(stock_row['bm_group'])):
                            
                            size_str = 'Small' if stock_row['size_group'] in ['1', '2'] else 'Big'
                            portfolio_name = f"{size_str}_S{stock_row['size_group']}B{stock_row['bm_group']}"
                            for month in pd.date_range(
                                start=date + pd.DateOffset(months=1), 
                                end=min(date + pd.DateOffset(months=12), 
                                        pd.to_datetime('2023-12-31')),
                                freq='M'
                            ):
                                size_bm.append({
                                    'date': month + MonthEnd(0),
                                    'permno': stock_row['permno'],
                                    'portfolio': portfolio_name,
                                    'size_group': str(stock_row['size_group']),
                                    'bm_group': str(stock_row['bm_group'])
                                })
            except Exception as e:
                print(f"    warning: error processing date {date}: {e}")
                continue
        
        create_assignments(size_bm, '1_size_bm_portfolios.csv', 'Size-B/M')
        
        print("  creating size-op portfolios (5x5)...")
        size_op = []

        june_dates = sorted([date for date in data['jdate'].unique() if date.month == 6])
        print(f"  processing {len(june_dates)} june formation dates")

        for date in june_dates:
            if date not in breakpoints:
                continue
                
            bp = breakpoints[date]
            date_data = data[data['jdate'] == date].copy()
            valid_stocks = date_data[
                date_data['me_june'].notna() & 
                date_data['op'].notna()
            ].copy()
            
            if len(valid_stocks) == 0 or 'size_quintiles' not in bp or 'op_quintiles' not in bp:
                continue
            
            try:
                valid_stocks['size_group'] = pd.cut(
                    valid_stocks['me_june'],
                    bins=[-np.inf] + bp['size_quintiles'] + [np.inf],
                    labels=['1', '2', '3', '4', '5']
                )
                
                valid_stocks['op_group'] = pd.cut(
                    valid_stocks['op'],
                    bins=[-np.inf] + bp['op_quintiles'] + [np.inf],
                    labels=['1', '2', '3', '4', '5']
                )
                
                for _, stock_row in valid_stocks.iterrows():
                    if (not pd.isna(stock_row['size_group']) and 
                        not pd.isna(stock_row['op_group'])):

                        size_str = 'Small' if stock_row['size_group'] in ['1', '2'] else 'Big'
                        portfolio_name = f"{size_str}_S{stock_row['size_group']}O{stock_row['op_group']}"

                        for month in pd.date_range(
                            start=date + pd.DateOffset(months=1), 
                            end=min(date + pd.DateOffset(months=12), 
                                    pd.to_datetime('2023-12-31')),  
                            freq='M'
                        ):
                            size_op.append({
                                'date': month + MonthEnd(0),
                                'permno': stock_row['permno'],
                                'portfolio': portfolio_name,
                                'size_group': str(stock_row['size_group']),
                                'op_group': str(stock_row['op_group'])
                            })
            except Exception as e:
                print(f"    warning: error processing date {date}: {e}")
                continue
        
        create_assignments(size_op, '2_size_op_portfolios.csv', 'Size-OP')

        print("  creating size-inv portfolios (5x5)...")
        size_inv = []

        june_dates = sorted([date for date in data['jdate'].unique() if date.month == 6])
        print(f"  processing {len(june_dates)} june formation dates")

        for date in june_dates:
            if date not in breakpoints:
                continue
                
            bp = breakpoints[date]
            date_data = data[data['jdate'] == date].copy()
            valid_stocks = date_data[
                date_data['me_june'].notna() & 
                date_data['inv'].notna()
            ].copy()
            
            if len(valid_stocks) == 0 or 'size_quintiles' not in bp or 'inv_quintiles' not in bp:
                continue
            
            try:
                valid_stocks['size_group'] = pd.cut(
                    valid_stocks['me_june'],
                    bins=[-np.inf] + bp['size_quintiles'] + [np.inf],
                    labels=['1', '2', '3', '4', '5']
                )
                
                
                valid_stocks['inv_group'] = pd.cut(
                    valid_stocks['inv'],
                    bins=[-np.inf] + bp['inv_quintiles'] + [np.inf],
                    labels=['1', '2', '3', '4', '5']
                )

                
                for _, stock_row in valid_stocks.iterrows():
                    if (not pd.isna(stock_row['size_group']) and 
                        not pd.isna(stock_row['inv_group'])):
                        
                        size_str = 'Small' if stock_row['size_group'] in ['1', '2'] else 'Big'
                        portfolio_name = f"{size_str}_S{stock_row['size_group']}I{stock_row['inv_group']}"
                        
                        for month in pd.date_range(
                            start=date + pd.DateOffset(months=1), 
                            end=min(date + pd.DateOffset(months=12), 
                                    pd.to_datetime('2023-12-31')),  
                            freq='M'
                        ):
                            size_inv.append({
                                'date': month + MonthEnd(0),
                                'permno': stock_row['permno'],
                                'portfolio': portfolio_name,
                                'size_group': str(stock_row['size_group']),
                                'inv_group': str(stock_row['inv_group'])
                            })
            except Exception as e:
                print(f"    warning: error processing date {date}: {e}")
                continue
        
        create_assignments(size_inv, '3_size_inv_portfolios.csv', 'Size-Inv')
        portfolio_configs = [
            (4, ['bm', 'op'], '4_size_bm_op_portfolios.csv'),
            (5, ['bm', 'inv'], '5_size_bm_inv_portfolios.csv'), 
            (6, ['op', 'inv'], '6_size_op_inv_portfolios.csv')
        ]
        
        for portfolio_num, vars_combo, filename in portfolio_configs:
            print(f"  creating size-{vars_combo[0]}-{vars_combo[1]} portfolios (2x4x4)...")
            portfolio_data = []
            
            june_dates = sorted([date for date in data['jdate'].unique() if date.month == 6])
            print(f"  processing {len(june_dates)} june formation dates")
            
            for date in june_dates:
                if date not in breakpoints:
                    continue
                    
                bp = breakpoints[date]
                date_data = data[data['jdate'] == date].copy()
                
                valid_mask = date_data['me_june'].notna()
                for var in vars_combo:
                    valid_mask = valid_mask & date_data[var].notna()
                valid_stocks = date_data[valid_mask].copy()
                
                if len(valid_stocks) == 0 or 'size_median' not in bp:
                    continue
                
                try:
                    valid_stocks['size_group'] = (valid_stocks['me_june'] > bp['size_median']).astype(int) + 1
                    for _, row in valid_stocks.iterrows():
                        size_label = 'small' if row['size_group'] == 1 else 'big'
                        
                        groups = {}
                        valid_stock = True
                        
                        for var in vars_combo:
                            key = f'{var}_quartiles_{size_label}'
                            if key in bp and len(bp[key]) == 3:
                                group_val = pd.cut([row[var]], 
                                            bins=[-np.inf] + bp[key] + [np.inf],
                                            labels=['1', '2', '3', '4'])[0]
                                
                                if pd.isna(group_val):
                                    valid_stock = False
                                    break
                                groups[var] = str(group_val)
                            else:
                                valid_stock = False
                                break
                        
                        if valid_stock:
                            size_str = 'Small' if row['size_group'] == 1 else 'Big'
                            portfolio_name = f"{size_str}_{vars_combo[0][0].upper()}{groups[vars_combo[0]]}{vars_combo[1][0].upper()}{groups[vars_combo[1]]}"
                            
                            for month in pd.date_range(
                                start=date + pd.DateOffset(months=1), 
                                end=min(date + pd.DateOffset(months=12), 
                                        pd.to_datetime('2023-12-31')),
                                freq='M'
                            ):
                                portfolio_data.append({
                                    'date': month + MonthEnd(0),
                                    'permno': row['permno'],
                                    'portfolio': portfolio_name,
                                    'size_group': size_str,
                                    f'{vars_combo[0]}_group': groups[vars_combo[0]],
                                    f'{vars_combo[1]}_group': groups[vars_combo[1]]
                                })
                except Exception as e:
                    print(f"    warning: error processing date {date}: {e}")
                    continue
            
            create_assignments(portfolio_data, filename, f'Size-{vars_combo[0]}-{vars_combo[1]}')
        
    def save_stock_universe(self, data: pd.DataFrame, crsp_full: pd.DataFrame) -> None:
        """save the filtered stock universe with all variables"""
        print("\n7. saving stock universe...")
        
        if data.empty:
            print("  warning: no data to save for stock universe")
            return
        stock_chars = data.groupby('permno').agg({
            'ticker': 'last',
            'comnam': 'last',
            'exchcd': 'last',
            'me_june': 'mean',
            'bm': 'mean',
            'op': 'mean',
            'inv': 'mean'
        }).reset_index()
        
        stock_universe_data = []
        for permno in data['permno'].unique():
            stock_data = crsp_full[crsp_full['permno'] == permno].copy()
            if not stock_data.empty:
                stock_data = stock_data[['permno', 'date', 'jdate', 'ret_adj', 'me', 
                                       'prc', 'shrout', 'exchcd']].copy()
                stock_universe_data.append(stock_data)
        
        if stock_universe_data:
            full_data = pd.concat(stock_universe_data, ignore_index=True)
            full_data = pd.merge(
                full_data,
                stock_chars[['permno', 'ticker', 'comnam']],
                on='permno',
                how='left'
            )
            
            full_data.to_csv(OUTPUT_DIR / 'stock_universe.csv', index=False)
            print(f"  saved {len(full_data)} stock-month observations")
            print(f"  unique stocks: {full_data['permno'].nunique()}")
        else:
            print("  warning: no data to save")
        
    def validate_results(self) -> None:
        """validate the created datasets"""
        print("\n" + "="*60)
        print("dataset validation summary")
        print("="*60)
        
        files_to_check = [
            'ff5_factors.csv',
            'stock_universe.csv',
            '1_size_bm_portfolios.csv',
            '2_size_op_portfolios.csv', 
            '3_size_inv_portfolios.csv',
            '4_size_bm_op_portfolios.csv',
            '5_size_bm_inv_portfolios.csv',
            '6_size_op_inv_portfolios.csv'
        ]
        
        for file_name in files_to_check:
            file_path = OUTPUT_DIR / file_name
            if file_path.exists():
                try:
                    df = pd.read_csv(file_path)
                    print(f"✓ {file_name}: {len(df):,} rows, {len(df.columns)} columns")
                    if 'Date' in df.columns or 'date' in df.columns:
                        date_col = 'Date' if 'Date' in df.columns else 'date'
                        min_date = df[date_col].min()
                        max_date = df[date_col].max()
                        print(f"   date range: {min_date} to {max_date}")
                except Exception as e:
                    print(f"✗ {file_name}: error reading file - {e}")
            else:
                print(f"✗ {file_name}: file not found")
        

    def run(self) -> None:
        """execute the full pipeline"""
        print("="*60)
        print("ff5 dataset creation - complete methodology")
        print("="*60)
        
        try:
            self.connect_wrds()
            
            ff5_factors = self.get_ff5_factors()
            crsp_data = self.get_crsp_data()
            comp_data = self.get_compustat_data()
            
            merged_data, crsp_full = self.merge_crsp_compustat(crsp_data, comp_data)
            
            breakpoints = self.calculate_breakpoints(merged_data)
            
            self.assign_portfolios(merged_data, breakpoints, crsp_full)
            
            self.save_stock_universe(merged_data, crsp_full)
            
            print("\n" + "="*60)
            print("dataset creation complete!")
            print(f"all files saved to: {OUTPUT_DIR}")
            
            self.validate_results()
            
        except Exception as e:
            print(f"\nerror: {e}")
            import traceback
            traceback.print_exc()
            raise
        finally:
            if self.wrds_conn:
                self.wrds_conn.close()

if __name__ == "__main__":
    creator = FF5DatasetCreator(START_DATE, END_DATE)
    creator.run()

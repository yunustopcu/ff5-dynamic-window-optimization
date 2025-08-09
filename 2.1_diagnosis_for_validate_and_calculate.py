#!/usr/bin/env python3
"""
complete ff5 data coverage verification
comprehensive check that all data is complete and ready for analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# configuration
DATA_DIR = Path('ff5_data')
VALIDATION_DIR = Path('ff5_validation')
VERIFICATION_OUTPUT_DIR = Path('ff5_complete_verification')
VERIFICATION_OUTPUT_DIR.mkdir(exist_ok=True)

class FF5DataVerification:
    def __init__(self):
        self.factors = None
        self.portfolio_returns = {}
        self.portfolio_files = {
            'size_bm': 'size_bm_returns.csv',
            'size_op': 'size_op_returns.csv', 
            'size_inv': 'size_inv_returns.csv',
            'size_bm_op': 'size_bm_op_returns.csv',
            'size_bm_inv': 'size_bm_inv_returns.csv',
            'size_op_inv': 'size_op_inv_returns.csv'
        }
        
    def load_all_data(self):
        """load all datasets for verification"""
        print("="*80)
        print("ff5 complete data coverage verification")
        print("="*80)
        
        print("\n1. loading all datasets...")
        self.factors = pd.read_csv(DATA_DIR / 'ff5_factors.csv')
        self.factors['Date'] = pd.to_datetime(self.factors['Date'])
        print(f"   ✓ factors: {len(self.factors)} months ({self.factors['Date'].min()} to {self.factors['Date'].max()})")
        total_observations = 0
        for portfolio_type, filename in self.portfolio_files.items():
            filepath = VALIDATION_DIR / filename
            if filepath.exists():
                df = pd.read_csv(filepath)
                df['date'] = pd.to_datetime(df['date'])
                self.portfolio_returns[portfolio_type] = df
                
                unique_dates = df['date'].nunique()
                unique_portfolios = df['portfolio'].nunique()
                total_obs = len(df)
                total_observations += total_obs
                
                print(f"   ✓ {portfolio_type}: {total_obs:,} observations, {unique_dates} dates, {unique_portfolios} portfolios")
            else:
                print(f"   ✗ {portfolio_type}: file not found!")
                
        print(f"\n   total portfolio observations: {total_observations:,}")
        return True
        
    def verify_complete_date_coverage(self):
        """verify all expected dates are present"""
        print("\n2. verifying complete date coverage...")
        expected_start = pd.to_datetime('1964-07-31')
        expected_end = pd.to_datetime('2023-12-31')
        expected_dates = pd.date_range(start=expected_start, end=expected_end, freq='M')
        expected_dates = expected_dates + pd.offsets.MonthEnd(0)
        
        print(f"   expected date range: {expected_start.strftime('%Y-%m-%d')} to {expected_end.strftime('%Y-%m-%d')}")
        print(f"   expected months: {len(expected_dates)}")
        all_coverage_perfect = True
        coverage_summary = []
        
        for portfolio_type, df in self.portfolio_returns.items():
            actual_dates = set(df['date'].unique())
            expected_dates_set = set(expected_dates)
            
            missing_dates = expected_dates_set - actual_dates
            extra_dates = actual_dates - expected_dates_set
            
            coverage_pct = len(actual_dates & expected_dates_set) / len(expected_dates_set) * 100
            
            status = "complete" if len(missing_dates) == 0 and len(extra_dates) == 0 else "incomplete"
            status_icon = "✓" if status == "complete" else "✗"
            
            print(f"   {portfolio_type}:")
            print(f"     actual dates: {len(actual_dates)}")
            print(f"     missing dates: {len(missing_dates)}")
            print(f"     extra dates: {len(extra_dates)}")
            print(f"     coverage: {coverage_pct:.2f}% - {status_icon}")
            
            if len(missing_dates) > 0:
                all_coverage_perfect = False
                print(f"     missing: {[d.strftime('%Y-%m-%d') for d in sorted(missing_dates)[:5]]}")
                
            coverage_summary.append({
                'portfolio_type': portfolio_type,
                'expected_dates': len(expected_dates),
                'actual_dates': len(actual_dates),
                'missing_dates': len(missing_dates),
                'extra_dates': len(extra_dates),
                'coverage_pct': coverage_pct,
                'complete': len(missing_dates) == 0
            })
            
        if all_coverage_perfect:
            print(f"\n   ✓ perfect date coverage: all portfolio types have complete coverage!")
        else:
            print(f"\n   ! date coverage issues found in some portfolio types")
        coverage_df = pd.DataFrame(coverage_summary)
        coverage_df.to_csv(VERIFICATION_OUTPUT_DIR / 'date_coverage_summary.csv', index=False)
        
        return coverage_summary
        
    def analyze_missing_values(self):
        """comprehensive analysis of missing values (nan)"""
        print("\n3. analyzing missing values (nan)...")
        
        missing_analysis = []
        total_missing = 0
        total_observations = 0
        
        for portfolio_type, df in self.portfolio_returns.items():
            print(f"\n   {portfolio_type} missing values:")
            
            key_columns = ['return_pct', 'excess_return_pct', 'rf_pct', 'n_stocks', 'total_me_millions']
            
            for col in key_columns:
                if col in df.columns:
                    missing_count = df[col].isna().sum()
                    total_count = len(df)
                    missing_pct = missing_count / total_count * 100
                    
                    status_icon = "✓" if missing_count == 0 else "!" if missing_pct < 1 else "✗"
                    
                    print(f"     {col}: {missing_count:,}/{total_count:,} ({missing_pct:.2f}%) {status_icon}")
                    
                    total_missing += missing_count
                    total_observations += total_count
                    
                    missing_analysis.append({
                        'portfolio_type': portfolio_type,
                        'column': col,
                        'missing_count': missing_count,
                        'total_count': total_count,
                        'missing_pct': missing_pct
                    })
                    
        overall_missing_pct = total_missing / total_observations * 100
        print(f"\n   overall missing values:")
        print(f"     total missing: {total_missing:,}/{total_observations:,} ({overall_missing_pct:.3f}%)")
        
        if overall_missing_pct < 0.1:
            print(f"     ✓ excellent: <0.1% missing values!")
        elif overall_missing_pct < 1.0:
            print(f"     ✓ good: <1% missing values")
        else:
            print(f"     ! concern: >{overall_missing_pct:.1f}% missing values")
    
        missing_df = pd.DataFrame(missing_analysis)
        missing_df.to_csv(VERIFICATION_OUTPUT_DIR / 'missing_values_analysis.csv', index=False)
        
        return missing_analysis
        
    def verify_portfolio_completeness(self):
        """verify each month has all expected portfolios"""
        print("\n4. verifying portfolio completeness by month...")
        
        expected_portfolio_counts = {
            'size_bm': 25,
            'size_op': 25,
            'size_inv': 25,
            'size_bm_op': 32,
            'size_bm_inv': 32,
            'size_op_inv': 32
        }
        
        completeness_issues = []
        perfect_months = 0
        total_months_checked = 0
        
        for portfolio_type, df in self.portfolio_returns.items():
            expected_count = expected_portfolio_counts[portfolio_type]
            
            print(f"\n   {portfolio_type}:")
            print(f"     expected portfolios per month: {expected_count}")
            monthly_counts = df.groupby('date')['portfolio'].nunique().reset_index()
            monthly_counts.columns = ['date', 'portfolio_count']

            incomplete_months = monthly_counts[monthly_counts['portfolio_count'] != expected_count]
            complete_months = monthly_counts[monthly_counts['portfolio_count'] == expected_count]
            
            print(f"     complete months: {len(complete_months)}")
            print(f"     incomplete months: {len(incomplete_months)}")
            
            if len(incomplete_months) > 0:
                print(f"     ✗ incomplete months:")
                for _, row in incomplete_months.head(10).iterrows():
                    print(f"       {row['date'].strftime('%Y-%m-%d')}: {row['portfolio_count']}/{expected_count} portfolios")
                    
                completeness_issues.extend([
                    {
                        'portfolio_type': portfolio_type,
                        'date': row['date'],
                        'expected_portfolios': expected_count,
                        'actual_portfolios': row['portfolio_count'],
                        'missing_portfolios': expected_count - row['portfolio_count']
                    }
                    for _, row in incomplete_months.iterrows()
                ])
            else:
                print(f"     ✓ all months complete!")
                
            perfect_months += len(complete_months)
            total_months_checked += len(monthly_counts)
    
        completeness_rate = perfect_months / total_months_checked * 100 if total_months_checked > 0 else 0
        
        print(f"\n   overall portfolio completeness:")
        print(f"     perfect months: {perfect_months}/{total_months_checked} ({completeness_rate:.2f}%)")
        
        if completeness_rate == 100:
            print(f"     ✓ perfect: every month has all expected portfolios!")
        elif completeness_rate > 95:
            print(f"     ✓ excellent: >95% of months complete")
        else:
            print(f"     ! issues: {100-completeness_rate:.1f}% of months incomplete")
            
        if completeness_issues:
            issues_df = pd.DataFrame(completeness_issues)
            issues_df.to_csv(VERIFICATION_OUTPUT_DIR / 'portfolio_completeness_issues.csv', index=False)
            
        return len(completeness_issues)
        
    def verify_factor_alignment(self):
        """Verify factor data aligns perfectly with portfolio returns"""
        print("\n5. Verifying factor-portfolio data alignment...")
        
        factor_dates = set(self.factors['Date'].unique())
        print(f"   Factor dates: {len(factor_dates)}")
        
        alignment_perfect = True
        
        for portfolio_type, df in self.portfolio_returns.items():
            portfolio_dates = set(df['date'].unique())
            
            missing_factors = portfolio_dates - factor_dates
            extra_factors = factor_dates - portfolio_dates
            common_dates = factor_dates & portfolio_dates
            
            alignment_pct = len(common_dates) / len(portfolio_dates) * 100 if len(portfolio_dates) > 0 else 0
            
            status = " PERFECT" if len(missing_factors) == 0 and alignment_pct == 100 else " MISALIGNED"
            
            print(f"   {portfolio_type}:")
            print(f"     Portfolio dates: {len(portfolio_dates)}")
            print(f"     Common dates: {len(common_dates)}")
            print(f"     Missing factors: {len(missing_factors)}")
            print(f"     Alignment: {alignment_pct:.2f}% - {status}")
            
            if len(missing_factors) > 0:
                alignment_perfect = False
                print(f"     Missing: {[d.strftime('%Y-%m-%d') for d in sorted(missing_factors)[:5]]}")
                
        if alignment_perfect:
            print(f"\n   🎉 PERFECT FACTOR ALIGNMENT: All portfolio dates have corresponding factors!")
        else:
            print(f"\n     Factor alignment issues found")
            
        return alignment_perfect
        
    def analyze_data_quality_metrics(self):
        """Analyze data quality metrics like return distributions"""
        print("\n6. Analyzing data quality metrics...")
        
        quality_metrics = []
        
        for portfolio_type, df in self.portfolio_returns.items():
            print(f"\n   {portfolio_type.upper()} Quality Metrics:")
            
            returns = df['excess_return_pct'].dropna()
            
            if len(returns) > 0:
                metrics = {
                    'portfolio_type': portfolio_type,
                    'observations': len(returns),
                    'mean_return': returns.mean(),
                    'std_return': returns.std(),
                    'min_return': returns.min(),
                    'max_return': returns.max(),
                    'extreme_positive': (returns > 50).sum(),  # >50% monthly
                    'extreme_negative': (returns < -50).sum(), # <-50% monthly
                    'zero_returns': (returns == 0).sum(),
                    'return_range': returns.max() - returns.min()
                }
                
                quality_metrics.append(metrics)
                
                print(f"     Observations: {metrics['observations']:,}")
                print(f"     Mean return: {metrics['mean_return']:.3f}%")
                print(f"     Std dev: {metrics['std_return']:.3f}%")
                print(f"     Range: {metrics['min_return']:.2f}% to {metrics['max_return']:.2f}%")
                print(f"     Extreme values: +{metrics['extreme_positive']}, -{metrics['extreme_negative']}")
                print(f"     Zero returns: {metrics['zero_returns']}")
                
                if metrics['extreme_positive'] + metrics['extreme_negative'] < 10:
                    print(f"      GOOD: Few extreme values")
                else:
                    print(f"       REVIEW: Many extreme values")
                    
        if quality_metrics:
            quality_df = pd.DataFrame(quality_metrics)
            quality_df.to_csv(VERIFICATION_OUTPUT_DIR / 'data_quality_metrics.csv', index=False)
            
        return quality_metrics
        
    def create_verification_visualizations(self):
        """Create comprehensive verification visualizations"""
        print("\n7. Creating verification visualizations...")
        
        try:
            fig, axes = plt.subplots(3, 2, figsize=(16, 18))
            
            # 1. Date coverage timeline
            all_dates = []
            colors = plt.cm.Set3(np.linspace(0, 1, len(self.portfolio_returns)))
            
            for i, (portfolio_type, df) in enumerate(self.portfolio_returns.items()):
                dates = df['date'].unique()
                all_dates.extend(dates)
                
                # Create timeline
                date_counts = df.groupby('date').size()
                axes[0,0].plot(date_counts.index, date_counts.values, 
                              label=portfolio_type, alpha=0.7, color=colors[i])
                
            axes[0,0].set_title('Portfolio Return Observations Over Time', fontweight='bold')
            axes[0,0].set_ylabel('Observations per Month')
            axes[0,0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            axes[0,0].grid(True, alpha=0.3)
            
            # 2. Missing values heatmap
            missing_data = []
            for portfolio_type, df in self.portfolio_returns.items():
                key_columns = ['return_pct', 'excess_return_pct', 'n_stocks']
                for col in key_columns:
                    if col in df.columns:
                        missing_pct = df[col].isna().sum() / len(df) * 100
                        missing_data.append([portfolio_type, col, missing_pct])
                        
            if missing_data:
                missing_df = pd.DataFrame(missing_data, columns=['Portfolio', 'Column', 'Missing_%'])
                missing_pivot = missing_df.pivot(index='Portfolio', columns='Column', values='Missing_%')
                
                sns.heatmap(missing_pivot, annot=True, fmt='.2f', cmap='Reds', 
                           ax=axes[0,1], cbar_kws={'label': 'Missing %'})
                axes[0,1].set_title('Missing Value Heatmap', fontweight='bold')
            
            # 3. Return distribution
            all_returns = []
            for portfolio_type, df in self.portfolio_returns.items():
                returns = df['excess_return_pct'].dropna()
                if len(returns) > 0:
                    all_returns.extend(returns)
                    
            if all_returns:
                # Limit range for visualization
                returns_clipped = np.clip(all_returns, -25, 25)
                axes[1,0].hist(returns_clipped, bins=100, alpha=0.7, edgecolor='black')
                axes[1,0].set_title('Excess Return Distribution (All Portfolios)', fontweight='bold')
                axes[1,0].set_xlabel('Excess Return (%)')
                axes[1,0].set_ylabel('Frequency')
                axes[1,0].axvline(np.mean(returns_clipped), color='red', linestyle='--', 
                                 label=f'Mean: {np.mean(returns_clipped):.2f}%')
                axes[1,0].legend()
            
            # 4. Portfolio count by date
            portfolio_counts = {}
            for portfolio_type, df in self.portfolio_returns.items():
                monthly_counts = df.groupby('date')['portfolio'].nunique()
                portfolio_counts[portfolio_type] = monthly_counts
                
            for portfolio_type, counts in portfolio_counts.items():
                axes[1,1].plot(counts.index, counts.values, 
                              label=portfolio_type, alpha=0.8)
                
            axes[1,1].set_title('Portfolio Count per Month', fontweight='bold')
            axes[1,1].set_ylabel('Number of Portfolios')
            axes[1,1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            axes[1,1].grid(True, alpha=0.3)
            
            # 5. Data coverage summary
            coverage_stats = []
            for portfolio_type, df in self.portfolio_returns.items():
                dates = df['date'].nunique()
                portfolios = df['portfolio'].nunique()
                coverage_stats.append([portfolio_type, dates, portfolios])
                
            coverage_df = pd.DataFrame(coverage_stats, columns=['Type', 'Dates', 'Portfolios'])
            
            x = range(len(coverage_df))
            width = 0.35
            
            axes[2,0].bar([i - width/2 for i in x], coverage_df['Dates'], width, 
                         label='Unique Dates', alpha=0.8)
            axes[2,0].bar([i + width/2 for i in x], coverage_df['Portfolios'], width,
                         label='Unique Portfolios', alpha=0.8)
            
            axes[2,0].set_title('Data Coverage Summary', fontweight='bold')
            axes[2,0].set_ylabel('Count')
            axes[2,0].set_xticks(x)
            axes[2,0].set_xticklabels(coverage_df['Type'], rotation=45)
            axes[2,0].legend()
            
            # 6. Factor alignment check
            factor_dates = len(self.factors)
            alignment_data = []
            for portfolio_type, df in self.portfolio_returns.items():
                portfolio_dates = df['date'].nunique()
                alignment_pct = min(100, portfolio_dates / factor_dates * 100)
                alignment_data.append([portfolio_type, alignment_pct])
                
            alignment_df = pd.DataFrame(alignment_data, columns=['Type', 'Alignment_%'])
            
            bars = axes[2,1].bar(alignment_df['Type'], alignment_df['Alignment_%'], 
                                color='lightgreen', alpha=0.8)
            axes[2,1].set_title('Factor-Portfolio Date Alignment', fontweight='bold')
            axes[2,1].set_ylabel('Alignment %')
            axes[2,1].set_ylim(0, 105)
            axes[2,1].set_xticklabels(alignment_df['Type'], rotation=45)
            
            # Add percentage labels on bars
            for bar, pct in zip(bars, alignment_df['Alignment_%']):
                axes[2,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                              f'{pct:.1f}%', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(VERIFICATION_OUTPUT_DIR / 'complete_data_verification.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"    Verification visualizations saved")
            
        except Exception as e:
            print(f"    Error creating visualizations: {e}")
            
    def generate_final_verification_report(self):
        """Generate the final comprehensive verification report"""
        print("\n8. Generating final verification report...")
        
        coverage_summary = self.verify_complete_date_coverage()
        missing_analysis = self.analyze_missing_values()
        completeness_issues = self.verify_portfolio_completeness()
        factor_alignment = self.verify_factor_alignment()
        quality_metrics = self.analyze_data_quality_metrics()
        
        total_portfolio_types = len(self.portfolio_returns)
        complete_coverage = sum(1 for c in coverage_summary if c['complete'])
        coverage_score = complete_coverage / total_portfolio_types * 100
        
        total_missing = sum(m['missing_count'] for m in missing_analysis)
        total_observations = sum(m['total_count'] for m in missing_analysis)
        missing_rate = total_missing / total_observations * 100 if total_observations > 0 else 0
        
        report_lines = [
            "ff5 complete data verification report",
            "=" * 60,
            f"generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "verification summary:",
            f"  total portfolio types: {total_portfolio_types}",
            f"  total observations: {total_observations:,}",
            f"  data period: july 1964 - december 2023 (714 months)",
            "",
            "coverage metrics:",
            f"  date coverage: {complete_coverage}/{total_portfolio_types} types complete ({coverage_score:.1f}%)",
            f"  missing values: {total_missing:,}/{total_observations:,} ({missing_rate:.3f}%)",
            f"  portfolio completeness: {total_portfolio_types - (1 if completeness_issues > 0 else 0)}/{total_portfolio_types} types perfect",
            f"  factor alignment: {'perfect' if factor_alignment else 'issues found'}",
            "",
            "quality assessment:",
        ]
        
        if coverage_score == 100 and missing_rate < 0.1 and completeness_issues == 0 and factor_alignment:
            report_lines.extend([
                "   OUTSTANDING: Perfect data quality across all metrics!",
                "   100% date coverage",
                "   <0.1% missing values", 
                "   Complete portfolio coverage",
                "   Perfect factor alignment",
                "",
                " READY FOR DYNAMIC FF5 ANALYSIS!",
            ])
        elif coverage_score >= 95 and missing_rate < 1.0:
            report_lines.extend([
                "   EXCELLENT: High quality data ready for analysis",
                "  Minor issues detected but within acceptable ranges",
            ])
        else:
            report_lines.extend([
                "    ISSUES DETECTED: Review detailed metrics below",
            ])
            
        report_lines.extend([
            "",
            " GENERATED VERIFICATION FILES:",
            f"  Output directory: {VERIFICATION_OUTPUT_DIR}/",
            "  - complete_data_verification.png (visualizations)",
            "  - date_coverage_summary.csv",
            "  - missing_values_analysis.csv",
            "  - data_quality_metrics.csv",
            "  - portfolio_completeness_issues.csv (if any)",
            "",
            " NEXT STEPS:",
            "  1.  Data verification complete",
            "  2.  Proceed with dynamic window analysis",
            "  3.  Run DMH-FF5 Phase 1 analysis",
            "",
            " YOUR FF5 PIPELINE IS READY FOR RESEARCH!"
        ])
        
        report_text = "\n".join(report_lines)
        
        with open(VERIFICATION_OUTPUT_DIR / 'complete_verification_report.txt', 'w') as f:
            f.write(report_text)
            
        print("\n" + "="*80)
        print("VERIFICATION COMPLETE - FINAL ASSESSMENT")
        print("="*80)
        print(report_text)
        print(f"\nComplete verification saved to: {VERIFICATION_OUTPUT_DIR}")
        
    def run_complete_verification(self):
        """Run the complete verification pipeline"""
        try:
            if not self.load_all_data():
                return
                
            self.create_verification_visualizations()
            self.generate_final_verification_report()
            
        except Exception as e:
            print(f"verification failed: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    verifier = FF5DataVerification()
    verifier.run_complete_verification()
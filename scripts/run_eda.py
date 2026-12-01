#!/usr/bin/env python3
"""
EDA Script for stockAI Project
Run this first to understand the data before modeling.
"""

import sys
sys.path.insert(0, str(__file__.rsplit('/', 2)[0]))

import pandas as pd
import numpy as np
import yaml
import json
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Visualization
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Load config
CONFIG_PATH = Path(__file__).parent.parent / "config" / "settings.yaml"
FEATURE_CONFIG_PATH = Path(__file__).parent.parent / "config" / "feature_config.yaml"

with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

with open(FEATURE_CONFIG_PATH) as f:
    feature_config = yaml.safe_load(f)


def load_data(path: str) -> pd.DataFrame:
    """Load and validate data."""
    df = pd.read_csv(path, parse_dates=[config['data']['date_column']])
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    return df


def validate_data(df: pd.DataFrame) -> dict:
    """Run all validation checks."""
    checks = {}

    # Basic checks
    checks['no_nulls'] = df.isnull().sum().sum() == 0
    checks['null_counts'] = df.isnull().sum().to_dict()

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    checks['no_infinite'] = np.isfinite(df[numeric_cols]).all().all()
    checks['infinite_counts'] = {
        col: np.sum(~np.isfinite(df[col])) for col in numeric_cols
    }

    checks['no_duplicate_dates'] = df['Date'].duplicated().sum() == 0
    checks['chronological'] = df['Date'].is_monotonic_increasing

    # Target validation
    target_col = config['data']['target_class_column']
    checks['target_classes_valid'] = set(df[target_col].unique()) <= {'HOLD', 'BUY', 'SELL'}
    checks['target_distribution'] = df[target_col].value_counts().to_dict()

    # Class balance
    class_counts = df[target_col].value_counts()
    checks['min_class_count'] = int(class_counts.min())
    checks['class_balance_ratio'] = float(class_counts.min() / class_counts.max())

    # Sufficient data
    checks['sufficient_data'] = len(df) > 100

    # Feature coverage
    cls_features = feature_config['classification_features']
    reg_features = feature_config['regression_features']
    checks['classification_features_present'] = all(f in df.columns for f in cls_features)
    checks['regression_features_present'] = all(f in df.columns for f in reg_features)
    checks['missing_cls_features'] = [f for f in cls_features if f not in df.columns]
    checks['missing_reg_features'] = [f for f in reg_features if f not in df.columns]

    return checks


def analyze_targets(df: pd.DataFrame):
    """Analyze target variables."""
    target_class = config['data']['target_class_column']
    target_price = config['data']['target_price_column']
    target_return = config['data']['target_return_column']

    print("\n=== TARGET ANALYSIS ===")
    print(f"\nClass Distribution:")
    print(df[target_class].value_counts())
    print(f"\nClass Percentages:")
    print(df[target_class].value_counts(normalize=True).mul(100).round(2))

    print(f"\nTarget Price Stats:")
    print(df[target_price].describe())

    print(f"\nTarget Return Stats:")
    print(df[target_return].describe())

    # Class conditional statistics
    print(f"\nTarget Return by Class:")
    for cls in ['HOLD', 'BUY', 'SELL']:
        subset = df[df[target_class] == cls][target_return]
        print(f"  {cls}: mean={subset.mean():.4f}, std={subset.std():.4f}, "
              f"min={subset.min():.4f}, max={subset.max():.4f}")


def analyze_features(df: pd.DataFrame):
    """Analyze feature distributions and correlations."""
    cls_features = feature_config['classification_features']
    reg_features = feature_config['regression_features']

    print("\n=== FEATURE ANALYSIS ===")
    print(f"Classification features: {len(cls_features)}")
    print(f"Regression features: {len(reg_features)}")

    # Correlation with target (classification)
    target_class = config['data']['target_class_column']

    # Encode target for correlation
    target_map = {'HOLD': 0, 'BUY': 1, 'SELL': 2}
    df['target_encoded'] = df[target_class].map(target_map)

    correlations = {}
    for feat in cls_features:
        if feat in df.columns:
            corr = df[feat].corr(df['target_encoded'], method='spearman')
            correlations[feat] = corr

    # Top correlated features
    sorted_corr = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
    print("\nTop 15 features by |Spearman correlation| with target:")
    for feat, corr in sorted_corr[:15]:
        print(f"  {feat}: {corr:.4f}")

    return correlations


def plot_eda(df: pd.DataFrame, output_dir: Path):
    """Generate EDA plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target_class = config['data']['target_class_column']
    target_price = config['data']['target_price_column']
    target_return = config['data']['target_return_column']

    # 1. Price trend
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    axes[0].plot(df['Date'], df['Close_df'], label='Close', alpha=0.7)
    axes[0].set_title('TCS Close Price')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df['Date'], df['Volume_df'], label='Volume', alpha=0.7, color='orange')
    axes[1].set_title('Volume')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(df['Date'], df[target_return] * 100, label='Target Return %', alpha=0.7, color='green')
    axes[2].set_title('Target Return (%)')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'price_trends.png', dpi=150)
    plt.close()

    # 2. Class distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    class_counts = df[target_class].value_counts()
    axes[0].pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%')
    axes[0].set_title('Target Class Distribution')

    axes[1].bar(class_counts.index, class_counts.values, color=['gray', 'green', 'red'])
    axes[1].set_title('Target Class Counts')
    axes[1].set_ylabel('Count')

    plt.tight_layout()
    plt.savefig(output_dir / 'class_distribution.png', dpi=150)
    plt.close()

    # 3. Target return by class
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for cls in ['HOLD', 'BUY', 'SELL']:
        subset = df[df[target_class] == cls][target_return]
        axes[0].hist(subset, bins=50, alpha=0.5, label=cls, density=True)
    axes[0].set_title('Target Return Distribution by Class')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    df.boxplot(column=target_return, by=target_class, ax=axes[1])
    axes[1].set_title('Target Return by Class')
    axes[1].set_ylabel('Return')

    plt.tight_layout()
    plt.savefig(output_dir / 'return_by_class.png', dpi=150)
    plt.close()

    # 4. Correlation heatmap (top features)
    cls_features = feature_config['classification_features']
    available_features = [f for f in cls_features if f in df.columns]
    corr_matrix = df[available_features + ['target_encoded']].corr(method='spearman')

    fig, ax = plt.subplots(figsize=(16, 14))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=False, cmap='RdBu_r', center=0,
                square=True, linewidths=0.5, cbar_kws={'shrink': 0.8})
    ax.set_title('Feature Correlation Matrix (Spearman)')
    plt.tight_layout()
    plt.savefig(output_dir / 'correlation_heatmap.png', dpi=150)
    plt.close()

    # 5. Feature distributions by class (top 6 correlated)
    correlations = analyze_features(df)
    top_features = [f for f, _ in sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)[:6]]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    for idx, feat in enumerate(top_features):
        for cls in ['HOLD', 'BUY', 'SELL']:
            subset = df[df[target_class] == cls][feat]
            axes[idx].hist(subset, bins=30, alpha=0.5, label=cls, density=True)
        axes[idx].set_title(f'{feat} by Class')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'top_features_by_class.png', dpi=150)
    plt.close()

    print(f"\nPlots saved to {output_dir}")


def generate_report(df: pd.DataFrame, checks: dict, correlations: dict, output_dir: Path):
    """Generate EDA report as JSON."""
    report = {
        'timestamp': datetime.now().isoformat(),
        'data_summary': {
            'n_rows': int(len(df)),
            'n_columns': int(len(df.columns)),
            'date_range': {
                'start': df['Date'].min().isoformat(),
                'end': df['Date'].max().isoformat()
            },
            'memory_usage_mb': float(df.memory_usage(deep=True).sum() / 1024**2)
        },
        'validation': checks,
        'target_analysis': {
            'class_distribution': df[config['data']['target_class_column']].value_counts().to_dict(),
            'target_price_stats': df[config['data']['target_price_column']].describe().to_dict(),
            'target_return_stats': df[config['data']['target_return_column']].describe().to_dict()
        },
        'top_correlations': dict(sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)[:20]),
        'feature_counts': {
            'classification': len(feature_config['classification_features']),
            'regression': len(feature_config['regression_features'])
        },
        'split_info': {
            'train_ratio': config['split']['train_ratio'],
            'val_ratio': config['split']['val_ratio'],
            'test_ratio': config['split']['test_ratio'],
            'chronological': config['split']['chronological']
        }
    }

    report_path = output_dir / 'eda_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)

    print(f"Report saved to {report_path}")
    return report


def main():
    print("=" * 60)
    print("stockAI - Exploratory Data Analysis")
    print("=" * 60)

    # Paths
    data_path = Path(__file__).parent.parent / config['data']['path']
    output_dir = Path(__file__).parent.parent / "reports" / "eda"

    # Load data
    df = load_data(data_path)

    # Validate
    print("\n=== VALIDATION CHECKS ===")
    checks = validate_data(df)
    for check, result in checks.items():
        if isinstance(result, (bool, int, float)):
            status = "✓" if result else "✗"
            print(f"  {status} {check}: {result}")
        elif isinstance(result, dict):
            print(f"  {check}: {len(result)} items")

    # Analyze
    analyze_targets(df)
    correlations = analyze_features(df)

    # Plot
    plot_eda(df, output_dir)

    # Report
    generate_report(df, checks, correlations, output_dir)

    # Summary
    print("\n" + "=" * 60)
    print("EDA COMPLETE")
    print("=" * 60)
    print(f"Data: {len(df)} rows, {len(df.columns)} columns")
    print(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"Class balance: {checks['target_distribution']}")
    print(f"Min class count: {checks['min_class_count']}")
    print(f"Output: {output_dir}")

    # Exit code based on validation
    critical_checks = ['no_nulls', 'no_infinite', 'no_duplicate_dates',
                       'chronological', 'target_classes_valid', 'sufficient_data',
                       'classification_features_present', 'regression_features_present']
    if all(checks.get(c, False) for c in critical_checks):
        print("\n✓ All critical checks passed")
        return 0
    else:
        print("\n✗ Some critical checks failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
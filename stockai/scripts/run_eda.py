#!/usr/bin/env python
"""Run Exploratory Data Analysis for stockAI."""

import sys
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from stockai.data.loader import load_data
from stockai.data.validator import validate_data
from stockai.config import load_settings

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_eda(data_path: str = None, output_dir: str = "reports/eda"):
    """Run comprehensive EDA."""
    settings = load_settings()
    data_path = data_path or settings.data.path

    # Load data
    logger.info(f"Loading data from {data_path}")
    df = load_data(data_path)

    # Validate
    logger.info("Running data validation...")
    report = validate_data(df)
    logger.info(f"Validation passed: {report.passed}")

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 1. Basic info
    logger.info("Generating basic statistics...")
    with open(output_path / "basic_info.txt", "w") as f:
        f.write(f"Shape: {df.shape}\n")
        f.write(f"Date range: {df[settings.data.date_column].min()} to {df[settings.data.date_column].max()}\n")
        f.write(f"Columns: {list(df.columns)}\n\n")
        f.write("Data types:\n")
        f.write(str(df.dtypes))
        f.write("\n\nDescriptive statistics:\n")
        f.write(str(df.describe()))

    # 2. Target class distribution
    logger.info("Analyzing target distribution...")
    target_col = settings.data.target_class_column
    class_counts = df[target_col].value_counts()
    class_pct = df[target_col].value_counts(normalize=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    class_counts.plot(kind='bar', ax=axes[0], title='Target Class Counts')
    axes[0].set_ylabel('Count')
    class_pct.plot(kind='bar', ax=axes[1], title='Target Class Distribution (%)')
    axes[1].set_ylabel('Percentage')
    plt.tight_layout()
    plt.savefig(output_path / "target_distribution.png", dpi=150)
    plt.close()

    # 3. Price trends
    logger.info("Plotting price trends...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    date_col = settings.data.date_column

    axes[0, 0].plot(df[date_col], df['Close_df'])
    axes[0, 0].set_title('Close Price Over Time')
    axes[0, 0].set_ylabel('Price')

    axes[0, 1].plot(df[date_col], df['Daily_Return'])
    axes[0, 1].set_title('Daily Returns')
    axes[0, 1].set_ylabel('Return %')

    axes[1, 0].plot(df[date_col], df['Volume_df'])
    axes[1, 0].set_title('Volume Over Time')
    axes[1, 0].set_ylabel('Volume')

    axes[1, 1].plot(df[date_col], df[settings.data.target_price_column])
    axes[1, 1].set_title('Target Price')
    axes[1, 1].set_ylabel('Price')

    plt.tight_layout()
    plt.savefig(output_path / "price_trends.png", dpi=150)
    plt.close()

    # 4. Correlation heatmap (numeric features)
    logger.info("Generating correlation heatmap...")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr = df[numeric_cols].corr()

    plt.figure(figsize=(20, 16))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=False, cmap='RdBu_r', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.5})
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(output_path / "correlation_heatmap.png", dpi=150)
    plt.close()

    # 5. Feature distributions by class
    logger.info("Plotting feature distributions by class...")
    clf_features = settings.features.classification[:8]  # Reduced set
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for idx, feat in enumerate(clf_features):
        if feat in df.columns:
            for cls in ['HOLD', 'BUY', 'SELL']:
                subset = df[df[target_col] == cls][feat]
                axes[idx].hist(subset, alpha=0.5, label=cls, bins=30, density=True)
            axes[idx].set_title(feat)
            axes[idx].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path / "feature_distributions_by_class.png", dpi=150)
    plt.close()

    # 6. Stationarity tests
    logger.info("Running stationarity tests...")
    from statsmodels.tsa.stattools import adfuller, kpss

    key_series = ['Close_df', 'Daily_Return', 'Volume_df', 'RSI', 'MACD']
    stationarity_results = []

    for col in key_series:
        if col in df.columns:
            series = df[col].dropna()
            if len(series) > 20:
                # ADF test
                adf_stat, adf_p, _, _, _, _ = adfuller(series)
                # KPSS test
                kpss_stat, kpss_p, _, _ = kpss(series, regression='c')
                stationarity_results.append({
                    'feature': col,
                    'adf_stat': adf_stat,
                    'adf_p': adf_p,
                    'adf_stationary': adf_p < 0.05,
                    'kpss_stat': kpss_stat,
                    'kpss_p': kpss_p,
                    'kpss_stationary': kpss_p > 0.05,
                })

    stationarity_df = pd.DataFrame(stationarity_results)
    stationarity_df.to_csv(output_path / "stationarity_tests.csv", index=False)

    # 7. Missing values check
    logger.info("Checking missing values...")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        missing.to_csv(output_path / "missing_values.csv")
        logger.warning(f"Found missing values:\n{missing}")
    else:
        logger.info("No missing values found")

    # 8. Save summary report
    logger.info("Saving EDA summary...")
    with open(output_path / "eda_summary.md", "w") as f:
        f.write("# EDA Summary Report\n\n")
        f.write(f"**Data Shape**: {df.shape}\n")
        f.write(f"**Date Range**: {df[date_col].min().date()} to {df[date_col].max().date()}\n")
        f.write(f"**Target Distribution**:\n")
        for cls, cnt in class_counts.items():
            f.write(f"  - {cls}: {cnt} ({class_pct[cls]:.1f}%)\n")
        f.write(f"\n**Stationarity Results**:\n")
        for _, row in stationarity_df.iterrows():
            f.write(f"  - {row['feature']}: ADF p={row['adf_p']:.4f} ({'Stationary' if row['adf_stationary'] else 'Non-stationary'}), ")
            f.write(f"KPSS p={row['kpss_p']:.4f} ({'Stationary' if row['kpss_stationary'] else 'Non-stationary'})\n")

    logger.info(f"EDA complete! Reports saved to {output_path}")
    return output_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run EDA for stockAI")
    parser.add_argument("--data", type=str, help="Path to data CSV")
    parser.add_argument("--output", type=str, default="reports/eda", help="Output directory")
    args = parser.parse_args()

    run_eda(args.data, args.output)
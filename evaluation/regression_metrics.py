"""
Regression Evaluation Metrics
Comprehensive metrics for regression model evaluation.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, mean_absolute_percentage_error,
    r2_score, median_absolute_error, max_error, explained_variance_score
)
from scipy import stats
import logging

logger = logging.getLogger(__name__)


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray,
                        lower: Optional[np.ndarray] = None,
                        upper: Optional[np.ndarray] = None,
                        alpha: float = 0.05) -> Dict:
    """
    Comprehensive regression evaluation.

    Args:
        y_true: True values
        y_pred: Predicted values
        lower: Lower prediction interval bounds
        upper: Upper prediction interval bounds
        alpha: Significance level for intervals

    Returns:
        Dict with all metrics
    """
    # Remove NaN values (e.g., from LSTM warmup)
    valid = ~np.isnan(y_pred)
    y_true_valid = y_true[valid]
    y_pred_valid = y_pred[valid]

    if len(y_pred_valid) == 0:
        return {'error': 'No valid predictions'}

    # Point prediction metrics
    metrics = {
        'mae': float(mean_absolute_error(y_true_valid, y_pred_valid)),
        'rmse': float(np.sqrt(mean_squared_error(y_true_valid, y_pred_valid))),
        'mape': float(mean_absolute_percentage_error(y_true_valid, y_pred_valid)),
        'r2': float(r2_score(y_true_valid, y_pred_valid)),
        'median_ae': float(median_absolute_error(y_true_valid, y_pred_valid)),
        'max_error': float(max_error(y_true_valid, y_pred_valid)),
        'explained_variance': float(explained_variance_score(y_true_valid, y_pred_valid)),
        'n_samples': int(len(y_true_valid)),
        'n_removed': int((~valid).sum())
    }

    # Directional accuracy
    if len(y_true_valid) > 1:
        direction_true = np.sign(np.diff(y_true_valid, prepend=y_true_valid[0]))
        direction_pred = np.sign(np.diff(y_pred_valid, prepend=y_pred_valid[0]))
        metrics['directional_accuracy'] = float(np.mean(direction_true == direction_pred))
    else:
        metrics['directional_accuracy'] = 1.0

    # Residual analysis
    residuals = y_true_valid - y_pred_valid
    metrics['residual_mean'] = float(np.mean(residuals))
    metrics['residual_std'] = float(np.std(residuals))
    metrics['residual_skew'] = float(stats.skew(residuals))
    metrics['residual_kurtosis'] = float(stats.kurtosis(residuals))

    # Normality test (Shapiro-Wilk, limited to 5000 samples)
    if len(residuals) <= 5000:
        try:
            _, p_value = stats.shapiro(residuals)
            metrics['residual_normality_p'] = float(p_value)
            metrics['residuals_normal'] = p_value > 0.05
        except Exception:
            metrics['residual_normality_p'] = None
            metrics['residuals_normal'] = None

    # Autocorrelation (Ljung-Box test)
    if len(residuals) > 10:
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox
            lb_result = acorr_ljungbox(residuals, lags=min(10, len(residuals)//2), return_df=True)
            metrics['ljung_box_pvalue'] = float(lb_result['lb_pvalue'].min())
            metrics['residuals_autocorrelated'] = metrics['ljung_box_pvalue'] < 0.05
        except ImportError:
            metrics['ljung_box_pvalue'] = None
            metrics['residuals_autocorrelated'] = None

    # Heteroscedasticity test (Breusch-Pagan)
    try:
        from statsmodels.stats.diagnostic import het_breuschpagan
        bp_result = het_breuschpagan(residuals, np.column_stack([y_pred_valid, np.ones_like(y_pred_valid)]))
        metrics['breusch_pagan_pvalue'] = float(bp_result[1])
        metrics['heteroscedastic'] = metrics['breusch_pagan_pvalue'] < 0.05
    except ImportError:
        metrics['breusch_pagan_pvalue'] = None
        metrics['heteroscedastic'] = None

    # Prediction interval metrics (if available)
    if lower is not None and upper is not None:
        lower_valid = lower[valid]
        upper_valid = upper[valid]

        # Coverage
        coverage = np.mean((y_true_valid >= lower_valid) & (y_true_valid <= upper_valid))
        metrics['interval_coverage'] = float(coverage)
        metrics['target_coverage'] = 1 - alpha

        # Width metrics
        widths = upper_valid - lower_valid
        metrics['interval_avg_width'] = float(np.mean(widths))
        metrics['interval_median_width'] = float(np.median(widths))
        metrics['interval_width_std'] = float(np.std(widths))

        # Interval score (proper scoring rule)
        under = np.where(y_true_valid < lower_valid, lower_valid - y_true_valid, 0)
        over = np.where(y_true_valid > upper_valid, y_true_valid - upper_valid, 0)
        interval_score = np.mean(widths + 2/alpha * (under + over))
        metrics['interval_score'] = float(interval_score)

        # Winkler score
        winkler_score = np.mean(widths + 2/alpha * under + 2/alpha * over)
        metrics['winkler_score'] = float(winkler_score)

        # Asymmetry
        metrics['under_coverage'] = float(np.mean(y_true_valid < lower_valid))
        metrics['over_coverage'] = float(np.mean(y_true_valid > upper_valid))

    return metrics


def compare_models(results: Dict[str, Dict], primary_metric: str = 'mae') -> pd.DataFrame:
    """
    Compare multiple regression models side by side.

    Args:
        results: Dict of {model_name: metrics_dict}
        primary_metric: Metric to sort by (lower is better for MAE/RMSE)

    Returns:
        DataFrame with comparison
    """
    comparison = []

    for model_name, metrics in results.items():
        if 'error' in metrics:
            continue

        row = {'model': model_name}
        row.update({
            'mae': metrics.get('mae', float('inf')),
            'rmse': metrics.get('rmse', float('inf')),
            'mape': metrics.get('mape', float('inf')),
            'r2': metrics.get('r2', -float('inf')),
            'directional_accuracy': metrics.get('directional_accuracy', 0),
            'residual_std': metrics.get('residual_std', float('inf')),
            'interval_coverage': metrics.get('interval_coverage', None),
            'interval_avg_width': metrics.get('interval_avg_width', None)
        })
        comparison.append(row)

    df = pd.DataFrame(comparison)

    # Sort by primary metric (ascending for error metrics, descending for R2)
    ascending = primary_metric in ['mae', 'rmse', 'mape', 'residual_std', 'interval_avg_width']
    df = df.sort_values(primary_metric, ascending=ascending).reset_index(drop=True)
    df['rank'] = range(1, len(df) + 1)

    return df


def print_evaluation_report(metrics: Dict, model_name: str = "Model"):
    """Pretty print evaluation report."""
    print(f"\n{'='*60}")
    print(f"EVALUATION REPORT: {model_name}")
    print(f"{'='*60}")

    print(f"\nPoint Prediction Metrics:")
    print(f"  MAE:                    {metrics.get('mae', 0):.4f}")
    print(f"  RMSE:                   {metrics.get('rmse', 0):.4f}")
    print(f"  MAPE:                   {metrics.get('mape', 0):.4f}")
    print(f"  R²:                     {metrics.get('r2', 0):.4f}")
    print(f"  Median AE:              {metrics.get('median_ae', 0):.4f}")
    print(f"  Max Error:              {metrics.get('max_error', 0):.4f}")
    print(f"  Explained Variance:     {metrics.get('explained_variance', 0):.4f}")
    print(f"  Directional Accuracy:   {metrics.get('directional_accuracy', 0):.4f}")

    print(f"\nResidual Analysis:")
    print(f"  Mean:                   {metrics.get('residual_mean', 0):.4f}")
    print(f"  Std:                    {metrics.get('residual_std', 0):.4f}")
    print(f"  Skewness:               {metrics.get('residual_skew', 0):.4f}")
    print(f"  Kurtosis:               {metrics.get('residual_kurtosis', 0):.4f}")
    if metrics.get('residual_normality_p') is not None:
        print(f"  Normality (p-value):    {metrics['residual_normality_p']:.4f} {'✓' if metrics['residuals_normal'] else '✗'}")
    if metrics.get('ljung_box_pvalue') is not None:
        print(f"  Ljung-Box (p-value):    {metrics['ljung_box_pvalue']:.4f} {'✓' if not metrics['residuals_autocorrelated'] else '✗'}")
    if metrics.get('breusch_pagan_pvalue') is not None:
        print(f"  Breusch-Pagan (p-val):  {metrics['breusch_pagan_pvalue']:.4f} {'✓' if not metrics['heteroscedastic'] else '✗'}")

    if 'interval_coverage' in metrics:
        print(f"\nPrediction Interval Metrics:")
        print(f"  Coverage:               {metrics['interval_coverage']:.4f} (target: {metrics['target_coverage']:.2f})")
        print(f"  Avg Width:              {metrics['interval_avg_width']:.4f}")
        print(f"  Median Width:           {metrics['interval_median_width']:.4f}")
        print(f"  Interval Score:         {metrics['interval_score']:.4f}")
        print(f"  Winkler Score:          {metrics['winkler_score']:.4f}")
        print(f"  Under-coverage:         {metrics['under_coverage']:.4f}")
        print(f"  Over-coverage:          {metrics['over_coverage']:.4f}")

    print(f"\nSample Info:")
    print(f"  Valid predictions:      {metrics.get('n_samples', 0)}")
    print(f"  Removed (NaN):          {metrics.get('n_removed', 0)}")


if __name__ == "__main__":
    # Quick test
    np.random.seed(42)
    y_true = np.cumsum(np.random.randn(1000)) + 1000
    y_pred = y_true + np.random.randn(1000) * 5
    lower = y_pred - 10
    upper = y_pred + 10

    metrics = evaluate_regression(y_true, y_pred, lower, upper)
    print_evaluation_report(metrics, "Test Model")
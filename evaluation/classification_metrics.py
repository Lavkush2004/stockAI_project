"""
Classification Evaluation Metrics
Comprehensive metrics for classification model evaluation.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score,
    log_loss, cohen_kappa_score, matthews_corrcoef
)
import logging

logger = logging.getLogger(__name__)


def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray,
                            y_proba: Optional[np.ndarray] = None,
                            class_names: Optional[List[str]] = None) -> Dict:
    """
    Comprehensive classification evaluation.

    Args:
        y_true: True labels (0, 1, 2)
        y_pred: Predicted labels (0, 1, 2)
        y_proba: Predicted probabilities (n_samples, n_classes)
        class_names: Names for classes

    Returns:
        Dict with all metrics
    """
    class_names = class_names or ['HOLD', 'BUY', 'SELL']

    # Basic metrics
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'micro_f1': f1_score(y_true, y_pred, average='micro', zero_division=0),
        'weighted_f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'cohen_kappa': cohen_kappa_score(y_true, y_pred),
        'matthews_corrcoef': matthews_corrcoef(y_true, y_pred)
    }

    # Per-class metrics
    precision = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

    per_class = {}
    for i, name in enumerate(class_names):
        per_class[name] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1': float(f1[i]),
            'support': int(np.sum(y_true == i))
        }
    metrics['per_class'] = per_class

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    metrics['confusion_matrix_normalized'] = (cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]).tolist()

    # Classification report (dict)
    report = classification_report(y_true, y_pred, target_names=class_names,
                                   output_dict=True, zero_division=0)
    metrics['classification_report'] = report

    # Probability-based metrics (if available)
    if y_proba is not None:
        try:
            metrics['log_loss'] = log_loss(y_true, y_proba)
            # ROC AUC for multi-class (one-vs-rest)
            metrics['roc_auc_ovr'] = roc_auc_score(y_true, y_proba, multi_class='ovr')
            metrics['roc_auc_ovo'] = roc_auc_score(y_true, y_proba, multi_class='ovo')
        except Exception as e:
            logger.warning(f"Could not compute probability metrics: {e}")

    # Business metrics
    # Recall for BUY (class 1) and SELL (class 2) - critical for trading
    metrics['recall_buy'] = per_class['BUY']['recall']
    metrics['recall_sell'] = per_class['SELL']['recall']
    metrics['precision_buy'] = per_class['BUY']['precision']
    metrics['precision_sell'] = per_class['SELL']['precision']

    # Harmonic mean of BUY and SELL recall (balanced performance)
    if metrics['recall_buy'] > 0 and metrics['recall_sell'] > 0:
        metrics['harmonic_recall_buy_sell'] = 2 * metrics['recall_buy'] * metrics['recall_sell'] / \
                                              (metrics['recall_buy'] + metrics['recall_sell'])
    else:
        metrics['harmonic_recall_buy_sell'] = 0.0

    return metrics


def compare_models(results: Dict[str, Dict], primary_metric: str = 'macro_f1') -> pd.DataFrame:
    """
    Compare multiple models side by side.

    Args:
        results: Dict of {model_name: metrics_dict}
        primary_metric: Metric to sort by

    Returns:
        DataFrame with comparison
    """
    comparison = []

    for model_name, metrics in results.items():
        row = {'model': model_name}
        row.update({
            'accuracy': metrics.get('accuracy', 0),
            'macro_f1': metrics.get('macro_f1', 0),
            'weighted_f1': metrics.get('weighted_f1', 0),
            'recall_buy': metrics.get('recall_buy', 0),
            'recall_sell': metrics.get('recall_sell', 0),
            'precision_buy': metrics.get('precision_buy', 0),
            'precision_sell': metrics.get('precision_sell', 0),
            'harmonic_recall_buy_sell': metrics.get('harmonic_recall_buy_sell', 0),
            'log_loss': metrics.get('log_loss', None),
            'roc_auc_ovr': metrics.get('roc_auc_ovr', None)
        })
        comparison.append(row)

    df = pd.DataFrame(comparison)
    df = df.sort_values(primary_metric, ascending=False).reset_index(drop=True)
    df['rank'] = range(1, len(df) + 1)

    return df


def print_evaluation_report(metrics: Dict, model_name: str = "Model"):
    """Pretty print evaluation report."""
    print(f"\n{'='*60}")
    print(f"EVALUATION REPORT: {model_name}")
    print(f"{'='*60}")

    print(f"\nOverall Metrics:")
    print(f"  Accuracy:           {metrics.get('accuracy', 0):.4f}")
    print(f"  Macro F1:           {metrics.get('macro_f1', 0):.4f}")
    print(f"  Weighted F1:        {metrics.get('weighted_f1', 0):.4f}")
    print(f"  Cohen's Kappa:      {metrics.get('cohen_kappa', 0):.4f}")
    print(f"  Matthews CorrCoef:  {metrics.get('matthews_corrcoef', 0):.4f}")

    print(f"\nPer-Class Metrics:")
    for cls, vals in metrics.get('per_class', {}).items():
        print(f"  {cls:6s} | Precision: {vals['precision']:.4f} | Recall: {vals['recall']:.4f} | F1: {vals['f1']:.4f} | Support: {vals['support']}")

    print(f"\nCritical Trading Metrics:")
    print(f"  Recall (BUY):       {metrics.get('recall_buy', 0):.4f}")
    print(f"  Recall (SELL):      {metrics.get('recall_sell', 0):.4f}")
    print(f"  Precision (BUY):    {metrics.get('precision_buy', 0):.4f}")
    print(f"  Precision (SELL):   {metrics.get('precision_sell', 0):.4f}")
    print(f"  Harmonic Recall:    {metrics.get('harmonic_recall_buy_sell', 0):.4f}")

    if 'log_loss' in metrics:
        print(f"\nProbability Metrics:")
        print(f"  Log Loss:           {metrics['log_loss']:.4f}")
        print(f"  ROC AUC (OvR):      {metrics.get('roc_auc_ovr', 0):.4f}")
        print(f"  ROC AUC (OvO):      {metrics.get('roc_auc_ovo', 0):.4f}")

    print(f"\nConfusion Matrix:")
    cm = np.array(metrics.get('confusion_matrix', [[0]*3]*3))
    classes = ['HOLD', 'BUY', 'SELL']
    print(f"  Pred->  HOLD  BUY  SELL")
    for i, row in enumerate(cm):
        print(f"  {classes[i]:5s}  " + "  ".join(f"{v:4d}" for v in row))

    print(f"\nNormalized Confusion Matrix:")
    cm_norm = np.array(metrics.get('confusion_matrix_normalized', [[0]*3]*3))
    print(f"  Pred->  HOLD  BUY  SELL")
    for i, row in enumerate(cm_norm):
        print(f"  {classes[i]:5s}  " + "  ".join(f"{v:.2f}" for v in row))


if __name__ == "__main__":
    # Quick test
    np.random.seed(42)
    y_true = np.random.randint(0, 3, 1000)
    y_pred = np.random.randint(0, 3, 1000)
    y_proba = np.random.dirichlet([1, 1, 1], 1000)

    metrics = evaluate_classification(y_true, y_pred, y_proba)
    print_evaluation_report(metrics, "Random Baseline")
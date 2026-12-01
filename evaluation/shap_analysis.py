"""
SHAP Analysis for Classification Models
Generates global and local explanations.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Union
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import logging
from pathlib import Path

from models.base import BaseClassifier

logger = logging.getLogger(__name__)


class SHAPAnalyzer:
    """SHAP analysis for tree-based and other models."""

    def __init__(self, sample_size: int = 500, max_display: int = 20,
                 plot_types: Optional[List[str]] = None):
        self.sample_size = sample_size
        self.max_display = max_display
        self.plot_types = plot_types or ['beeswarm', 'bar', 'dependence']
        self.explainer = None
        self.shap_values = None
        self.feature_names = None

    def fit(self, model: BaseClassifier, X: pd.DataFrame,
            model_type: str = 'tree') -> 'SHAPAnalyzer':
        """
        Fit SHAP explainer.

        Args:
            model: Trained classifier with predict_proba
            X: Background data for explainer
            model_type: 'tree' (XGBoost, CatBoost), 'linear', 'kernel' (KNN, others)
        """
        self.feature_names = X.columns.tolist()

        # Sample background data if too large
        if len(X) > self.sample_size:
            X_sample = X.sample(n=self.sample_size, random_state=42)
        else:
            X_sample = X

        # Create explainer based on model type
        if model_type == 'tree':
            # For XGBoost, CatBoost
            try:
                self.explainer = shap.TreeExplainer(model.model if hasattr(model, 'model') else model)
            except Exception as e:
                logger.warning(f"TreeExplainer failed: {e}, falling back to KernelExplainer")
                model_type = 'kernel'

        if model_type == 'linear':
            self.explainer = shap.LinearExplainer(model.model if hasattr(model, 'model') else model, X_sample)

        if model_type == 'kernel':
            # For KNN and other models
            def predict_fn(x):
                return model.predict_proba(pd.DataFrame(x, columns=self.feature_names))

            self.explainer = shap.KernelExplainer(predict_fn, X_sample)

        # Compute SHAP values
        logger.info(f"Computing SHAP values for {len(X_sample)} samples...")
        self.shap_values = self.explainer.shap_values(X_sample)

        logger.info("SHAP explainer fitted")
        return self

    def get_shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """Get SHAP values for new data."""
        if self.explainer is None:
            raise ValueError("Explainer not fitted yet")

        return self.explainer.shap_values(X)

    def plot_summary(self, output_dir: Path, class_names: Optional[List[str]] = None) -> None:
        """Generate summary plots."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if self.shap_values is None:
            raise ValueError("SHAP values not computed")

        class_names = class_names or ['HOLD', 'BUY', 'SELL']

        # Handle different SHAP value formats
        if isinstance(self.shap_values, list):
            # Multi-class: list of arrays per class
            shap_vals = self.shap_values
        else:
            # Binary or regression: single array
            shap_vals = [self.shap_values]

        # Summary bar plot (mean |SHAP|)
        if 'bar' in self.plot_types:
            plt.figure(figsize=(10, 8))
            if len(shap_vals) > 1:
                # Multi-class: average across classes
                mean_abs_shap = np.mean([np.abs(sv) for sv in shap_vals], axis=0)
                shap.summary_plot(mean_abs_shap, feature_names=self.feature_names,
                                  plot_type='bar', max_display=self.max_display, show=False)
            else:
                shap.summary_plot(shap_vals[0], feature_names=self.feature_names,
                                  plot_type='bar', max_display=self.max_display, show=False)
            plt.tight_layout()
            plt.savefig(output_dir / 'shap_summary_bar.png', dpi=150, bbox_inches='tight')
            plt.close()

        # Beeswarm plot
        if 'beeswarm' in self.plot_types:
            for i, sv in enumerate(shap_vals):
                plt.figure(figsize=(10, 8))
                shap.summary_plot(sv, feature_names=self.feature_names,
                                  plot_type='dot', max_display=self.max_display, show=False)
                plt.title(f'SHAP Beeswarm - {class_names[i] if i < len(class_names) else f"Class {i}"}')
                plt.tight_layout()
                plt.savefig(output_dir / f'shap_beeswarm_class_{i}.png', dpi=150, bbox_inches='tight')
                plt.close()

        # Dependence plots for top features
        if 'dependence' in self.plot_types:
            # Get top features by mean |SHAP|
            if len(shap_vals) > 1:
                mean_abs = np.mean([np.abs(sv) for sv in shap_vals], axis=0)
            else:
                mean_abs = np.abs(shap_vals[0]).mean(axis=0)

            top_indices = np.argsort(mean_abs)[-min(5, self.max_display):]

            for idx in top_indices:
                feat_name = self.feature_names[idx]
                for i, sv in enumerate(shap_vals):
                    plt.figure(figsize=(8, 6))
                    shap.dependence_plot(idx, sv, feature_names=self.feature_names, show=False)
                    plt.title(f'SHAP Dependence - {feat_name} ({class_names[i] if i < len(class_names) else f"Class {i}"})')
                    plt.tight_layout()
                    plt.savefig(output_dir / f'shap_dependence_{feat_name}_class_{i}.png', dpi=150, bbox_inches='tight')
                    plt.close()

        logger.info(f"SHAP plots saved to {output_dir}")

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from SHAP values."""
        if self.shap_values is None:
            raise ValueError("SHAP values not computed")

        if isinstance(self.shap_values, list):
            # Multi-class: average mean |SHAP| across classes
            mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in self.shap_values], axis=0)
        else:
            mean_abs = np.abs(self.shap_values).mean(axis=0)

        importance = pd.DataFrame({
            'feature': self.feature_names,
            'mean_abs_shap': mean_abs
        }).sort_values('mean_abs_shap', ascending=False)

        return importance

    def explain_instance(self, model: BaseClassifier, instance: pd.Series,
                         class_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Explain a single prediction."""
        if self.explainer is None:
            raise ValueError("Explainer not fitted yet")

        X_instance = instance.to_frame().T
        shap_vals = self.explainer.shap_values(X_instance)

        class_names = class_names or ['HOLD', 'BUY', 'SELL']

        explanation = {}
        if isinstance(shap_vals, list):
            for i, sv in enumerate(shap_vals):
                explanation[class_names[i]] = {
                    'shap_values': sv[0].tolist(),
                    'feature_values': X_instance.iloc[0].tolist(),
                    'base_value': self.explainer.expected_value[i] if isinstance(self.explainer.expected_value, list) else self.explainer.expected_value
                }
        else:
            explanation['prediction'] = {
                'shap_values': shap_vals[0].tolist(),
                'feature_values': X_instance.iloc[0].tolist(),
                'base_value': self.explainer.expected_value
            }

        return explanation

    def save(self, path: Path) -> None:
        """Save explainer."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_dict = {
            'explainer': self.explainer,
            'shap_values': self.shap_values,
            'feature_names': self.feature_names,
            'sample_size': self.sample_size,
            'max_display': self.max_display,
            'plot_types': self.plot_types
        }
        joblib.dump(save_dict, path)
        logger.info(f"SHAP analyzer saved to {path}")

    @classmethod
    def load(cls, path: Path) -> 'SHAPAnalyzer':
        """Load explainer."""
        save_dict = joblib.load(path)
        analyzer = cls(
            sample_size=save_dict['sample_size'],
            max_display=save_dict['max_display'],
            plot_types=save_dict['plot_types']
        )
        analyzer.explainer = save_dict['explainer']
        analyzer.shap_values = save_dict['shap_values']
        analyzer.feature_names = save_dict['feature_names']
        return analyzer


def run_shap_analysis(model: BaseClassifier, X: pd.DataFrame,
                      output_dir: Path,
                      model_type: str = 'tree',
                      class_names: Optional[List[str]] = None,
                      sample_size: int = 500) -> SHAPAnalyzer:
    """Run complete SHAP analysis."""
    analyzer = SHAPAnalyzer(sample_size=sample_size)
    analyzer.fit(model, X, model_type=model_type)
    analyzer.plot_summary(output_dir, class_names)

    # Save feature importance
    importance = analyzer.get_feature_importance()
    importance.to_csv(output_dir / 'shap_feature_importance.csv', index=False)

    # Save analyzer
    analyzer.save(output_dir / 'shap_analyzer.joblib')

    return analyzer


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Quick test
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from models.classification.xgboost_clf import XGBoostClassifier

    X, y = make_classification(n_samples=1000, n_features=10, n_classes=3, n_informative=5)
    X = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(10)])
    y = pd.Series(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = XGBoostClassifier()
    clf.fit(X_train, y_train, X_test, y_test)

    analyzer = run_shap_analysis(clf, X_test, Path('/tmp/shap_test'), model_type='tree')
    print(f"Feature importance:\n{analyzer.get_feature_importance()}")
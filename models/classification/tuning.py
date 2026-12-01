"""
Hyperparameter Tuning for Classification Models
Implements RandomizedSearchCV with TimeSeriesSplit for all classifiers.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Callable
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import make_scorer, f1_score, recall_score, precision_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.combine import SMOTEENN, SMOTETomek
import joblib
import logging
import time
from pathlib import Path
import yaml

from models.classification.xgboost_clf import XGBoostClassifier
from models.classification.knn_clf import KNNClassifier
from models.classification.catboost_clf import CatBoostClassifier
from models.base import ModelMetadata

logger = logging.getLogger(__name__)


# Scoring functions for multi-class
# Class order: HOLD=0, BUY=1, SELL=2 (based on classes_ = ['HOLD', 'BUY', 'SELL'])
CLASS_NAMES = ['HOLD', 'BUY', 'SELL']


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average='macro', zero_division=0)


def recall_buy(y_true, y_pred):
    return recall_score(y_true, y_pred, average=None, zero_division=0, labels=CLASS_NAMES)[1]  # BUY


def recall_sell(y_true, y_pred):
    return recall_score(y_true, y_pred, average=None, zero_division=0, labels=CLASS_NAMES)[2]  # SELL


def precision_buy(y_true, y_pred):
    return precision_score(y_true, y_pred, average=None, zero_division=0, labels=CLASS_NAMES)[1]


def precision_sell(y_true, y_pred):
    return precision_score(y_true, y_pred, average=None, zero_division=0, labels=CLASS_NAMES)[2]


CLASSIFICATION_SCORERS = {
    'f1_macro': make_scorer(macro_f1),
    'recall_buy': make_scorer(recall_buy),
    'recall_sell': make_scorer(recall_sell),
    'precision_buy': make_scorer(precision_buy),
    'precision_sell': make_scorer(precision_sell),
    'accuracy': 'accuracy'
}


def get_imbalance_sampler(method: str = 'smote', **kwargs):
    """Get imbalance sampler based on method name."""
    samplers = {
        'smote': SMOTE,
        'adasyn': ADASYN,
        'borderline': BorderlineSMOTE,
        'smoteenn': SMOTEENN,
        'smotetomek': SMOTETomek,
    }

    if method not in samplers:
        raise ValueError(f"Unknown sampler: {method}. Options: {list(samplers.keys())}")

    return samplers[method](**kwargs)


def create_model_pipeline(model_class: Callable, model_config: Dict,
                          imbalance_config: Dict) -> ImbPipeline:
    """Create pipeline with sampler and model."""
    sampler = get_imbalance_sampler(
        imbalance_config.get('method', 'smote'),
        sampling_strategy=imbalance_config.get('sampling_strategy', 'auto'),
        k_neighbors=imbalance_config.get('k_neighbors', 5),
        random_state=imbalance_config.get('random_state', 42)
    )

    model = model_class(model_config)

    pipeline = ImbPipeline([
        ('sampler', sampler),
        ('model', model)
    ])

    return pipeline


class ClassificationTuner:
    """Hyperparameter tuner for classification models."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.cls_config = self.config['classification']
        self.cv_config = self.cls_config['cv']
        self.tuning_config = self.cls_config['tuning']
        self.imbalance_config = self.cls_config['imbalance']
        self.metrics_config = self.cls_config['metrics']

        # CV splitter
        self.cv = TimeSeriesSplit(
            n_splits=self.cv_config['n_splits'],
            gap=self.cv_config.get('gap', 0)
        )

        # Scorers
        self.scorers = {k: CLASSIFICATION_SCORERS[k] for k in self.metrics_config['secondary'] + [self.metrics_config['primary']]
                        if k in CLASSIFICATION_SCORERS}

    def tune(self, model_name: str, X: pd.DataFrame, y: pd.Series,
             model_config: Optional[Dict] = None) -> Tuple[Any, Dict]:
        """
        Tune hyperparameters for a classification model.

        Returns:
            (best_estimator, cv_results)
        """
        # Get model class and param distributions
        model_map = {
            'xgboost': (XGBoostClassifier, XGBoostClassifier.get_param_distributions()),
            'knn': (KNNClassifier, KNNClassifier.get_param_distributions()),
            'catboost': (CatBoostClassifier, CatBoostClassifier.get_param_distributions())
        }

        if model_name not in model_map:
            raise ValueError(f"Unknown model: {model_name}")

        model_class, param_dist = model_map[model_name]

        # Merge default config with provided config
        default_params = model_class.get_default_params()
        if model_config:
            default_params.update(model_config)

        # Create pipeline with sampler
        pipeline = create_model_pipeline(
            model_class, default_params, self.imbalance_config
        )

        # Prefix params for pipeline
        param_dist_prefixed = {f'model__{k}': v for k, v in param_dist.items()}

        # RandomizedSearchCV
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=param_dist_prefixed,
            n_iter=self.tuning_config['n_iter'],
            cv=self.cv,
            scoring=self.scorers,
            refit=self.metrics_config['primary'],
            n_jobs=self.tuning_config['n_jobs'],
            verbose=self.tuning_config['verbose'],
            random_state=self.tuning_config['random_state'],
            return_train_score=True,
            error_score='raise'
        )

        logger.info(f"Starting hyperparameter tuning for {model_name}")
        logger.info(f"CV: {self.cv_config['n_splits']}-fold TimeSeriesSplit")
        logger.info(f"Param combinations: {self.tuning_config['n_iter']}")

        start_time = time.time()
        search.fit(X, y)
        duration = time.time() - start_time

        logger.info(f"Tuning completed in {duration:.1f}s")
        logger.info(f"Best {self.metrics_config['primary']}: {search.best_score_:.4f}")
        logger.info(f"Best params: {search.best_params_}")

        # Extract detailed CV results
        cv_results = self._process_cv_results(search.cv_results_)

        return search.best_estimator_, cv_results

    def _process_cv_results(self, cv_results: Dict) -> Dict:
        """Process and summarize CV results."""
        processed = {
            'best_params': cv_results['params'][cv_results['rank_test_' + self.metrics_config['primary']].argmin()],
            'best_score': cv_results[f'mean_test_{self.metrics_config["primary"]}'].max(),
            'cv_scores': {}
        }

        for scorer_name in self.scorers:
            mean_key = f'mean_test_{scorer_name}'
            std_key = f'std_test_{scorer_name}'
            if mean_key in cv_results:
                processed['cv_scores'][scorer_name] = {
                    'mean': cv_results[mean_key].tolist(),
                    'std': cv_results[std_key].tolist() if std_key in cv_results else [],
                    'best_mean': float(cv_results[mean_key].max()),
                    'best_std': float(cv_results[std_key][cv_results[mean_key].argmax()]) if std_key in cv_results else 0
                }

        return processed

    def evaluate_on_test(self, estimator, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """Evaluate best estimator on test set."""
        from sklearn.metrics import classification_report, confusion_matrix

        y_pred = estimator.predict(X_test)
        y_proba = estimator.predict_proba(X_test) if hasattr(estimator, 'predict_proba') else None

        report = classification_report(y_test, y_pred, target_names=['HOLD', 'BUY', 'SELL'],
                                       output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        metrics = {
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'macro_f1': report['macro avg']['f1-score'],
            'weighted_f1': report['weighted avg']['f1-score'],
            'accuracy': report['accuracy'],
            'recall_buy': report['BUY']['recall'],
            'recall_sell': report['SELL']['recall'],
            'precision_buy': report['BUY']['precision'],
            'precision_sell': report['SELL']['precision']
        }

        if y_proba is not None:
            from sklearn.metrics import log_loss
            metrics['log_loss'] = log_loss(y_test, y_proba)

        return metrics


def tune_all_models(X: pd.DataFrame, y: pd.Series,
                    config_path: str = "config/settings.yaml") -> Dict[str, Any]:
    """Tune all enabled classification models."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    enabled_models = [m['name'] for m in config['classification']['models'] if m['enabled']]

    tuner = ClassificationTuner(config_path)
    results = {}

    for model_name in enabled_models:
        logger.info(f"\n{'='*50}")
        logger.info(f"Tuning {model_name.upper()}")
        logger.info(f"{'='*50}")

        best_estimator, cv_results = tuner.tune(model_name, X, y)
        results[model_name] = {
            'best_estimator': best_estimator,
            'cv_results': cv_results
        }

    return results


def select_best_model(results: Dict[str, Any],
                      config_path: str = "config/settings.yaml") -> Tuple[str, Any, Dict]:
    """
    Select best model based on:
    1. Macro F1 (primary)
    2. Recall BUY (secondary)
    3. Recall SELL (tertiary)
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    primary = config['classification']['metrics']['primary']
    secondary = config['classification']['metrics']['secondary']

    best_model = None
    best_score = -1
    best_estimator = None
    best_details = {}

    for model_name, result in results.items():
        cv_scores = result['cv_results']['cv_scores']

        primary_score = cv_scores.get(primary, {}).get('best_mean', -1)
        recall_buy = cv_scores.get('recall_buy', {}).get('best_mean', -1)
        recall_sell = cv_scores.get('recall_sell', {}).get('best_mean', -1)

        # Composite score for ranking
        composite = (primary_score * 0.6 +
                     recall_buy * 0.2 +
                     recall_sell * 0.2)

        logger.info(f"{model_name}: {primary}={primary_score:.4f}, "
                    f"recall_buy={recall_buy:.4f}, recall_sell={recall_sell:.4f}, "
                    f"composite={composite:.4f}")

        if composite > best_score:
            best_score = composite
            best_model = model_name
            best_estimator = result['best_estimator']
            best_details = {
                'primary_score': primary_score,
                'recall_buy': recall_buy,
                'recall_sell': recall_sell,
                'composite': composite,
                'cv_results': result['cv_results']
            }

    logger.info(f"\nBest model: {best_model} (composite score: {best_score:.4f})")
    return best_model, best_estimator, best_details


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Quick test with dummy data
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=2000, n_features=20, n_classes=3, n_informative=10)
    X = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(20)])
    y = pd.Series(y)

    results = tune_all_models(X, y)
    best_name, best_est, details = select_best_model(results)

    print(f"\nBest model: {best_name}")
    print(f"Details: {details}")
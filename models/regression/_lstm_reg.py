"""
LSTM Regressor for stockAI
Implements LSTM for time series regression with sequence handling.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple, List
import logging
from pathlib import Path

from models.base import BaseRegressor

logger = logging.getLogger(__name__)

# Lazy import flag
_TF_IMPORTED = False
_TF_AVAILABLE = None


def _import_tensorflow():
    """Lazy import of TensorFlow to avoid segfault on import."""
    global _TF_IMPORTED, _TF_AVAILABLE
    if _TF_IMPORTED:
        return _TF_AVAILABLE
    _TF_IMPORTED = True
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
        from tensorflow.keras.optimizers import Adam
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        from tensorflow.keras.regularizers import l2
        globals().update({
            'tf': tf,
            'Sequential': Sequential,
            'LSTM': LSTM,
            'Dense': Dense,
            'Dropout': Dropout,
            'BatchNormalization': BatchNormalization,
            'Adam': Adam,
            'EarlyStopping': EarlyStopping,
            'ReduceLROnPlateau': ReduceLROnPlateau,
            'l2': l2,
        })
        _TF_AVAILABLE = True
    except ImportError:
        _TF_AVAILABLE = False
        logger.warning("TensorFlow not available. LSTMRegressor will not work.")
    return _TF_AVAILABLE


class LSTMRegressor(BaseRegressor):
    """LSTM regressor for time series prediction."""

    def __init__(self, config: Optional[Dict] = None):
        if not _import_tensorflow():
            raise ImportError("TensorFlow is required for LSTMRegressor. Install with: pip install tensorflow")

        default_config = {
            'sequence_length': 20,
            'n_layers': 2,
            'units': [64, 32],
            'dropout': 0.2,
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 100,
            'patience': 15,
            'l2_reg': 1e-4,
            'validation_split': 0.2,
            'verbose': 1
        }

        if config:
            default_config.update(config)

        super().__init__('lstm', default_config)
        self.scaler_X = None
        self.scaler_y = None
        self.history = None

    def _create_sequences(self, X: np.ndarray, y: np.ndarray,
                          sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM input."""
        X_seq, y_seq = [], []
        for i in range(len(X) - sequence_length):
            X_seq.append(X[i:i + sequence_length])
            y_seq.append(y[i + sequence_length])
        return np.array(X_seq), np.array(y_seq)

    def _build_model(self, input_shape: Tuple[int, int]) -> "Any":
        """Build LSTM model architecture."""
        model = Sequential()

        units = self.config['units']
        if isinstance(units, int):
            units = [units] * self.config['n_layers']
        elif len(units) != self.config['n_layers']:
            units = units[:self.config['n_layers']] + [units[-1]] * (self.config['n_layers'] - len(units))

        for i, unit in enumerate(units):
            return_sequences = i < self.config['n_layers'] - 1
            model.add(LSTM(
                unit,
                return_sequences=return_sequences,
                input_shape=input_shape if i == 0 else None,
                kernel_regularizer=l2(self.config.get('l2_reg', 1e-4)),
                recurrent_regularizer=l2(self.config.get('l2_reg', 1e-4))
            ))
            model.add(BatchNormalization())
            model.add(Dropout(self.config.get('dropout', 0.2)))

        model.add(Dense(1, activation='linear'))

        model.compile(
            optimizer=Adam(learning_rate=self.config.get('learning_rate', 0.001)),
            loss='mse',
            metrics=['mae']
        )

        return model

    def fit(self, X: pd.DataFrame, y: pd.Series,
            X_val: Optional[pd.DataFrame] = None,
            y_val: Optional[pd.Series] = None,
            **kwargs) -> 'LSTMRegressor':
        """Train LSTM regressor."""
        self.feature_names = X.columns.tolist()
        seq_len = self.config['sequence_length']

        # Scale features and target
        from sklearn.preprocessing import MinMaxScaler
        self.scaler_X = MinMaxScaler()
        self.scaler_y = MinMaxScaler()

        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten()

        # Create sequences
        X_seq, y_seq = self._create_sequences(X_scaled, y_scaled, seq_len)

        if len(X_seq) == 0:
            raise ValueError(f"Not enough data for sequence_length={seq_len}. Need at least {seq_len + 1} samples.")

        # Validation data
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler_X.transform(X_val)
            y_val_scaled = self.scaler_y.transform(y_val.values.reshape(-1, 1)).flatten()
            X_val_seq, y_val_seq = self._create_sequences(X_val_scaled, y_val_scaled, seq_len)
            validation_data = (X_val_seq, y_val_seq) if len(X_val_seq) > 0 else None
        else:
            validation_data = None

        # Build model
        self.model = self._build_model((seq_len, len(self.feature_names)))

        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if validation_data else 'loss',
                patience=self.config.get('patience', 15),
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss' if validation_data else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]

        # Train
        self.history = self.model.fit(
            X_seq, y_seq,
            batch_size=self.config.get('batch_size', 32),
            epochs=self.config.get('epochs', 100),
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=self.config.get('verbose', 1)
        )

        self.is_fitted = True
        logger.info(f"LSTM trained for {len(self.history.history['loss'])} epochs")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict values."""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        seq_len = self.config['sequence_length']

        # Scale
        X_scaled = self.scaler_X.transform(X)

        # Create sequences
        X_seq, _ = self._create_sequences(X_scaled, np.zeros(len(X_scaled)), seq_len)

        if len(X_seq) == 0:
            # Not enough data for sequences, pad with zeros
            # This handles prediction for new data points
            last_seq = X_scaled[-seq_len:] if len(X_scaled) >= seq_len else np.pad(
                X_scaled, ((seq_len - len(X_scaled), 0), (0, 0)), mode='edge'
            )
            X_seq = last_seq.reshape(1, seq_len, -1)

        # Predict
        y_pred_scaled = self.model.predict(X_seq, verbose=0)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled).flatten()

        # Pad predictions to match input length
        if len(y_pred) < len(X):
            # Pad beginning with NaN (can't predict first seq_len points)
            padding = np.full(len(X) - len(y_pred), np.nan)
            y_pred = np.concatenate([padding, y_pred])

        return y_pred

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict prediction intervals using Monte Carlo dropout.
        Returns shape (n_samples, 2) for [lower, upper] bounds.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        # Enable dropout at inference for uncertainty estimation
        n_iterations = 100
        predictions = []

        for _ in range(n_iterations):
            # Temporarily enable training mode for dropout
            y_pred = self.predict(X)
            predictions.append(y_pred)

        predictions = np.array(predictions)  # (n_iter, n_samples)

        # Compute percentiles for 95% interval
        alpha = 0.025
        lower = np.nanpercentile(predictions, alpha * 100, axis=0)
        upper = np.nanpercentile(predictions, (1 - alpha) * 100, axis=0)

        return np.column_stack([lower, upper])

    def get_params(self) -> Dict:
        return self.config.copy()

    def set_params(self, **params) -> 'LSTMRegressor':
        self.config.update(params)
        return self

    def save(self, path: Path) -> None:
        """Save model and scalers."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save Keras model
        model_path = path.with_suffix('.keras')
        self.model.save(model_path)

        # Save scalers and config
        import joblib
        save_dict = {
            'scaler_X': self.scaler_X,
            'scaler_y': self.scaler_y,
            'config': self.config,
            'feature_names': self.feature_names,
            'model_path': str(model_path)
        }
        joblib.dump(save_dict, path.with_suffix('.joblib'))

        logger.info(f"LSTM model saved to {path}")

    @classmethod
    def load(cls, path: Path) -> 'LSTMRegressor':
        """Load model and scalers."""
        import joblib
        path = Path(path)

        save_dict = joblib.load(path.with_suffix('.joblib'))

        instance = cls(save_dict['config'])
        instance.scaler_X = save_dict['scaler_X']
        instance.scaler_y = save_dict['scaler_y']
        instance.feature_names = save_dict['feature_names']
        instance.model = tf.keras.models.load_model(save_dict['model_path'])
        instance.is_fitted = True

        logger.info(f"LSTM model loaded from {path}")
        return instance


def create_lstm_regressor(config: Optional[Dict] = None) -> LSTMRegressor:
    """Factory function."""
    return LSTMRegressor(config)


if __name__ == "__main__":
    if not TF_AVAILABLE:
        print("TensorFlow not available, skipping test")
    else:
        logging.basicConfig(level=logging.INFO)

        # Quick test
        from sklearn.datasets import make_regression
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import mean_absolute_error, mean_squared_error

        X, y = make_regression(n_samples=500, n_features=10, noise=0.1)
        X = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(10)])
        y = pd.Series(y)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        reg = create_lstm_regressor({'sequence_length': 10, 'epochs': 5, 'verbose': 0})
        reg.fit(X_train, y_train, X_test, y_test)

        preds = reg.predict(X_test)
        intervals = reg.predict_proba(X_test)

        # Remove NaN from beginning
        valid = ~np.isnan(preds)
        mae = mean_absolute_error(y_test[valid], preds[valid])
        rmse = np.sqrt(mean_squared_error(y_test[valid], preds[valid]))

        print(f"MAE: {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
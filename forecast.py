"""
Machine learning forecasting module with LSTM and fallback models.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional, Callable
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings

warnings.filterwarnings("ignore")

# Try to import TensorFlow, fallback gracefully if not available
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam

    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available, using RandomForest fallback model")


class LSTMForecaster:
    """
    LSTM-based soil moisture forecaster.

    Architecture: Simple LSTM with dropout for regularization.
    Input: [soil_moisture, rain_mm, temp_C, humidity] with lookback window
    Output: Multi-step ahead forecasts
    """

    def __init__(
        self,
        lookback: int = 48,
        horizon: int = 12,
        lstm_units: int = 32,
        dropout_rate: float = 0.2,
    ):
        """
        Initialize LSTM forecaster.

        Args:
            lookback: Number of time steps to look back (default 48 = 24h at 30-min intervals)
            horizon: Number of steps to forecast ahead (default 12 = 6h)
            lstm_units: Number of LSTM units
            dropout_rate: Dropout rate for regularization
        """
        self.lookback = lookback
        self.horizon = horizon
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.model = None
        self.scaler = None
        self.feature_columns = ["soil_moisture", "rain_mm", "temp_C", "humidity"]

    def _prepare_data(
        self, df: pd.DataFrame, field_id: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for LSTM training.

        Args:
            df: Input DataFrame with time series data
            field_id: Field to forecast for

        Returns:
            X: Input sequences (samples, timesteps, features)
            y: Target sequences (samples, horizon)
        """
        # Filter data for specific field
        field_data = df[df["field_id"] == field_id].copy().sort_values("timestamp")

        if len(field_data) < self.lookback + self.horizon:
            raise ValueError(
                f"Insufficient data for field {field_id}. Need at least {self.lookback + self.horizon} samples."
            )

        # Extract features and target
        features = field_data[self.feature_columns].values
        target = field_data["soil_moisture"].values

        # Normalize features (simple min-max scaling)
        self.scaler = {
            "feature_min": features.min(axis=0),
            "feature_max": features.max(axis=0),
            "target_min": target.min(),
            "target_max": target.max(),
        }

        features_norm = (features - self.scaler["feature_min"]) / (
            self.scaler["feature_max"] - self.scaler["feature_min"] + 1e-8
        )
        target_norm = (target - self.scaler["target_min"]) / (
            self.scaler["target_max"] - self.scaler["target_min"] + 1e-8
        )

        # Create sequences
        X, y = [], []
        for i in range(len(features_norm) - self.lookback - self.horizon + 1):
            X.append(features_norm[i : i + self.lookback])
            y.append(target_norm[i + self.lookback : i + self.lookback + self.horizon])

        return np.array(X), np.array(y)

    def _build_model(self, input_shape: Tuple[int, int]) -> Sequential:
        """Build LSTM model architecture."""
        model = Sequential(
            [
                LSTM(self.lstm_units, return_sequences=True, input_shape=input_shape),
                Dropout(self.dropout_rate),
                LSTM(self.lstm_units // 2, return_sequences=False),
                Dropout(self.dropout_rate),
                Dense(self.horizon),
            ]
        )

        model.compile(optimizer=Adam(learning_rate=0.001), loss="mse", metrics=["mae"])

        return model

    def fit(
        self,
        df: pd.DataFrame,
        field_id: str,
        epochs: int = 50,
        batch_size: int = 32,
        validation_split: float = 0.2,
    ) -> Dict[str, float]:
        """
        Train LSTM model.

        Args:
            df: Training data
            field_id: Field to train for
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Fraction of data for validation

        Returns:
            Training metrics
        """
        X, y = self._prepare_data(df, field_id)

        if len(X) < 10:  # Need minimum samples for training
            raise ValueError(f"Insufficient training data for field {field_id}")

        # Build and train model
        self.model = self._build_model((self.lookback, len(self.feature_columns)))

        # Train with early stopping
        history = self.model.fit(
            X,
            y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=0,
        )

        # Calculate final metrics
        val_loss = history.history["val_loss"][-1]
        val_mae = history.history["val_mae"][-1]

        return {
            "val_loss": val_loss,
            "val_mae": val_mae,
            "epochs_trained": len(history.history["loss"]),
        }

    def predict(self, df: pd.DataFrame, field_id: str) -> pd.DataFrame:
        """
        Generate forecasts for a field.

        Args:
            df: Input data (should include recent history)
            field_id: Field to forecast for

        Returns:
            DataFrame with forecasts
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")

        # Get recent data for the field
        field_data = df[df["field_id"] == field_id].copy().sort_values("timestamp")

        if len(field_data) < self.lookback:
            raise ValueError(
                f"Insufficient data for forecasting. Need at least {self.lookback} samples."
            )

        # Prepare input sequence
        features = field_data[self.feature_columns].values[-self.lookback :]
        features_norm = (features - self.scaler["feature_min"]) / (
            self.scaler["feature_max"] - self.scaler["feature_min"] + 1e-8
        )

        # Make prediction
        X_pred = features_norm.reshape(1, self.lookback, len(self.feature_columns))
        y_pred_norm = self.model.predict(X_pred, verbose=0)[0]

        # Denormalize predictions
        y_pred = (
            y_pred_norm * (self.scaler["target_max"] - self.scaler["target_min"])
            + self.scaler["target_min"]
        )

        # Create forecast DataFrame
        last_timestamp = field_data["timestamp"].iloc[-1]
        forecast_timestamps = [
            last_timestamp + pd.Timedelta(minutes=30 * i)
            for i in range(1, self.horizon + 1)
        ]

        forecast_df = pd.DataFrame(
            {
                "timestamp": forecast_timestamps,
                "field_id": field_id,
                "soil_moisture_forecast": y_pred,
            }
        )

        return forecast_df


class RandomForestForecaster:
    """
    Random Forest fallback forecaster using lag features.

    Creates lag features from historical data and uses multi-output regression
    for multi-step ahead forecasting.
    """

    def __init__(
        self,
        lookback: int = 48,
        horizon: int = 12,
        n_estimators: int = 100,
        max_depth: int = 10,
    ):
        """
        Initialize Random Forest forecaster.

        Args:
            lookback: Number of lag features to create
            horizon: Number of steps to forecast ahead
            n_estimators: Number of trees in the forest
            max_depth: Maximum depth of trees
        """
        self.lookback = lookback
        self.horizon = horizon
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.model = None
        self.feature_columns = ["soil_moisture", "rain_mm", "temp_C", "humidity"]

    def _create_lag_features(
        self, df: pd.DataFrame, field_id: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create lag features for Random Forest training.

        Args:
            df: Input DataFrame
            field_id: Field to create features for

        Returns:
            X: Feature matrix with lag features
            y: Target matrix for multi-output regression
        """
        field_data = df[df["field_id"] == field_id].copy().sort_values("timestamp")

        if len(field_data) < self.lookback + self.horizon:
            raise ValueError(f"Insufficient data for field {field_id}")

        # Create lag features
        lag_features = []
        for lag in range(1, self.lookback + 1):
            for col in self.feature_columns:
                lag_features.append(field_data[col].shift(lag))

        # Combine all features
        feature_df = pd.concat(
            [field_data[self.feature_columns]] + lag_features, axis=1
        )
        feature_df.columns = self.feature_columns + [
            f"{col}_lag_{lag}"
            for lag in range(1, self.lookback + 1)
            for col in self.feature_columns
        ]

        # Remove rows with NaN (due to lag features)
        feature_df = feature_df.dropna()

        # Create multi-output targets
        target_cols = []
        for h in range(1, self.horizon + 1):
            target_cols.append(field_data["soil_moisture"].shift(-h))

        target_df = pd.concat(target_cols, axis=1)
        target_df.columns = [f"target_h{h}" for h in range(1, self.horizon + 1)]

        # Align features and targets
        aligned_data = pd.concat([feature_df, target_df], axis=1).dropna()

        X = aligned_data.iloc[:, : -self.horizon].values
        y = aligned_data.iloc[:, -self.horizon :].values

        return X, y

    def fit(self, df: pd.DataFrame, field_id: str) -> Dict[str, float]:
        """
        Train Random Forest model.

        Args:
            df: Training data
            field_id: Field to train for

        Returns:
            Training metrics
        """
        X, y = self._create_lag_features(df, field_id)

        if len(X) < 10:
            raise ValueError(f"Insufficient training data for field {field_id}")

        # Train Random Forest with multi-output
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=42,
            n_jobs=-1,
        )

        self.model.fit(X, y)

        # Calculate training metrics
        y_pred = self.model.predict(X)
        mae = mean_absolute_error(y, y_pred)
        mse = mean_squared_error(y, y_pred)

        return {"train_mae": mae, "train_rmse": np.sqrt(mse), "n_features": X.shape[1]}

    def predict(self, df: pd.DataFrame, field_id: str) -> pd.DataFrame:
        """
        Generate forecasts for a field.

        Args:
            df: Input data
            field_id: Field to forecast for

        Returns:
            DataFrame with forecasts
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")

        # Get recent data
        field_data = df[df["field_id"] == field_id].copy().sort_values("timestamp")

        if len(field_data) < self.lookback:
            raise ValueError(
                f"Insufficient data for forecasting. Need at least {self.lookback} samples."
            )

        # Create features for the last available sample
        recent_data = field_data.tail(self.lookback)
        X_pred = []

        for lag in range(1, self.lookback + 1):
            for col in self.feature_columns:
                if len(recent_data) >= lag:
                    X_pred.append(recent_data[col].iloc[-lag])
                else:
                    X_pred.append(0.0)  # Pad with zeros if insufficient history

        X_pred = np.array(X_pred).reshape(1, -1)

        # Make prediction
        y_pred = self.model.predict(X_pred)[0]

        # Create forecast DataFrame
        last_timestamp = field_data["timestamp"].iloc[-1]
        forecast_timestamps = [
            last_timestamp + pd.Timedelta(minutes=30 * i)
            for i in range(1, self.horizon + 1)
        ]

        forecast_df = pd.DataFrame(
            {
                "timestamp": forecast_timestamps,
                "field_id": field_id,
                "soil_moisture_forecast": y_pred,
            }
        )

        return forecast_df


def fit_predict(
    df: pd.DataFrame, field_id: str, horizon_slots: int = 12, use_lstm: bool = None
) -> Tuple[pd.DataFrame, Dict[str, float], str]:
    """
    Unified interface for forecasting with automatic model selection.

    Args:
        df: Input DataFrame with time series data
        field_id: Field to forecast for
        horizon_slots: Number of 30-minute slots to forecast ahead
        use_lstm: Force LSTM usage (if available). If None, auto-select.

    Returns:
        forecast_df: DataFrame with forecasts
        metrics: Dictionary of performance metrics
        model_info: String describing the model used
    """
    # Auto-select model if not specified
    if use_lstm is None:
        use_lstm = TENSORFLOW_AVAILABLE

    # Validate input data
    required_cols = [
        "timestamp",
        "field_id",
        "soil_moisture",
        "rain_mm",
        "temp_C",
        "humidity",
    ]
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"Missing required columns: {required_cols}")

    # Filter data for the field
    field_data = df[df["field_id"] == field_id]
    if len(field_data) < 50:  # Minimum data requirement
        raise ValueError(
            f"Insufficient data for field {field_id}. Need at least 50 samples."
        )

    try:
        if use_lstm and TENSORFLOW_AVAILABLE:
            # Use LSTM
            forecaster = LSTMForecaster(lookback=48, horizon=horizon_slots)
            metrics = forecaster.fit(
                df, field_id, epochs=30
            )  # Reduced epochs for speed
            forecast_df = forecaster.predict(df, field_id)
            model_info = f"LSTM (lookback=48, horizon={horizon_slots})"

        else:
            # Use Random Forest fallback
            forecaster = RandomForestForecaster(lookback=48, horizon=horizon_slots)
            metrics = forecaster.fit(df, field_id)
            forecast_df = forecaster.predict(df, field_id)
            model_info = f"RandomForest (lookback=48, horizon={horizon_slots})"

        # Calculate additional metrics if we have actual values for comparison
        if len(field_data) > horizon_slots:
            # Get actual values for the forecast period
            forecast_start = forecast_df["timestamp"].iloc[0]
            actual_data = field_data[field_data["timestamp"] >= forecast_start].head(
                horizon_slots
            )

            if len(actual_data) == horizon_slots:
                actual_moisture = actual_data["soil_moisture"].values
                predicted_moisture = forecast_df["soil_moisture_forecast"].values

                metrics.update(
                    {
                        "mae": mean_absolute_error(actual_moisture, predicted_moisture),
                        "rmse": np.sqrt(
                            mean_squared_error(actual_moisture, predicted_moisture)
                        ),
                    }
                )

        return forecast_df, metrics, model_info

    except Exception as e:
        raise RuntimeError(f"Forecasting failed for field {field_id}: {str(e)}")


def self_check() -> bool:
    """
    Run self-check tests for the forecasting module.

    Returns:
        True if all tests pass
    """
    print("Running forecasting module self-check...")

    try:
        # Create synthetic test data
        test_data = []
        base_time = pd.Timestamp.now()
        for i in range(100):
            test_data.append(
                {
                    "timestamp": base_time + pd.Timedelta(minutes=30 * i),
                    "field_id": "test_field",
                    "soil_moisture": 0.3
                    + 0.1 * np.sin(i * 0.1)
                    + np.random.normal(0, 0.02),
                    "rain_mm": (
                        np.random.exponential(0.5) if np.random.random() < 0.1 else 0
                    ),
                    "temp_C": 20 + 5 * np.sin(i * 0.05) + np.random.normal(0, 1),
                    "humidity": 60 + 10 * np.sin(i * 0.05) + np.random.normal(0, 5),
                }
            )

        test_df = pd.DataFrame(test_data)

        # Test Random Forest forecaster
        rf_forecaster = RandomForestForecaster(lookback=24, horizon=6)
        metrics = rf_forecaster.fit(test_df, "test_field")
        forecast_df = rf_forecaster.predict(test_df, "test_field")

        # Validate results
        assert len(forecast_df) == 6, f"Expected 6 forecasts, got {len(forecast_df)}"
        assert (
            "soil_moisture_forecast" in forecast_df.columns
        ), "Missing forecast column"
        assert (
            not forecast_df["soil_moisture_forecast"].isna().any()
        ), "NaN values in forecasts"
        assert (
            0 <= forecast_df["soil_moisture_forecast"].min() <= 1
        ), "Forecasts outside [0,1] range"
        assert (
            0 <= forecast_df["soil_moisture_forecast"].max() <= 1
        ), "Forecasts outside [0,1] range"

        print("✓ Random Forest forecaster tests passed")

        # Test unified interface
        forecast_df, metrics, model_info = fit_predict(
            test_df, "test_field", horizon_slots=6
        )
        assert (
            len(forecast_df) == 6
        ), "Unified interface returned wrong number of forecasts"
        assert isinstance(metrics, dict), "Metrics should be a dictionary"
        assert isinstance(model_info, str), "Model info should be a string"

        print("✓ Unified interface tests passed")
        print("✓ All forecasting module tests passed")
        return True

    except Exception as e:
        print(f"✗ Forecasting module self-check failed: {e}")
        return False


if __name__ == "__main__":
    # Run self-check when module is executed directly
    self_check()

"""
Core data types and structures for irrigation scheduling system.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import pandas as pd


@dataclass
class FieldConfig:
    """Configuration for a field's irrigation parameters."""

    field_id: str
    theta_min: float = 0.22  # Minimum soil moisture threshold
    theta_max: float = 0.35  # Maximum soil moisture threshold
    wmax: float = 3.0  # Maximum irrigation per time slot (mm)

    def __post_init__(self):
        """Validate field configuration parameters."""
        if not 0 < self.theta_min < self.theta_max < 1:
            raise ValueError(
                "Invalid moisture thresholds: 0 < theta_min < theta_max < 1"
            )
        if self.wmax <= 0:
            raise ValueError("Maximum irrigation must be positive")


@dataclass
class OptimizationParams:
    """Parameters for MILP optimization."""

    alpha: float = 10.0  # Weight for deficit penalty
    beta: float = 1.0  # Weight for water usage
    q_max: float = 4.0  # Maximum total pump capacity per slot (mm)
    k_irrig: float = 0.015  # Irrigation efficiency (moisture gain per mm water)
    k_evap: float = 0.003  # Evaporation rate per time slot

    def __post_init__(self):
        """Validate optimization parameters."""
        if any(
            param <= 0
            for param in [self.alpha, self.beta, self.q_max, self.k_irrig, self.k_evap]
        ):
            raise ValueError("All optimization parameters must be positive")


@dataclass
class ForecastResult:
    """Results from forecasting model."""

    forecast_df: pd.DataFrame
    metrics: Dict[str, float]
    model_info: str

    def __post_init__(self):
        """Validate forecast results."""
        required_cols = ["timestamp", "field_id", "soil_moisture_forecast"]
        if not all(col in self.forecast_df.columns for col in required_cols):
            raise ValueError(
                f"Forecast DataFrame missing required columns: {required_cols}"
            )


@dataclass
class ScheduleResult:
    """Results from MILP optimization."""

    schedule_df: pd.DataFrame
    objective_value: float
    is_feasible: bool

    def __post_init__(self):
        """Validate schedule results."""
        required_cols = ["timestamp", "field_id", "valve_on", "water_mm"]
        if not all(col in self.schedule_df.columns for col in required_cols):
            raise ValueError(
                f"Schedule DataFrame missing required columns: {required_cols}"
            )


@dataclass
class SimulationResult:
    """Results from simulation comparison."""

    baseline_kpis: Dict[str, float]
    optimized_kpis: Dict[str, float]
    water_savings_pct: float
    deficit_reduction_pct: float

    def __post_init__(self):
        """Validate simulation results."""
        required_kpis = [
            "total_water_mm",
            "deficit_hours_pct",
            "avg_deficit",
            "valve_switches",
        ]
        for kpis in [self.baseline_kpis, self.optimized_kpis]:
            if not all(kpi in kpis for kpi in required_kpis):
                raise ValueError(f"Missing required KPIs: {required_kpis}")


def validate_dataframe(df: pd.DataFrame, required_cols: List[str]) -> bool:
    """
    Validate that DataFrame contains required columns and no NaN values.

    Args:
        df: DataFrame to validate
        required_cols: List of required column names

    Returns:
        True if valid, raises ValueError if invalid
    """
    # Check required columns
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Check for NaN values in required columns
    nan_cols = df[required_cols].columns[df[required_cols].isnull().any()].tolist()
    if nan_cols:
        raise ValueError(f"NaN values found in columns: {nan_cols}")

    return True


def create_sample_data() -> pd.DataFrame:
    """
    Generate synthetic irrigation data for demonstration.

    Returns:
        DataFrame with columns: timestamp, field_id, soil_moisture, rain_mm, temp_C, humidity
    """
    import numpy as np
    import pandas as pd
    from datetime import datetime, timedelta

    # Parameters
    n_days = 14
    n_fields = 2
    field_ids = ["field_5911", "field_4688"]
    time_step_minutes = 30

    # Generate timestamps
    start_time = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    timestamps = [
        start_time + timedelta(minutes=i * time_step_minutes)
        for i in range(n_days * 24 * 2)
    ]  # 30-min intervals

    data = []

    for field_id in field_ids:
        # Field-specific parameters
        base_moisture = 0.25 if field_id == "field_5911" else 0.28
        moisture_drift = 0.0001 if field_id == "field_5911" else 0.00008

        for i, timestamp in enumerate(timestamps):
            # Time-based patterns
            hour = timestamp.hour
            day_of_week = timestamp.weekday()

            # Base moisture with daily drift (decreases during day, increases at night)
            daily_cycle = 0.02 * np.sin(
                2 * np.pi * hour / 24 - np.pi / 2
            )  # Peak at 6 AM
            moisture = base_moisture + daily_cycle - i * moisture_drift

            # Random rain events (more likely in afternoon)
            rain_prob = 0.1 if 12 <= hour <= 18 else 0.05
            rain_mm = (
                np.random.exponential(2.0) if np.random.random() < rain_prob else 0.0
            )

            # Moisture increases with rain
            if rain_mm > 0:
                moisture += 0.02 * rain_mm

            # Temperature and humidity (realistic patterns)
            temp_base = 20 + 10 * np.sin(
                2 * np.pi * hour / 24
            )  # Daily temperature cycle
            temp_C = temp_base + np.random.normal(0, 2)

            humidity_base = 60 - 20 * np.sin(
                2 * np.pi * hour / 24
            )  # Inverse of temperature
            humidity = max(30, min(90, humidity_base + np.random.normal(0, 5)))

            # Clamp moisture to [0, 1]
            moisture = max(0, min(1, moisture))

            data.append(
                {
                    "timestamp": timestamp,
                    "field_id": field_id,
                    "soil_moisture": moisture,
                    "rain_mm": rain_mm,
                    "temp_C": temp_C,
                    "humidity": humidity,
                }
            )

    df = pd.DataFrame(data)
    return df.sort_values(["field_id", "timestamp"]).reset_index(drop=True)

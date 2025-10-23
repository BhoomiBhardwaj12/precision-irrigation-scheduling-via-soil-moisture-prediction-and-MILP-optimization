"""
Simulation module for irrigation scheduling comparison.
Implements baseline rule-based scheduling and moisture dynamics simulation.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from core.types import FieldConfig, OptimizationParams, SimulationResult


class MoistureSimulator:
    """
    Simulates soil moisture dynamics for irrigation scheduling evaluation.
    
    Moisture balance equation:
    s_{t+1} = clip(s_t + k_irrig*w_mm + 0.02*rain_mm - k_evap, 0, 1)
    
    Where:
    - s_t: soil moisture at time t
    - w_mm: irrigation water applied (mm)
    - rain_mm: rainfall (mm)
    - k_irrig: irrigation efficiency
    - k_evap: evaporation rate
    """
    
    def __init__(self, k_irrig: float = 0.015, k_evap: float = 0.003):
        """
        Initialize moisture simulator.
        
        Args:
            k_irrig: Irrigation efficiency (moisture gain per mm water)
            k_evap: Evaporation rate per time slot
        """
        self.k_irrig = k_irrig
        self.k_evap = k_evap
    
    def simulate_moisture(self, initial_moisture: float, 
                         irrigation_schedule: pd.DataFrame,
                         weather_data: pd.DataFrame) -> pd.DataFrame:
        """
        Simulate soil moisture dynamics over time.
        
        Args:
            initial_moisture: Starting moisture level
            irrigation_schedule: DataFrame with irrigation events
            weather_data: DataFrame with weather data (rain_mm)
            
        Returns:
            DataFrame with moisture levels over time
        """
        # Merge irrigation and weather data
        merged_data = pd.merge(
            irrigation_schedule, weather_data, 
            on=['timestamp', 'field_id'], how='left'
        )
        merged_data['rain_mm'] = merged_data['rain_mm'].fillna(0)
        
        # Sort by timestamp
        merged_data = merged_data.sort_values('timestamp').reset_index(drop=True)
        
        # Initialize moisture levels
        moisture_levels = [initial_moisture]
        
        for i in range(1, len(merged_data)):
            prev_moisture = moisture_levels[-1]
            water_applied = merged_data.iloc[i-1]['water_mm'] if 'water_mm' in merged_data.columns else 0
            rainfall = merged_data.iloc[i-1]['rain_mm']
            
            # Moisture balance equation
            new_moisture = (
                prev_moisture + 
                self.k_irrig * water_applied + 
                0.02 * rainfall - 
                self.k_evap
            )
            
            # Clip to [0, 1] range
            new_moisture = max(0, min(1, new_moisture))
            moisture_levels.append(new_moisture)
        
        # Add moisture levels to data
        merged_data['simulated_moisture'] = moisture_levels
        
        return merged_data


class BaselineScheduler:
    """
    Baseline rule-based irrigation scheduler.
    
    Rule: If soil_moisture < θ_min at time t → irrigate fixed amount w_fixed
    at 05:00 and 18:00 (if needed).
    """
    
    def __init__(self, theta_min: float = 0.22, w_fixed: float = 1.5):
        """
        Initialize baseline scheduler.
        
        Args:
            theta_min: Minimum moisture threshold
            w_fixed: Fixed irrigation amount when triggered
        """
        self.theta_min = theta_min
        self.w_fixed = w_fixed
    
    def create_baseline_schedule(self, time_slots: List[pd.Timestamp], 
                                field_id: str, 
                                moisture_forecast: pd.Series) -> pd.DataFrame:
        """
        Create baseline irrigation schedule.
        
        Args:
            time_slots: List of time slots to schedule
            field_id: Field identifier
            moisture_forecast: Forecasted moisture levels
            
        Returns:
            DataFrame with baseline schedule
        """
        schedule_data = []
        
        for i, timestamp in enumerate(time_slots):
            # Get forecasted moisture for this time slot
            if i < len(moisture_forecast):
                forecast_moisture = moisture_forecast.iloc[i]
            else:
                forecast_moisture = moisture_forecast.iloc[-1]  # Use last available
            
            # Check if irrigation is needed
            needs_irrigation = forecast_moisture < self.theta_min
            
            # Only irrigate at specific times (05:00 and 18:00)
            hour = timestamp.hour
            is_irrigation_time = hour in [5, 18]
            
            # Apply irrigation if needed and at right time
            if needs_irrigation and is_irrigation_time:
                valve_on = 1
                water_mm = self.w_fixed
            else:
                valve_on = 0
                water_mm = 0.0
            
            schedule_data.append({
                'timestamp': timestamp,
                'field_id': field_id,
                'valve_on': valve_on,
                'water_mm': water_mm,
                'deficit': max(0, self.theta_min - forecast_moisture)
            })
        
        return pd.DataFrame(schedule_data)


def simulate_and_compare(optimized_schedule: pd.DataFrame,
                         baseline_schedule: pd.DataFrame,
                         weather_data: pd.DataFrame,
                         field_config: FieldConfig,
                         params: OptimizationParams) -> SimulationResult:
    """
    Simulate both baseline and optimized schedules and compare KPIs.
    
    Args:
        optimized_schedule: MILP-optimized schedule
        baseline_schedule: Rule-based baseline schedule
        weather_data: Weather data for simulation
        field_config: Field configuration
        params: Optimization parameters
        
    Returns:
        SimulationResult with KPI comparison
    """
    # Initialize simulator
    simulator = MoistureSimulator(
        k_irrig=params.k_irrig,
        k_evap=params.k_evap
    )
    
    # Simulate optimized schedule
    opt_simulation = simulator.simulate_moisture(
        initial_moisture=0.3,  # Starting moisture
        irrigation_schedule=optimized_schedule,
        weather_data=weather_data
    )
    
    # Simulate baseline schedule
    baseline_simulation = simulator.simulate_moisture(
        initial_moisture=0.3,  # Starting moisture
        irrigation_schedule=baseline_schedule,
        weather_data=weather_data
    )
    
    # Calculate KPIs for optimized schedule
    opt_kpis = calculate_kpis(opt_simulation, field_config)
    
    # Calculate KPIs for baseline schedule
    baseline_kpis = calculate_kpis(baseline_simulation, field_config)
    
    # Calculate improvements
    water_savings_pct = (
        (baseline_kpis['total_water_mm'] - opt_kpis['total_water_mm']) / 
        baseline_kpis['total_water_mm'] * 100
    ) if baseline_kpis['total_water_mm'] > 0 else 0
    
    deficit_reduction_pct = (
        (baseline_kpis['deficit_hours_pct'] - opt_kpis['deficit_hours_pct']) / 
        baseline_kpis['deficit_hours_pct'] * 100
    ) if baseline_kpis['deficit_hours_pct'] > 0 else 0
    
    return SimulationResult(
        baseline_kpis=baseline_kpis,
        optimized_kpis=opt_kpis,
        water_savings_pct=water_savings_pct,
        deficit_reduction_pct=deficit_reduction_pct
    )


def calculate_kpis(simulation_data: pd.DataFrame, 
                   field_config: FieldConfig) -> Dict[str, float]:
    """
    Calculate Key Performance Indicators for a simulation.
    
    Args:
        simulation_data: Simulation results DataFrame
        field_config: Field configuration
        
    Returns:
        Dictionary of KPIs
    """
    if len(simulation_data) == 0:
        return {
            'total_water_mm': 0,
            'deficit_hours_pct': 0,
            'avg_deficit': 0,
            'valve_switches': 0
        }
    
    # Total water used
    total_water = simulation_data['water_mm'].sum()
    
    # Time below minimum threshold
    below_threshold = simulation_data['simulated_moisture'] < field_config.theta_min
    deficit_hours_pct = (below_threshold.sum() / len(simulation_data)) * 100
    
    # Average deficit
    deficits = np.maximum(0, field_config.theta_min - simulation_data['simulated_moisture'])
    avg_deficit = deficits.mean()
    
    # Valve switches (changes in irrigation state)
    valve_changes = simulation_data['valve_on'].diff().abs().sum()
    valve_switches = int(valve_changes) if not pd.isna(valve_changes) else 0
    
    return {
        'total_water_mm': total_water,
        'deficit_hours_pct': deficit_hours_pct,
        'avg_deficit': avg_deficit,
        'valve_switches': valve_switches
    }


def create_baseline_schedule_for_field(forecast_df: pd.DataFrame,
                                     field_id: str,
                                     theta_min: float = 0.22,
                                     w_fixed: float = 1.5) -> pd.DataFrame:
    """
    Create baseline schedule for a specific field using forecast data.
    
    Args:
        forecast_df: Forecast DataFrame with moisture predictions
        field_id: Field identifier
        theta_min: Minimum moisture threshold
        w_fixed: Fixed irrigation amount
        
    Returns:
        DataFrame with baseline schedule
    """
    # Filter forecast for the field
    field_forecast = forecast_df[forecast_df['field_id'] == field_id].copy()
    
    if len(field_forecast) == 0:
        return pd.DataFrame(columns=['timestamp', 'field_id', 'valve_on', 'water_mm', 'deficit'])
    
    # Create baseline scheduler
    baseline_scheduler = BaselineScheduler(theta_min=theta_min, w_fixed=w_fixed)
    
    # Create time slots from forecast
    time_slots = field_forecast['timestamp'].tolist()
    moisture_forecast = field_forecast['soil_moisture_forecast']
    
    # Generate baseline schedule
    baseline_schedule = baseline_scheduler.create_baseline_schedule(
        time_slots, field_id, moisture_forecast
    )
    
    return baseline_schedule


def self_check() -> bool:
    """
    Run self-check tests for the simulation module.
    
    Returns:
        True if all tests pass
    """
    print("Running simulation module self-check...")
    
    try:
        # Create test data
        base_time = pd.Timestamp.now()
        time_slots = [base_time + pd.Timedelta(minutes=30*i) for i in range(12)]
        
        # Test moisture simulator
        simulator = MoistureSimulator(k_irrig=0.015, k_evap=0.003)
        
        # Create test irrigation schedule
        irrigation_schedule = pd.DataFrame({
            'timestamp': time_slots,
            'field_id': 'test_field',
            'water_mm': [1.0 if i % 4 == 0 else 0.0 for i in range(12)]
        })
        
        # Create test weather data
        weather_data = pd.DataFrame({
            'timestamp': time_slots,
            'field_id': 'test_field',
            'rain_mm': [0.5 if i % 6 == 0 else 0.0 for i in range(12)]
        })
        
        # Simulate moisture
        result = simulator.simulate_moisture(
            initial_moisture=0.3,
            irrigation_schedule=irrigation_schedule,
            weather_data=weather_data
        )
        
        # Validate results
        assert len(result) == 12, f"Expected 12 time steps, got {len(result)}"
        assert 'simulated_moisture' in result.columns, "Missing simulated_moisture column"
        assert (result['simulated_moisture'] >= 0).all(), "Moisture should be non-negative"
        assert (result['simulated_moisture'] <= 1).all(), "Moisture should be ≤ 1"
        
        print("✓ Moisture simulator tests passed")
        
        # Test baseline scheduler
        baseline_scheduler = BaselineScheduler(theta_min=0.22, w_fixed=1.5)
        moisture_forecast = pd.Series([0.2, 0.19, 0.18, 0.17, 0.16, 0.15] * 2)
        
        baseline_schedule = baseline_scheduler.create_baseline_schedule(
            time_slots, 'test_field', moisture_forecast
        )
        
        assert len(baseline_schedule) == 12, "Baseline schedule should have 12 entries"
        assert 'valve_on' in baseline_schedule.columns, "Missing valve_on column"
        assert 'water_mm' in baseline_schedule.columns, "Missing water_mm column"
        assert baseline_schedule['valve_on'].isin([0, 1]).all(), "Valve values should be 0 or 1"
        
        print("✓ Baseline scheduler tests passed")
        
        # Test KPI calculation
        field_config = FieldConfig('test_field', theta_min=0.22, theta_max=0.35)
        kpis = calculate_kpis(result, field_config)
        
        required_kpis = ['total_water_mm', 'deficit_hours_pct', 'avg_deficit', 'valve_switches']
        assert all(kpi in kpis for kpi in required_kpis), f"Missing KPIs: {required_kpis}"
        assert all(isinstance(kpis[kpi], (int, float)) for kpi in required_kpis), "KPIs should be numeric"
        
        print("✓ KPI calculation tests passed")
        print("✓ All simulation module tests passed")
        return True
        
    except Exception as e:
        print(f"✗ Simulation module self-check failed: {e}")
        return False


if __name__ == "__main__":
    # Run self-check when module is executed directly
    self_check()

"""
Mixed Integer Linear Programming (MILP) optimization for irrigation scheduling.
Uses PuLP with CBC solver for constraint optimization.
"""

import pulp
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from core.types import FieldConfig, OptimizationParams, ScheduleResult


class IrrigationOptimizer:
    """
    MILP optimizer for irrigation scheduling.

    Formulates irrigation scheduling as a mixed integer linear program:
    - Decision variables: valve on/off (binary), water amount (continuous)
    - Constraints: moisture thresholds, pump capacity, field limits
    - Objective: minimize weighted sum of deficit penalty and water usage
    """

    def __init__(self, fields: List[FieldConfig], params: OptimizationParams):
        """
        Initialize optimizer with field configurations and parameters.

        Args:
            fields: List of field configurations
            params: Optimization parameters
        """
        self.fields = {f.field_id: f for f in fields}
        self.params = params
        self.problem = None
        self.variables = {}

    def _create_variables(self, time_slots: List[pd.Timestamp]) -> None:
        """
        Create decision variables for the optimization problem.

        Args:
            time_slots: List of time slots to optimize over
        """
        # Binary variables for valve on/off: x[f,t] ∈ {0,1}
        self.variables["valve"] = {}
        for field_id in self.fields:
            self.variables["valve"][field_id] = {}
            for t, timestamp in enumerate(time_slots):
                self.variables["valve"][field_id][t] = pulp.LpVariable(
                    f"valve_{field_id}_{t}", cat="Binary"
                )

        # Continuous variables for water amount: w[f,t] ≥ 0
        self.variables["water"] = {}
        for field_id in self.fields:
            self.variables["water"][field_id] = {}
            for t, timestamp in enumerate(time_slots):
                self.variables["water"][field_id][t] = pulp.LpVariable(
                    f"water_{field_id}_{t}", lowBound=0
                )

        # Soft deficit variables: d[f,t] ≥ 0
        self.variables["deficit"] = {}
        for field_id in self.fields:
            self.variables["deficit"][field_id] = {}
            for t, timestamp in enumerate(time_slots):
                self.variables["deficit"][field_id][t] = pulp.LpVariable(
                    f"deficit_{field_id}_{t}", lowBound=0
                )

    def _add_constraints(
        self, time_slots: List[pd.Timestamp], forecasts: Dict[str, pd.DataFrame]
    ) -> None:
        """
        Add constraints to the optimization problem.

        Args:
            time_slots: List of time slots
            forecasts: Dictionary of forecast DataFrames by field_id
        """
        # Constraint 1: Water linking constraint
        # w[f,t] ≤ WMAX[f] * x[f,t] (water only if valve is on)
        for field_id in self.fields:
            field = self.fields[field_id]
            for t in range(len(time_slots)):
                self.problem += (
                    self.variables["water"][field_id][t]
                    <= field.wmax * self.variables["valve"][field_id][t]
                )

        # Constraint 2: Pump capacity constraint
        # Σ w[f,t] ≤ Q_max for each time slot
        for t in range(len(time_slots)):
            total_water = pulp.lpSum(
                [self.variables["water"][field_id][t] for field_id in self.fields]
            )
            self.problem += total_water <= self.params.q_max

        # Constraint 3: Moisture balance and deficit constraints
        for field_id in self.fields:
            field = self.fields[field_id]

            # Get forecast for this field
            if field_id not in forecasts:
                continue

            field_forecast = forecasts[field_id]
            forecast_dict = dict(
                zip(
                    field_forecast["timestamp"],
                    field_forecast["soil_moisture_forecast"],
                )
            )

            for t, timestamp in enumerate(time_slots):
                # Get forecasted moisture for this time slot
                forecast_moisture = forecast_dict.get(
                    timestamp, 0.3
                )  # Default if no forecast

                # Moisture balance: moist_adj[f,t] = forecast[f,t] + k_irrig*w[f,t] - k_evap
                # Deficit constraint: d[f,t] ≥ θ_min[f] - moist_adj[f,t]
                # This becomes: d[f,t] ≥ θ_min[f] - forecast[f,t] - k_irrig*w[f,t] + k_evap

                moisture_after_irrigation = (
                    forecast_moisture
                    + self.params.k_irrig * self.variables["water"][field_id][t]
                    - self.params.k_evap
                )

                self.problem += (
                    self.variables["deficit"][field_id][t]
                    >= field.theta_min - moisture_after_irrigation
                )

        # Constraint 4: Non-negativity (already handled by variable bounds)
        # Constraint 5: Upper bounds on water (handled by linking constraint)

    def _set_objective(self) -> None:
        """
        Set the objective function for the optimization problem.

        Objective: minimize α * Σ(deficit) + β * Σ(water)
        """
        # Sum of all deficits
        total_deficit = pulp.lpSum(
            [
                self.variables["deficit"][field_id][t]
                for field_id in self.fields
                for t in range(len(self.variables["deficit"][field_id]))
            ]
        )

        # Sum of all water usage
        total_water = pulp.lpSum(
            [
                self.variables["water"][field_id][t]
                for field_id in self.fields
                for t in range(len(self.variables["water"][field_id]))
            ]
        )

        # Minimize weighted sum
        self.problem += (
            self.params.alpha * total_deficit + self.params.beta * total_water
        )

    def optimize(
        self,
        time_slots: List[pd.Timestamp],
        forecasts: Dict[str, pd.DataFrame],
        solver_timeout: int = 60,
    ) -> ScheduleResult:
        """
        Solve the irrigation scheduling optimization problem.

        Args:
            time_slots: List of time slots to optimize over
            forecasts: Dictionary of forecast DataFrames by field_id
            solver_timeout: Maximum time for solver (seconds)

        Returns:
            ScheduleResult with optimized schedule
        """
        # Create optimization problem
        self.problem = pulp.LpProblem("Irrigation_Scheduling", pulp.LpMinimize)

        # Create variables
        self._create_variables(time_slots)

        # Add constraints
        self._add_constraints(time_slots, forecasts)

        # Set objective
        self._set_objective()

        # Solve the problem
        try:
            # Use CBC solver with timeout
            solver = pulp.PULP_CBC_CMD(timeLimit=solver_timeout, msg=0)
            status = self.problem.solve(solver)

            if status == pulp.LpStatusOptimal:
                # Extract solution
                schedule_data = []
                for field_id in self.fields:
                    for t, timestamp in enumerate(time_slots):
                        valve_on = int(self.variables["valve"][field_id][t].varValue)
                        water_mm = self.variables["water"][field_id][t].varValue
                        deficit = self.variables["deficit"][field_id][t].varValue

                        schedule_data.append(
                            {
                                "timestamp": timestamp,
                                "field_id": field_id,
                                "valve_on": valve_on,
                                "water_mm": water_mm,
                                "deficit": deficit,
                            }
                        )

                schedule_df = pd.DataFrame(schedule_data)
                objective_value = pulp.value(self.problem.objective)

                return ScheduleResult(
                    schedule_df=schedule_df,
                    objective_value=objective_value,
                    is_feasible=True,
                )

            elif status == pulp.LpStatusInfeasible:
                # Return empty schedule if infeasible
                empty_schedule = pd.DataFrame(
                    columns=["timestamp", "field_id", "valve_on", "water_mm", "deficit"]
                )
                return ScheduleResult(
                    schedule_df=empty_schedule,
                    objective_value=float("inf"),
                    is_feasible=False,
                )

            else:
                # Timeout or other issues
                raise RuntimeError(
                    f"Solver failed with status: {pulp.LpStatus[status]}"
                )

        except Exception as e:
            raise RuntimeError(f"Optimization failed: {str(e)}")

    def get_solution_summary(self) -> Dict[str, float]:
        """
        Get summary statistics of the current solution.

        Returns:
            Dictionary with solution statistics
        """
        if (
            self.problem is None
            or pulp.LpStatus[self.problem.status] != pulp.LpStatusOptimal
        ):
            return {}

        summary = {
            "objective_value": pulp.value(self.problem.objective),
            "total_water": 0,
            "total_deficit": 0,
            "valve_switches": 0,
        }

        # Calculate statistics
        for field_id in self.fields:
            field_water = 0
            field_deficit = 0
            prev_valve = None

            for t in range(len(self.variables["valve"][field_id])):
                valve_on = int(self.variables["valve"][field_id][t].varValue)
                water_mm = self.variables["water"][field_id][t].varValue
                deficit = self.variables["deficit"][field_id][t].varValue

                field_water += water_mm
                field_deficit += deficit

                if prev_valve is not None and prev_valve != valve_on:
                    summary["valve_switches"] += 1
                prev_valve = valve_on

            summary["total_water"] += field_water
            summary["total_deficit"] += field_deficit

        return summary


def create_optimization_schedule(
    forecasts: Dict[str, pd.DataFrame],
    fields: List[FieldConfig],
    params: OptimizationParams,
    horizon_hours: int = 24,
) -> ScheduleResult:
    """
    Create an optimized irrigation schedule using MILP.

    Args:
        forecasts: Dictionary of forecast DataFrames by field_id
        fields: List of field configurations
        params: Optimization parameters
        horizon_hours: Number of hours to optimize over

    Returns:
        ScheduleResult with optimized schedule
    """
    # Generate time slots (30-minute intervals)
    start_time = pd.Timestamp.now()
    time_slots = [
        start_time + pd.Timedelta(minutes=30 * i)
        for i in range(horizon_hours * 2)  # 30-min slots
    ]

    # Create optimizer
    optimizer = IrrigationOptimizer(fields, params)

    # Solve optimization problem
    result = optimizer.optimize(time_slots, forecasts)

    return result


def self_check() -> bool:
    """
    Run self-check tests for the MILP optimization module.

    Returns:
        True if all tests pass
    """
    print("Running MILP optimization module self-check...")

    try:
        # Create test data
        test_fields = [
            FieldConfig("field_1", theta_min=0.22, theta_max=0.35, wmax=3.0),
            FieldConfig("field_2", theta_min=0.20, theta_max=0.33, wmax=2.5),
        ]

        test_params = OptimizationParams(
            alpha=10.0, beta=1.0, q_max=4.0, k_irrig=0.015, k_evap=0.003
        )

        # Create simple test forecasts
        base_time = pd.Timestamp.now()
        test_forecasts = {}

        for field in test_fields:
            timestamps = [base_time + pd.Timedelta(minutes=30 * i) for i in range(12)]
            forecast_df = pd.DataFrame(
                {
                    "timestamp": timestamps,
                    "soil_moisture_forecast": [
                        0.25 + 0.01 * i for i in range(12)
                    ],  # Declining moisture
                }
            )
            test_forecasts[field.field_id] = forecast_df

        # Test optimization
        result = create_optimization_schedule(
            test_forecasts, test_fields, test_params, horizon_hours=6
        )

        # Validate results
        assert isinstance(result, ScheduleResult), "Result should be ScheduleResult"
        assert isinstance(
            result.schedule_df, pd.DataFrame
        ), "Schedule should be DataFrame"
        assert len(result.schedule_df) > 0, "Schedule should not be empty"

        required_cols = ["timestamp", "field_id", "valve_on", "water_mm", "deficit"]
        assert all(
            col in result.schedule_df.columns for col in required_cols
        ), "Missing required columns"

        # Check data types and ranges
        assert (
            result.schedule_df["valve_on"].isin([0, 1]).all()
        ), "Valve values should be 0 or 1"
        assert (
            result.schedule_df["water_mm"] >= 0
        ).all(), "Water amounts should be non-negative"
        assert (
            result.schedule_df["deficit"] >= 0
        ).all(), "Deficits should be non-negative"

        # Check capacity constraint (total water per time slot ≤ q_max)
        for timestamp in result.schedule_df["timestamp"].unique():
            slot_water = result.schedule_df[
                result.schedule_df["timestamp"] == timestamp
            ]["water_mm"].sum()
            assert (
                slot_water <= test_params.q_max + 1e-6
            ), f"Capacity constraint violated: {slot_water} > {test_params.q_max}"

        print("✓ MILP optimization tests passed")
        print("✓ All optimization module tests passed")
        return True

    except Exception as e:
        print(f"✗ MILP optimization module self-check failed: {e}")
        return False


if __name__ == "__main__":
    # Run self-check when module is executed directly
    self_check()

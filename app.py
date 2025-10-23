"""
Streamlit app for irrigation scheduling optimization.
Main application interface with forecasting, optimization, and simulation.
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import our modules
from core.types import FieldConfig, OptimizationParams, create_sample_data
from ml.forecast import fit_predict
from opt.milp import create_optimization_schedule
from sim.simulate import (
    create_baseline_schedule_for_field, 
    simulate_and_compare,
    MoistureSimulator
)
from utils.io import (
    load_csv_data, 
    save_csv_data, 
    ensure_sample_data,
    export_schedule,
    validate_data_quality,
    create_weather_data_for_simulation
)

# Page configuration
st.set_page_config(
    page_title="Irri-Simple: Smart Irrigation Scheduling",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-metric {
        border-left-color: #28a745;
    }
    .warning-metric {
        border-left-color: #ffc107;
    }
    .error-metric {
        border-left-color: #dc3545;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables."""
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'forecast_results' not in st.session_state:
        st.session_state.forecast_results = None
    if 'optimization_results' not in st.session_state:
        st.session_state.optimization_results = None
    if 'simulation_results' not in st.session_state:
        st.session_state.simulation_results = None

def load_data_section():
    """Data loading section in sidebar."""
    st.sidebar.header("📊 Data Loading")
    
    # Data source selection
    data_source = st.sidebar.radio(
        "Choose data source:",
        ["Use sample data", "Upload CSV file"]
    )
    
    if data_source == "Use sample data":
        if st.sidebar.button("Load Sample Data", type="primary"):
            try:
                # Ensure sample data exists
                sample_file = ensure_sample_data()
                df = load_csv_data(sample_file)
                st.session_state.data = df
                st.session_state.data_loaded = True
                st.sidebar.success("Sample data loaded successfully!")
            except Exception as e:
                st.sidebar.error(f"Error loading sample data: {e}")
    
    else:  # Upload CSV
        uploaded_file = st.sidebar.file_uploader(
            "Upload CSV file",
            type=['csv'],
            help="CSV should contain columns: timestamp, field_id, soil_moisture, rain_mm, temp_C, humidity"
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                st.session_state.data = df
                st.session_state.data_loaded = True
                st.sidebar.success("CSV data loaded successfully!")
            except Exception as e:
                st.sidebar.error(f"Error loading CSV: {e}")
    
    return st.session_state.data_loaded

def parameter_controls():
    """Parameter controls in sidebar."""
    st.sidebar.header("⚙️ Parameters")
    
    # Field selection
    if st.session_state.data_loaded:
        available_fields = st.session_state.data['field_id'].unique()
        selected_field = st.sidebar.selectbox(
            "Select Field:",
            available_fields,
            help="Choose which field to optimize"
        )
    else:
        selected_field = "field_5911"
    
    # Forecasting parameters
    st.sidebar.subheader("🔮 Forecasting")
    horizon_hours = st.sidebar.slider(
        "Forecast Horizon (hours):",
        min_value=6,
        max_value=48,
        value=24,
        step=6,
        help="How far ahead to forecast"
    )
    
    # MILP parameters
    st.sidebar.subheader("🎯 Optimization")
    theta_min = st.sidebar.slider(
        "θ_min (minimum moisture):",
        min_value=0.15,
        max_value=0.30,
        value=0.22,
        step=0.01,
        help="Minimum soil moisture threshold"
    )
    theta_max = st.sidebar.slider(
        "θ_max (maximum moisture):",
        min_value=0.30,
        max_value=0.50,
        value=0.35,
        step=0.01,
        help="Maximum soil moisture threshold"
    )
    q_max = st.sidebar.slider(
        "Q_max (pump capacity, mm):",
        min_value=1.0,
        max_value=10.0,
        value=4.0,
        step=0.5,
        help="Maximum total irrigation per time slot"
    )
    alpha = st.sidebar.slider(
        "α (deficit penalty):",
        min_value=1.0,
        max_value=50.0,
        value=10.0,
        step=1.0,
        help="Weight for moisture deficit penalty"
    )
    beta = st.sidebar.slider(
        "β (water cost):",
        min_value=0.1,
        max_value=10.0,
        value=1.0,
        step=0.1,
        help="Weight for water usage cost"
    )
    wmax = st.sidebar.slider(
        "W_max (max irrigation per field, mm):",
        min_value=1.0,
        max_value=5.0,
        value=3.0,
        step=0.1,
        help="Maximum irrigation per field per time slot"
    )
    
    # Baseline parameters
    st.sidebar.subheader("📋 Baseline")
    w_fixed = st.sidebar.slider(
        "Fixed irrigation amount (mm):",
        min_value=0.5,
        max_value=3.0,
        value=1.5,
        step=0.1,
        help="Fixed amount when baseline rule triggers"
    )
    
    return {
        'selected_field': selected_field,
        'horizon_hours': horizon_hours,
        'theta_min': theta_min,
        'theta_max': theta_max,
        'q_max': q_max,
        'alpha': alpha,
        'beta': beta,
        'wmax': wmax,
        'w_fixed': w_fixed
    }

def display_metrics(metrics_dict, title="Metrics"):
    """Display metrics in a nice format."""
    st.subheader(title)
    
    cols = st.columns(len(metrics_dict))
    for i, (key, value) in enumerate(metrics_dict.items()):
        with cols[i]:
            if isinstance(value, float):
                st.metric(key.replace('_', ' ').title(), f"{value:.3f}")
            else:
                st.metric(key.replace('_', ' ').title(), value)

def plot_forecast_results(forecast_df, actual_data, field_id):
    """Plot forecast results with actual data."""
    fig = go.Figure()
    
    # Plot actual data (last 2 days)
    if actual_data is not None:
        recent_actual = actual_data.tail(48)  # Last 2 days
        fig.add_trace(go.Scatter(
            x=recent_actual['timestamp'],
            y=recent_actual['soil_moisture'],
            mode='lines',
            name='Actual Moisture',
            line=dict(color='blue', width=2)
        ))
    
    # Plot forecast
    fig.add_trace(go.Scatter(
        x=forecast_df['timestamp'],
        y=forecast_df['soil_moisture_forecast'],
        mode='lines+markers',
        name='Forecast',
        line=dict(color='red', width=2, dash='dash'),
        marker=dict(size=6)
    ))
    
    fig.update_layout(
        title=f"Soil Moisture Forecast - {field_id}",
        xaxis_title="Time",
        yaxis_title="Soil Moisture",
        hovermode='x unified',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)

def main():
    """Main application function."""
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">💧 Irri-Simple: Smart Irrigation Scheduling</h1>', unsafe_allow_html=True)
    
    # Sidebar
    data_loaded = load_data_section()
    if data_loaded:
        params = parameter_controls()
    else:
        st.warning("Please load data first to continue.")
        return
    
    # Main content area
    if data_loaded:
        # Data overview
        st.header("📈 Data Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Records", len(st.session_state.data))
        with col2:
            st.metric("Fields", st.session_state.data['field_id'].nunique())
        with col3:
            st.metric("Date Range", f"{(st.session_state.data['timestamp'].max() - st.session_state.data['timestamp'].min()).days} days")
        with col4:
            st.metric("Time Resolution", "30 min")
        
        # Data quality report
        with st.expander("📊 Data Quality Report"):
            quality_report = validate_data_quality(st.session_state.data)
            st.json(quality_report)
        
        # Action buttons
        st.header("🚀 Actions")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if st.button("🔮 Train & Forecast", type="primary"):
                with st.spinner("Training model and generating forecast..."):
                    try:
                        forecast_df, metrics, model_info = fit_predict(
                            st.session_state.data,
                            params['selected_field'],
                            params['horizon_hours'] * 2  # Convert to 30-min slots
                        )
                        st.session_state.forecast_results = {
                            'forecast_df': forecast_df,
                            'metrics': metrics,
                            'model_info': model_info
                        }
                        st.success("Forecast completed successfully!")
                    except Exception as e:
                        st.error(f"Forecasting failed: {e}")
        
        with col2:
            if st.button("🎯 Optimize Schedule"):
                if st.session_state.forecast_results is None:
                    st.warning("Please run forecasting first!")
                else:
                    with st.spinner("Optimizing irrigation schedule..."):
                        try:
                            # Create field configuration
                            field_config = FieldConfig(
                                field_id=params['selected_field'],
                                theta_min=params['theta_min'],
                                theta_max=params['theta_max'],
                                wmax=params['wmax']
                            )
                            
                            # Create optimization parameters
                            opt_params = OptimizationParams(
                                alpha=params['alpha'],
                                beta=params['beta'],
                                q_max=params['q_max']
                            )
                            
                            # Create forecasts dictionary
                            forecasts = {
                                params['selected_field']: st.session_state.forecast_results['forecast_df']
                            }
                            
                            # Run optimization
                            result = create_optimization_schedule(
                                forecasts, [field_config], opt_params, params['horizon_hours']
                            )
                            
                            st.session_state.optimization_results = result
                            st.success("Optimization completed successfully!")
                        except Exception as e:
                            st.error(f"Optimization failed: {e}")
        
        with col3:
            if st.button("📊 Simulate & Compare"):
                if st.session_state.optimization_results is None:
                    st.warning("Please run optimization first!")
                else:
                    with st.spinner("Running simulation comparison..."):
                        try:
                            # Create baseline schedule
                            baseline_schedule = create_baseline_schedule_for_field(
                                st.session_state.forecast_results['forecast_df'],
                                params['selected_field'],
                                params['theta_min'],
                                params['w_fixed']
                            )
                            
                            # Create weather data for simulation
                            weather_data = create_weather_data_for_simulation(
                                st.session_state.optimization_results.schedule_df
                            )
                            
                            # Create field configuration
                            field_config = FieldConfig(
                                field_id=params['selected_field'],
                                theta_min=params['theta_min'],
                                theta_max=params['theta_max']
                            )
                            
                            # Create optimization parameters
                            opt_params = OptimizationParams()
                            
                            # Run simulation comparison
                            sim_result = simulate_and_compare(
                                st.session_state.optimization_results.schedule_df,
                                baseline_schedule,
                                weather_data,
                                field_config,
                                opt_params
                            )
                            
                            st.session_state.simulation_results = sim_result
                            st.success("Simulation completed successfully!")
                        except Exception as e:
                            st.error(f"Simulation failed: {e}")
        
        with col4:
            if st.button("💾 Download Schedule"):
                if st.session_state.optimization_results is None:
                    st.warning("Please run optimization first!")
                else:
                    csv_data = export_schedule(
                        st.session_state.optimization_results.schedule_df,
                        "csv",
                        include_metadata=True
                    )
                    st.download_button(
                        label="Download CSV",
                        data=csv_data,
                        file_name=f"irrigation_schedule_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
        
        # Results display
        if st.session_state.forecast_results is not None:
            st.header("🔮 Forecasting Results")
            
            # Metrics
            display_metrics(st.session_state.forecast_results['metrics'], "Forecast Metrics")
            st.info(f"Model used: {st.session_state.forecast_results['model_info']}")
            
            # Plot
            plot_forecast_results(
                st.session_state.forecast_results['forecast_df'],
                st.session_state.data[st.session_state.data['field_id'] == params['selected_field']],
                params['selected_field']
            )
        
        if st.session_state.optimization_results is not None:
            st.header("🎯 Optimization Results")
            
            # Optimization metrics
            opt_metrics = {
                'Objective Value': st.session_state.optimization_results.objective_value,
                'Feasible': st.session_state.optimization_results.is_feasible,
                'Total Time Slots': len(st.session_state.optimization_results.schedule_df),
                'Irrigation Events': st.session_state.optimization_results.schedule_df['valve_on'].sum()
            }
            display_metrics(opt_metrics, "Optimization Metrics")
            
            # Schedule table
            st.subheader("📅 Optimized Schedule (First 50 rows)")
            schedule_display = st.session_state.optimization_results.schedule_df.head(50)
            st.dataframe(schedule_display, use_container_width=True)
        
        if st.session_state.simulation_results is not None:
            st.header("📊 Simulation Comparison")
            
            # KPI comparison
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📋 Baseline KPIs")
                display_metrics(st.session_state.simulation_results.baseline_kpis)
            
            with col2:
                st.subheader("🎯 Optimized KPIs")
                display_metrics(st.session_state.simulation_results.optimized_kpis)
            
            # Improvement metrics
            st.subheader("📈 Improvements")
            improvement_metrics = {
                'Water Savings (%)': f"{st.session_state.simulation_results.water_savings_pct:.1f}%",
                'Deficit Reduction (%)': f"{st.session_state.simulation_results.deficit_reduction_pct:.1f}%"
            }
            display_metrics(improvement_metrics)
            
            # Improvement visualization
            if st.session_state.simulation_results.water_savings_pct > 0:
                st.success(f"✅ Optimized schedule saves {st.session_state.simulation_results.water_savings_pct:.1f}% water!")
            else:
                st.warning("⚠️ Baseline uses less water than optimized schedule.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "**Irri-Simple** - Smart Irrigation Scheduling with ML and MILP | "
        "Built with Streamlit, PuLP, and Scikit-learn"
    )

if __name__ == "__main__":
    main()

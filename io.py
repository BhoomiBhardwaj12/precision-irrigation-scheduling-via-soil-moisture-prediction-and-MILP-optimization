"""
Input/Output utilities for data loading, saving, and export.
"""
import pandas as pd
import os
from typing import Optional, Dict, Any
from core.types import create_sample_data


def load_csv_data(file_path: str) -> pd.DataFrame:
    """
    Load irrigation data from CSV file.
    
    Args:
        file_path: Path to CSV file
        
    Returns:
        DataFrame with irrigation data
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If required columns are missing
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        raise ValueError(f"Error reading CSV file: {e}")
    
    # Validate required columns
    required_cols = ['timestamp', 'field_id', 'soil_moisture', 'rain_mm', 'temp_C', 'humidity']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Validate data ranges
    if not (0 <= df['soil_moisture'].min() <= df['soil_moisture'].max() <= 1):
        raise ValueError("Soil moisture must be between 0 and 1")
    
    if (df['rain_mm'] < 0).any():
        raise ValueError("Rainfall cannot be negative")
    
    return df


def save_csv_data(df: pd.DataFrame, file_path: str) -> None:
    """
    Save DataFrame to CSV file.
    
    Args:
        df: DataFrame to save
        file_path: Output file path
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # Save to CSV
    df.to_csv(file_path, index=False)


def ensure_sample_data(data_dir: str = "data") -> str:
    """
    Ensure sample data exists, create if necessary.
    
    Args:
        data_dir: Directory to store sample data
        
    Returns:
        Path to sample data file
    """
    sample_file = os.path.join(data_dir, "sample.csv")
    
    if not os.path.exists(sample_file):
        print("Creating sample data...")
        
        # Create data directory
        os.makedirs(data_dir, exist_ok=True)
        
        # Generate sample data
        sample_data = create_sample_data()
        
        # Save sample data
        save_csv_data(sample_data, sample_file)
        print(f"Sample data created at: {sample_file}")
    
    return sample_file


def export_schedule(schedule_df: pd.DataFrame, 
                   export_format: str = "csv",
                   include_metadata: bool = True) -> str:
    """
    Export irrigation schedule in specified format.
    
    Args:
        schedule_df: Schedule DataFrame to export
        export_format: Export format ("csv" or "json")
        include_metadata: Whether to include metadata
        
    Returns:
        Exported data as string
    """
    if export_format == "csv":
        # Add metadata as comments if requested
        if include_metadata:
            metadata = [
                "# Irrigation Schedule Export",
                f"# Generated: {pd.Timestamp.now()}",
                f"# Total records: {len(schedule_df)}",
                f"# Fields: {schedule_df['field_id'].nunique()}",
                f"# Time range: {schedule_df['timestamp'].min()} to {schedule_df['timestamp'].max()}",
                ""
            ]
            csv_content = "\n".join(metadata) + schedule_df.to_csv(index=False)
        else:
            csv_content = schedule_df.to_csv(index=False)
        
        return csv_content
    
    elif export_format == "json":
        # Convert to JSON with proper datetime formatting
        json_df = schedule_df.copy()
        json_df['timestamp'] = json_df['timestamp'].dt.isoformat()
        return json_df.to_json(orient='records', indent=2)
    
    else:
        raise ValueError(f"Unsupported export format: {export_format}")


def validate_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate data quality and return summary statistics.
    
    Args:
        df: DataFrame to validate
        
    Returns:
        Dictionary with quality metrics
    """
    quality_report = {
        'total_records': len(df),
        'date_range': {
            'start': df['timestamp'].min(),
            'end': df['timestamp'].max(),
            'duration_days': (df['timestamp'].max() - df['timestamp'].min()).days
        },
        'fields': {
            'count': df['field_id'].nunique(),
            'ids': df['field_id'].unique().tolist()
        },
        'missing_values': df.isnull().sum().to_dict(),
        'data_ranges': {
            'soil_moisture': {
                'min': df['soil_moisture'].min(),
                'max': df['soil_moisture'].max(),
                'mean': df['soil_moisture'].mean()
            },
            'rain_mm': {
                'min': df['rain_mm'].min(),
                'max': df['rain_moisture'].max(),
                'mean': df['rain_mm'].mean()
            },
            'temp_C': {
                'min': df['temp_C'].min(),
                'max': df['temp_C'].max(),
                'mean': df['temp_C'].mean()
            },
            'humidity': {
                'min': df['humidity'].min(),
                'max': df['humidity'].max(),
                'mean': df['humidity'].mean()
            }
        },
        'quality_issues': []
    }
    
    # Check for quality issues
    if df['soil_moisture'].min() < 0 or df['soil_moisture'].max() > 1:
        quality_report['quality_issues'].append("Soil moisture outside [0,1] range")
    
    if (df['rain_mm'] < 0).any():
        quality_report['quality_issues'].append("Negative rainfall values")
    
    if df['temp_C'].min() < -50 or df['temp_C'].max() > 60:
        quality_report['quality_issues'].append("Temperature values outside reasonable range")
    
    if df['humidity'].min() < 0 or df['humidity'].max() > 100:
        quality_report['quality_issues'].append("Humidity outside [0,100] range")
    
    # Check for duplicate timestamps per field
    duplicates = df.groupby(['field_id', 'timestamp']).size()
    if (duplicates > 1).any():
        quality_report['quality_issues'].append("Duplicate timestamps found for some fields")
    
    return quality_report


def create_weather_data_for_simulation(schedule_df: pd.DataFrame, 
                                      base_rain_rate: float = 0.1) -> pd.DataFrame:
    """
    Create weather data for simulation based on schedule timestamps.
    
    Args:
        schedule_df: Schedule DataFrame with timestamps
        base_rain_rate: Base probability of rain per time slot
        
    Returns:
        DataFrame with weather data
    """
    import numpy as np
    
    weather_data = []
    
    for field_id in schedule_df['field_id'].unique():
        field_schedule = schedule_df[schedule_df['field_id'] == field_id]
        
        for _, row in field_schedule.iterrows():
            # Generate random rain events
            rain_prob = base_rain_rate
            rain_mm = np.random.exponential(1.0) if np.random.random() < rain_prob else 0.0
            
            weather_data.append({
                'timestamp': row['timestamp'],
                'field_id': field_id,
                'rain_mm': rain_mm
            })
    
    return pd.DataFrame(weather_data)


def self_check() -> bool:
    """
    Run self-check tests for the I/O utilities module.
    
    Returns:
        True if all tests pass
    """
    print("Running I/O utilities module self-check...")
    
    try:
        # Test sample data generation
        sample_data = create_sample_data()
        assert len(sample_data) > 0, "Sample data should not be empty"
        assert 'timestamp' in sample_data.columns, "Missing timestamp column"
        assert 'field_id' in sample_data.columns, "Missing field_id column"
        
        print("✓ Sample data generation tests passed")
        
        # Test data quality validation
        quality_report = validate_data_quality(sample_data)
        assert 'total_records' in quality_report, "Missing total_records in quality report"
        assert 'fields' in quality_report, "Missing fields info in quality report"
        assert 'data_ranges' in quality_report, "Missing data_ranges in quality report"
        
        print("✓ Data quality validation tests passed")
        
        # Test schedule export
        test_schedule = pd.DataFrame({
            'timestamp': [pd.Timestamp.now() + pd.Timedelta(minutes=30*i) for i in range(3)],
            'field_id': ['field_1'] * 3,
            'valve_on': [1, 0, 1],
            'water_mm': [1.5, 0.0, 1.5]
        })
        
        csv_export = export_schedule(test_schedule, "csv", include_metadata=True)
        assert "Irrigation Schedule Export" in csv_export, "Metadata should be included in CSV export"
        assert "field_id" in csv_export, "CSV export should contain data"
        
        json_export = export_schedule(test_schedule, "json")
        assert "field_id" in json_export, "JSON export should contain data"
        
        print("✓ Schedule export tests passed")
        print("✓ All I/O utilities module tests passed")
        return True
        
    except Exception as e:
        print(f"✗ I/O utilities module self-check failed: {e}")
        return False


if __name__ == "__main__":
    # Run self-check when module is executed directly
    self_check()

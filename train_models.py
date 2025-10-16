"""
Train Isolation Forest models for different anomaly detection types:
1. Threshold Breach (record count anomalies)
2. Out-of-Range Values (sensor value anomalies)
3. Null/Missing Value Spikes (data quality anomalies)

Each model is trained and saved separately for production use.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os
from datetime import datetime

# Create models directory if it doesn't exist
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

print("="*80)
print("TRAINING ISOLATION FOREST MODELS FOR ANOMALY DETECTION")
print("="*80)

# ============================================================================
# 1. THRESHOLD BREACH MODEL (Record Count Anomalies)
# ============================================================================
print("\n[1/3] Training Threshold Breach Model...")
print("-"*80)

# Load data
threshold_df = pd.read_csv("data/1-Month_Threshold_Breach_Data.csv", parse_dates=["date"])
print(f"✓ Loaded {len(threshold_df)} records")
print(f"✓ Anomaly distribution: {threshold_df['is_anomaly'].value_counts().to_dict()}")

# Select features for threshold breach detection
threshold_features = [
    'record_count',
    'delta_count',
    'rolling_mean_7d',
    'rolling_std_7d',
    'breach_score'
]

X_threshold = threshold_df[threshold_features].copy()

# Handle any missing values
X_threshold = X_threshold.fillna(X_threshold.mean())

# Standardize features
scaler_threshold = StandardScaler()
X_threshold_scaled = scaler_threshold.fit_transform(X_threshold)

# Train Isolation Forest
# Contamination = proportion of anomalies in dataset
contamination_rate = threshold_df['is_anomaly'].mean()
if contamination_rate == 0:
    contamination_rate = 0.5  

model_threshold = IsolationForest(
    contamination=max(0.01, contamination_rate),
    random_state=42,
    n_estimators=100
)
model_threshold.fit(X_threshold_scaled)

# Save model and scaler
joblib.dump(model_threshold, "models/threshold_breach_model.pkl")
joblib.dump(scaler_threshold, "models/threshold_breach_scaler.pkl")
print(f"✓ Model saved to models/threshold_breach_model.pkl")
print(f"✓ Contamination rate: {contamination_rate:.4f}")

# ============================================================================
# 2. OUT-OF-RANGE VALUES MODEL (Sensor Anomalies)
# ============================================================================
print("\n[2/3] Training Out-of-Range Values Model...")
print("-"*80)

# Load data
outofrange_df = pd.read_csv("data/1-Month_Out-of-Range_Values_Data.csv", parse_dates=["date"])
print(f"✓ Loaded {len(outofrange_df)} records")
print(f"✓ Anomaly distribution: {outofrange_df['is_anomaly'].value_counts().to_dict()}")

# Select features for out-of-range detection
outofrange_features = [
    'min_value',
    'max_value',
    'mean_value',
    'std_value',
    'out_of_range_ratio',
    'zscore_max',
    'zscore_min'
]

X_outofrange = outofrange_df[outofrange_features].copy()

# Handle any missing values
X_outofrange = X_outofrange.fillna(X_outofrange.mean())

# Standardize features
scaler_outofrange = StandardScaler()
X_outofrange_scaled = scaler_outofrange.fit_transform(X_outofrange)

# Train Isolation Forest
contamination_rate = outofrange_df['is_anomaly'].mean()
if contamination_rate == 0:
    contamination_rate = 0.1

model_outofrange = IsolationForest(
    contamination=max(0.01, contamination_rate),
    random_state=42,
    n_estimators=100
)
model_outofrange.fit(X_outofrange_scaled)

# Save model and scaler
joblib.dump(model_outofrange, "models/outofrange_values_model.pkl")
joblib.dump(scaler_outofrange, "models/outofrange_values_scaler.pkl")
print(f"✓ Model saved to models/outofrange_values_model.pkl")
print(f"✓ Contamination rate: {contamination_rate:.4f}")

# ============================================================================
# 3. NULL VALUES SPIKE MODEL (Data Quality Anomalies)
# ============================================================================
print("\n[3/3] Training Null Values Spike Model...")
print("-"*80)

# Load data
null_df = pd.read_csv("data/1-Month_Null_Missing_Spike_Data.csv", parse_dates=["date"])
print(f"✓ Loaded {len(null_df)} records")
print(f"✓ Anomaly distribution: {null_df['is_anomaly'].value_counts().to_dict()}")

# Select features for null spike detection
null_features = [
    'null_rate_customer_id',
    'null_rate_transaction_date',
    'null_rate_total_amount',
    'avg_null_rate',
    'delta_null_rate'
]

X_null = null_df[null_features].copy()

# Handle any missing values
X_null = X_null.fillna(0)

# Standardize features
scaler_null = StandardScaler()
X_null_scaled = scaler_null.fit_transform(X_null)

# Train Isolation Forest
contamination_rate = null_df['is_anomaly'].mean()
if contamination_rate == 0:
    contamination_rate = 0.1

model_null = IsolationForest(
    contamination=max(0.01, contamination_rate),
    random_state=42,
    n_estimators=100
)
model_null.fit(X_null_scaled)

# Save model and scaler
joblib.dump(model_null, "models/null_spike_model.pkl")
joblib.dump(scaler_null, "models/null_spike_scaler.pkl")
print(f"✓ Model saved to models/null_spike_model.pkl")
print(f"✓ Contamination rate: {contamination_rate:.4f}")

# ============================================================================
# SAVE FEATURE NAMES FOR PRODUCTION
# ============================================================================
print("\n[METADATA] Saving model metadata...")
print("-"*80)

metadata = {
    'threshold_breach': {
        'features': threshold_features,
        'model_path': 'models/threshold_breach_model.pkl',
        'scaler_path': 'models/threshold_breach_scaler.pkl',
        'contamination': float(model_threshold.contamination),
        'trained_date': datetime.now().isoformat()
    },
    'outofrange_values': {
        'features': outofrange_features,
        'model_path': 'models/outofrange_values_model.pkl',
        'scaler_path': 'models/outofrange_values_scaler.pkl',
        'contamination': float(model_outofrange.contamination),
        'trained_date': datetime.now().isoformat()
    },
    'null_spike': {
        'features': null_features,
        'model_path': 'models/null_spike_model.pkl',
        'scaler_path': 'models/null_spike_scaler.pkl',
        'contamination': float(model_null.contamination),
        'trained_date': datetime.now().isoformat()
    }
}

joblib.dump(metadata, "models/model_metadata.pkl")
print("✓ Model metadata saved to models/model_metadata.pkl")

print("\n" + "="*80)
print("✅ ALL MODELS TRAINED SUCCESSFULLY")
print("="*80)
print("\nSaved models:")
print("  1. models/threshold_breach_model.pkl")
print("  2. models/outofrange_values_model.pkl")
print("  3. models/null_spike_model.pkl")
print("\nNext step: Run evaluate_models.py to assess performance")


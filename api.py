"""
Production-ready FastAPI for Multi-Model Anomaly Detection
Supports three types of anomaly detection:
1. Threshold Breach (record count anomalies)
2. Out-of-Range Values (sensor value anomalies)
3. Null Values Spike (data quality anomalies)
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Any
import io
import os

# Initialize FastAPI app
app = FastAPI(
    title="Multi-Model Anomaly Detection API",
    description="API for detecting various types of anomalies using Isolation Forest models",
    version="2.0.0"
)

# Global model storage
models = {
    'threshold_breach': None,
    'outofrange_values': None,
    'null_spike': None,
    'schema_drift': None,
    'empty_result': None,
    'heavy_scan': None,
    'latency_spike': None,
    'query_failure': None,
    'freshness_anomaly': None
}
scalers = {
    'threshold_breach': None,
    'outofrange_values': None,
    'null_spike': None,
    'schema_drift': None,
    'empty_result': None,
    'heavy_scan': None,
    'latency_spike': None,
    'query_failure': None,
    'freshness_anomaly': None
}
freshness_label_encoder = None
metadata = None

# ============================================================================
# REQUEST/RESPONSE MODELS
# ============================================================================

class ThresholdBreachRequest(BaseModel):
    record_count: int = Field(..., description="Number of records")
    delta_count: int = Field(..., description="Change from expected")
    rolling_mean_7d: float = Field(..., description="7-day rolling mean")
    rolling_std_7d: float = Field(..., description="7-day rolling std")
    breach_score: float = Field(..., description="Breach severity score")

class OutOfRangeRequest(BaseModel):
    min_value: float = Field(..., description="Minimum value observed")
    max_value: float = Field(..., description="Maximum value observed")
    mean_value: float = Field(..., description="Mean value")
    std_value: float = Field(..., description="Standard deviation")
    out_of_range_ratio: float = Field(..., description="Ratio of out-of-range values")
    zscore_max: float = Field(..., description="Maximum z-score")
    zscore_min: float = Field(..., description="Minimum z-score")

class NullSpikeRequest(BaseModel):
    null_rate_customer_id: float = Field(..., description="Null rate for customer_id")
    null_rate_transaction_date: float = Field(..., description="Null rate for transaction_date")
    null_rate_total_amount: float = Field(..., description="Null rate for total_amount")
    avg_null_rate: float = Field(..., description="Average null rate across columns")
    delta_null_rate: float = Field(..., description="Change in null rate")

# Query Anomaly Detection Request Models
class QueryAnomalyBaseRequest(BaseModel):
    execution_time_sec: float = Field(..., description="Query execution time in seconds")
    rows_returned: int = Field(..., description="Number of rows returned")
    rows_scanned: int = Field(..., description="Number of rows scanned")
    io_bytes: int = Field(..., description="I/O bytes processed")
    cpu_time_ms: int = Field(..., description="CPU time in milliseconds")
    scan_efficiency: float = Field(..., description="Rows returned / rows scanned")
    io_per_row: float = Field(..., description="I/O bytes per row returned")
    cpu_per_row: float = Field(..., description="CPU time per row returned")
    rows_vs_expected_ratio: float = Field(..., description="Rows returned / expected rows")
    partition_usage_pct: float = Field(..., description="Partition usage percentage")
    query_type_encoded: int = Field(..., description="Encoded query type (0=INSERT, 1=SELECT, 2=UPDATE)")
    user_type_encoded: int = Field(..., description="Encoded user type")
    hour_of_day: int = Field(..., description="Hour of day (0-23)")
    day_of_week: int = Field(..., description="Day of week (0-6)")

class SchemaDriftRequest(QueryAnomalyBaseRequest):
    schema_version_encoded: int = Field(..., description="Encoded schema version")
    is_success: int = Field(..., description="Success flag (0/1)")

class EmptyResultRequest(QueryAnomalyBaseRequest):
    is_success: int = Field(..., description="Success flag (0/1)")
    has_error: int = Field(..., description="Error flag (0/1)")

class HeavyScanRequest(QueryAnomalyBaseRequest):
    pass  # Uses base features only

class LatencySpikeRequest(QueryAnomalyBaseRequest):
    pass  # Uses base features only

class QueryFailureRequest(QueryAnomalyBaseRequest):
    is_success: int = Field(..., description="Success flag (0/1)")
    has_error: int = Field(..., description="Error flag (0/1)")

# Freshness Anomaly Detection Request Model
class FreshnessAnomalyRequest(BaseModel):
    delay_hours: float = Field(..., description="Delay in hours")
    has_update: int = Field(..., description="Update flag (0/1)")
    expected_hour: int = Field(..., description="Expected hour (0-23)")
    expected_dayofweek: int = Field(..., description="Expected day of week (0-6)")
    expected_is_weekend: int = Field(..., description="Is weekend flag (0/1)")
    hour_diff: float = Field(..., description="Hour difference")
    dayofweek_diff: float = Field(..., description="Day of week difference")
    time_diff_hours: float = Field(..., description="Time difference in hours")
    delay_mean_3h: float = Field(..., description="3-hour rolling mean delay")
    delay_std_3h: float = Field(..., description="3-hour rolling std delay")
    delay_max_3h: float = Field(..., description="3-hour rolling max delay")
    time_since_last_expected: float = Field(..., description="Time since last expected timestamp (hours)")
    time_since_last_actual: float = Field(..., description="Time since last actual timestamp (hours)")
    is_irregular_frequency: int = Field(..., description="Irregular frequency flag (0/1)")
    frequency_gap: float = Field(..., description="Frequency gap from expected")
    is_stuck: int = Field(..., description="Stuck ingestion flag (0/1)")
    is_delayed: int = Field(..., description="Is delayed flag (0/1)")
    is_severely_delayed: int = Field(..., description="Is severely delayed flag (0/1)")
    is_missed: int = Field(..., description="Is missed flag (0/1)")

class PredictionResponse(BaseModel):
    prediction: str = Field(..., description="Normal or Anomaly")
    anomaly_score: float = Field(..., description="Anomaly score (higher = more anomalous)")
    model_used: str = Field(..., description="Which model was used")

class ModelInfoResponse(BaseModel):
    model_name: str
    features: List[str]
    contamination: float
    trained_date: str
    status: str

# ============================================================================
# STARTUP - LOAD MODELS
# ============================================================================

@app.on_event("startup")
async def load_models():
    global models, scalers, metadata
    
    models_dir = "models"
    
    try:
        # Load metadata
        metadata_path = os.path.join(models_dir, "model_metadata.pkl")
        if os.path.exists(metadata_path):
            metadata = joblib.load(metadata_path)
            print("Model metadata loaded successfully")
        else:
            print("Warning: model_metadata.pkl not found")
            return
        
        # Load Threshold Breach Model
        try:
            models['threshold_breach'] = joblib.load(os.path.join(models_dir, "threshold_breach_model.pkl"))
            scalers['threshold_breach'] = joblib.load(os.path.join(models_dir, "threshold_breach_scaler.pkl"))
            print("✓ Threshold Breach model loaded")
        except Exception as e:
            print(f"✗ Threshold Breach model failed: {e}")
        
        # Load Out-of-Range Model
        try:
            models['outofrange_values'] = joblib.load(os.path.join(models_dir, "outofrange_values_model.pkl"))
            scalers['outofrange_values'] = joblib.load(os.path.join(models_dir, "outofrange_values_scaler.pkl"))
            print("✓ Out-of-Range Values model loaded")
        except Exception as e:
            print(f"✗ Out-of-Range Values model failed: {e}")
        
        # Load Null Spike Model
        try:
            models['null_spike'] = joblib.load(os.path.join(models_dir, "null_spike_model.pkl"))
            scalers['null_spike'] = joblib.load(os.path.join(models_dir, "null_spike_scaler.pkl"))
            print("✓ Null Spike model loaded")
        except Exception as e:
            print(f"✗ Null Spike model failed: {e}")
        
        # Load Query Anomaly Models (using improved versions where available)
        query_models = [
            ('schema_drift', 'Schema Drift', 'schema_drift_model_improved.pkl', 'schema_drift_scaler_improved.pkl'),
            ('empty_result', 'Empty Result', 'empty_result_model.pkl', 'empty_result_scaler.pkl'),
            ('heavy_scan', 'Heavy Scan', 'heavy_scan_model.pkl', 'heavy_scan_scaler.pkl'),
            ('latency_spike', 'Latency Spike', 'latency_spike_model_improved.pkl', 'latency_spike_scaler_improved.pkl'),
            ('query_failure', 'Query Failure', 'query_failure_model_improved.pkl', 'query_failure_scaler_improved.pkl')
        ]
        
        for model_name, display_name, model_file, scaler_file in query_models:
            try:
                models[model_name] = joblib.load(os.path.join(models_dir, model_file))
                scalers[model_name] = joblib.load(os.path.join(models_dir, scaler_file))
                print(f"✓ {display_name} model loaded ({'improved' if 'improved' in model_file else 'standard'})")
            except Exception as e:
                print(f"✗ {display_name} model failed: {e}")
        
        # Load Freshness Anomaly Model (Random Forest)
        try:
            global freshness_label_encoder
            models['freshness_anomaly'] = joblib.load(os.path.join(models_dir, "freshness_anomaly_model.pkl"))
            scalers['freshness_anomaly'] = joblib.load(os.path.join(models_dir, "freshness_anomaly_scaler.pkl"))
            freshness_label_encoder = joblib.load(os.path.join(models_dir, "freshness_anomaly_label_encoder.pkl"))
            print("✓ Freshness Anomaly model loaded")
        except Exception as e:
            print(f"✗ Freshness Anomaly model failed: {e}")
            
    except Exception as e:
        print(f"Error during model loading: {e}")
        print("Please run train_models.py, train_query_anomaly_models.py, and train_freshness_anomaly_model.py first to create the models")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def make_prediction(model_type: str, features: Dict[str, Any]) -> PredictionResponse:
    """Make prediction using specified model"""
    if models[model_type] is None or scalers[model_type] is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{model_type}' not loaded. Please train the model first."
        )
    
    # Get feature names from metadata
    feature_names = metadata[model_type]['features']
    
    # Create feature array in correct order
    try:
        X = np.array([[features[f] for f in feature_names]])
    except KeyError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required feature: {e}"
        )
    
    # Scale features
    X_scaled = scalers[model_type].transform(X)
    
    # Make prediction
    prediction = models[model_type].predict(X_scaled)[0]
    anomaly_score = -models[model_type].decision_function(X_scaled)[0]
    
    result = "Anomaly" if prediction == -1 else "Normal"
    
    return PredictionResponse(
        prediction=result,
        anomaly_score=float(anomaly_score),
        model_used=model_type
    )

def make_freshness_prediction(features: Dict[str, Any]) -> PredictionResponse:
    """Make prediction using Freshness Anomaly Random Forest model"""
    if models['freshness_anomaly'] is None or scalers['freshness_anomaly'] is None or freshness_label_encoder is None:
        raise HTTPException(
            status_code=503,
            detail="Freshness Anomaly model not loaded. Please train the model first."
        )
    
    # Load metadata to get feature names
    metadata_path = os.path.join("models", "freshness_anomaly_metadata.pkl")
    if os.path.exists(metadata_path):
        freshness_metadata = joblib.load(metadata_path)
        feature_names = freshness_metadata['features']
    else:
        # Fallback to default feature order
        feature_names = [
            'delay_hours', 'has_update', 'expected_hour', 'expected_dayofweek', 'expected_is_weekend',
            'hour_diff', 'dayofweek_diff', 'time_diff_hours', 'delay_mean_3h', 'delay_std_3h',
            'delay_max_3h', 'time_since_last_expected', 'time_since_last_actual', 'is_irregular_frequency',
            'frequency_gap', 'is_stuck', 'is_delayed', 'is_severely_delayed', 'is_missed'
        ]
    
    # Create feature array in correct order
    try:
        X = np.array([[features[f] for f in feature_names]])
    except KeyError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required feature: {e}"
        )
    
    # Handle missing values
    X = np.nan_to_num(X, nan=0.0, posinf=999.0, neginf=-999.0)
    
    # Scale features
    X_scaled = scalers['freshness_anomaly'].transform(X)
    
    # Make prediction (Random Forest classification)
    prediction_encoded = models['freshness_anomaly'].predict(X_scaled)[0]
    prediction_proba = models['freshness_anomaly'].predict_proba(X_scaled)[0]
    
    # Decode prediction
    prediction_label = freshness_label_encoder.inverse_transform([prediction_encoded])[0]
    
    # Calculate anomaly score (probability of being non-normal)
    normal_index = list(freshness_label_encoder.classes_).index('normal')
    anomaly_score = 1.0 - prediction_proba[normal_index]
    
    # Determine if it's an anomaly
    result = "Anomaly" if prediction_label != "normal" else "Normal"
    
    return {
        "prediction": result,
        "anomaly_type": prediction_label,
        "anomaly_score": float(anomaly_score),
        "confidence": float(max(prediction_proba)),
        "model_used": "freshness_anomaly"
    }

# ============================================================================
# HEALTH CHECK
# ============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    loaded_models = {k: v is not None for k, v in models.items()}
    all_loaded = all(loaded_models.values())
    
    return {
        "status": "healthy" if all_loaded else "partial",
        "models_loaded": loaded_models,
        "total_models": len(models),
        "loaded_count": sum(loaded_models.values())
    }

# ============================================================================
# PREDICTION ENDPOINTS
# ============================================================================

@app.post("/predict/threshold-breach", response_model=PredictionResponse)
async def predict_threshold_breach(request: ThresholdBreachRequest):
    """
    Detect anomalies in record count / threshold breaches
    
    Use this endpoint to detect unusual spikes or drops in record counts
    """
    features = request.dict()
    return make_prediction('threshold_breach', features)

@app.post("/predict/out-of-range", response_model=PredictionResponse)
async def predict_out_of_range(request: OutOfRangeRequest):
    """
    Detect anomalies in sensor values / out-of-range data
    
    Use this endpoint to detect when sensor or numerical values are outside expected ranges
    """
    features = request.dict()
    return make_prediction('outofrange_values', features)

@app.post("/predict/null-spike", response_model=PredictionResponse)
async def predict_null_spike(request: NullSpikeRequest):
    """
    Detect anomalies in data quality (null/missing value spikes)
    
    Use this endpoint to detect unusual increases in null or missing values
    """
    features = request.dict()
    return make_prediction('null_spike', features)

# ============================================================================
# QUERY ANOMALY DETECTION ENDPOINTS
# ============================================================================

@app.post("/predict/schema-drift", response_model=PredictionResponse)
async def predict_schema_drift(request: SchemaDriftRequest):
    """
    Detect schema drift anomalies in SQL queries
    
    Use this endpoint to detect queries using unexpected schema versions
    """
    features = request.dict()
    return make_prediction('schema_drift', features)

@app.post("/predict/empty-result", response_model=PredictionResponse)
async def predict_empty_result(request: EmptyResultRequest):
    """
    Detect empty result anomalies in SQL queries
    
    Use this endpoint to detect queries that return no data when they should
    """
    features = request.dict()
    return make_prediction('empty_result', features)

@app.post("/predict/heavy-scan", response_model=PredictionResponse)
async def predict_heavy_scan(request: HeavyScanRequest):
    """
    Detect heavy scan anomalies in SQL queries
    
    Use this endpoint to detect queries that scan excessive amounts of data
    """
    features = request.dict()
    return make_prediction('heavy_scan', features)

@app.post("/predict/latency-spike", response_model=PredictionResponse)
async def predict_latency_spike(request: LatencySpikeRequest):
    """
    Detect latency spike anomalies in SQL queries
    
    Use this endpoint to detect queries with unusually high execution times
    """
    features = request.dict()
    return make_prediction('latency_spike', features)

@app.post("/predict/query-failure", response_model=PredictionResponse)
async def predict_query_failure(request: QueryFailureRequest):
    """
    Detect query failure anomalies
    
    Use this endpoint to detect queries that fail with error codes
    """
    features = request.dict()
    return make_prediction('query_failure', features)

@app.post("/predict/freshness-anomaly")
async def predict_freshness_anomaly(request: FreshnessAnomalyRequest):
    """
    Detect freshness anomalies in data updates
    
    Detects:
    - delayed_update: Updates that are delayed beyond expected time
    - missed_update: Updates that are completely missing
    - stuck_ingestion: Updates that are stuck at the same timestamp
    - irregular_frequency: Updates that occur at irregular intervals
    - normal: Normal update behavior
    """
    features = request.dict()
    return make_freshness_prediction(features)

# ============================================================================
# BATCH PREDICTION ENDPOINTS
# ============================================================================

@app.post("/predict/threshold-breach/batch")
async def predict_threshold_breach_batch(file: UploadFile = File(...)):
    """
    Batch prediction for threshold breach anomalies from CSV
    
    CSV must contain columns: record_count, delta_count, rolling_mean_7d, rolling_std_7d, breach_score
    """
    return await _batch_predict('threshold_breach', file)

@app.post("/predict/out-of-range/batch")
async def predict_out_of_range_batch(file: UploadFile = File(...)):
    """
    Batch prediction for out-of-range anomalies from CSV
    
    CSV must contain columns: min_value, max_value, mean_value, std_value, out_of_range_ratio, zscore_max, zscore_min
    """
    return await _batch_predict('outofrange_values', file)

@app.post("/predict/null-spike/batch")
async def predict_null_spike_batch(file: UploadFile = File(...)):
    """
    Batch prediction for null spike anomalies from CSV
    
    CSV must contain columns: null_rate_customer_id, null_rate_transaction_date, null_rate_total_amount, avg_null_rate, delta_null_rate
    """
    return await _batch_predict('null_spike', file)

# Query Anomaly Batch Prediction Endpoints
@app.post("/predict/schema-drift/batch")
async def predict_schema_drift_batch(file: UploadFile = File(...)):
    """
    Batch prediction for schema drift anomalies from CSV
    
    CSV must contain query execution data with encoded features
    """
    return await _batch_predict('schema_drift', file)

@app.post("/predict/empty-result/batch")
async def predict_empty_result_batch(file: UploadFile = File(...)):
    """
    Batch prediction for empty result anomalies from CSV
    
    CSV must contain query execution data with encoded features
    """
    return await _batch_predict('empty_result', file)

@app.post("/predict/heavy-scan/batch")
async def predict_heavy_scan_batch(file: UploadFile = File(...)):
    """
    Batch prediction for heavy scan anomalies from CSV
    
    CSV must contain query execution data with encoded features
    """
    return await _batch_predict('heavy_scan', file)

@app.post("/predict/latency-spike/batch")
async def predict_latency_spike_batch(file: UploadFile = File(...)):
    """
    Batch prediction for latency spike anomalies from CSV
    
    CSV must contain query execution data with encoded features
    """
    return await _batch_predict('latency_spike', file)

@app.post("/predict/query-failure/batch")
async def predict_query_failure_batch(file: UploadFile = File(...)):
    """
    Batch prediction for query failure anomalies from CSV
    
    CSV must contain query execution data with encoded features
    """
    return await _batch_predict('query_failure', file)

@app.post("/predict/freshness-anomaly/batch")
async def predict_freshness_anomaly_batch(file: UploadFile = File(...)):
    """
    Batch prediction for freshness anomalies from CSV
    
    CSV must contain freshness features (delay_hours, has_update, etc.)
    """
    if models['freshness_anomaly'] is None or scalers['freshness_anomaly'] is None or freshness_label_encoder is None:
        raise HTTPException(
            status_code=503,
            detail="Freshness Anomaly model not loaded. Please train the model first."
        )
    
    try:
        # Read CSV
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        # Load metadata to get feature names
        metadata_path = os.path.join("models", "freshness_anomaly_metadata.pkl")
        if os.path.exists(metadata_path):
            freshness_metadata = joblib.load(metadata_path)
            feature_names = freshness_metadata['features']
        else:
            # Fallback to default feature order
            feature_names = [
                'delay_hours', 'has_update', 'expected_hour', 'expected_dayofweek', 'expected_is_weekend',
                'hour_diff', 'dayofweek_diff', 'time_diff_hours', 'delay_mean_3h', 'delay_std_3h',
                'delay_max_3h', 'time_since_last_expected', 'time_since_last_actual', 'is_irregular_frequency',
                'frequency_gap', 'is_stuck', 'is_delayed', 'is_severely_delayed', 'is_missed'
            ]
        
        # Check required columns
        missing_cols = set(feature_names) - set(df.columns)
        if missing_cols:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required columns: {missing_cols}"
            )
        
        # Prepare features
        X = df[feature_names].copy()
        
        # Handle missing values
        X = X.fillna(X.mean())
        X = X.replace([np.inf, -np.inf], 999)
        
        # Scale features
        X_scaled = scalers['freshness_anomaly'].transform(X)
        
        # Make predictions
        predictions_encoded = models['freshness_anomaly'].predict(X_scaled)
        predictions_proba = models['freshness_anomaly'].predict_proba(X_scaled)
        
        # Decode predictions
        predictions_label = freshness_label_encoder.inverse_transform(predictions_encoded)
        
        # Calculate anomaly scores
        normal_index = list(freshness_label_encoder.classes_).index('normal')
        anomaly_scores = 1.0 - predictions_proba[:, normal_index]
        
        # Create results DataFrame
        results = df.copy()
        results['prediction'] = ['Anomaly' if label != 'normal' else 'Normal' for label in predictions_label]
        results['anomaly_type'] = predictions_label
        results['anomaly_score'] = anomaly_scores
        results['confidence'] = np.max(predictions_proba, axis=1)
        
        # Count anomalies
        anomaly_count = (results['prediction'] == 'Anomaly').sum()
        
        return {
            "total_records": len(results),
            "anomalies_detected": int(anomaly_count),
            "anomaly_rate": f"{anomaly_count/len(results)*100:.2f}%",
            "anomaly_types": results['anomaly_type'].value_counts().to_dict(),
            "predictions": results.to_dict(orient='records')
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing batch prediction: {str(e)}")

async def _batch_predict(model_type: str, file: UploadFile):
    """Helper function for batch predictions"""
    if models[model_type] is None or scalers[model_type] is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{model_type}' not loaded. Please train the model first."
        )
    
    try:
        # Read CSV
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        # Get required features
        feature_names = metadata[model_type]['features']
        
        # Validate columns
        missing_cols = set(feature_names) - set(df.columns)
        if missing_cols:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required columns: {missing_cols}"
            )
        
        # Prepare features
        X = df[feature_names].fillna(df[feature_names].mean())
        X_scaled = scalers[model_type].transform(X)
        
        # Make predictions
        predictions = models[model_type].predict(X_scaled)
        anomaly_scores = -models[model_type].decision_function(X_scaled)
        
        # Add results to dataframe
        df['prediction'] = ['Anomaly' if p == -1 else 'Normal' for p in predictions]
        df['anomaly_score'] = anomaly_scores
        
        # Summary statistics
        total_anomalies = sum(predictions == -1)
        total_normal = sum(predictions == 1)
        
        return {
            "model_used": model_type,
            "total_records": len(df),
            "total_anomalies": int(total_anomalies),
            "total_normal": int(total_normal),
            "anomaly_rate": float(total_anomalies / len(df)),
            "predictions": df.to_dict(orient='records')
        }
        
    except pd.errors.EmptyDataError:
        raise HTTPException(status_code=400, detail="CSV file is empty")
    except pd.errors.ParserError:
        raise HTTPException(status_code=400, detail="Invalid CSV format")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

# ============================================================================
# MODEL INFORMATION ENDPOINTS
# ============================================================================

@app.get("/models/info", response_model=List[ModelInfoResponse])
async def get_all_models_info():
    """Get information about all loaded models"""
    if metadata is None:
        raise HTTPException(status_code=503, detail="Metadata not loaded")
    
    model_info = []
    for model_type, model_meta in metadata.items():
        model_info.append(ModelInfoResponse(
            model_name=model_type,
            features=model_meta['features'],
            contamination=model_meta['contamination'],
            trained_date=model_meta['trained_date'],
            status="loaded" if models[model_type] is not None else "not_loaded"
        ))
    
    return model_info

@app.get("/models/{model_type}/info", response_model=ModelInfoResponse)
async def get_model_info(model_type: str):
    """Get information about a specific model"""
    if model_type not in models:
        raise HTTPException(
            status_code=404,
            detail=f"Model type '{model_type}' not found. Available: {list(models.keys())}"
        )
    
    if metadata is None or model_type not in metadata:
        raise HTTPException(status_code=503, detail="Metadata not loaded")
    
    model_meta = metadata[model_type]
    return ModelInfoResponse(
        model_name=model_type,
        features=model_meta['features'],
        contamination=model_meta['contamination'],
        trained_date=model_meta['trained_date'],
        status="loaded" if models[model_type] is not None else "not_loaded"
    )

# ============================================================================
# ROOT ENDPOINT
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Multi-Model Anomaly Detection API",
        "version": "2.0.0",
        "models": list(models.keys()),
        "endpoints": {
            "health": "/health",
            "data_anomalies": {
                "threshold_breach": "/predict/threshold-breach",
                "out_of_range": "/predict/out-of-range",
                "null_spike": "/predict/null-spike"
            },
            "query_anomalies": {
                "schema_drift": "/predict/schema-drift",
                "empty_result": "/predict/empty-result",
                "heavy_scan": "/predict/heavy-scan",
                "latency_spike": "/predict/latency-spike",
                "query_failure": "/predict/query-failure"
            },
            "freshness_anomalies": {
                "freshness_anomaly": "/predict/freshness-anomaly"
            },
            "batch_predictions": {
                "data_anomalies": {
                    "threshold_breach": "/predict/threshold-breach/batch",
                    "out_of_range": "/predict/out-of-range/batch",
                    "null_spike": "/predict/null-spike/batch"
                },
                "query_anomalies": {
                    "schema_drift": "/predict/schema-drift/batch",
                    "empty_result": "/predict/empty-result/batch",
                    "heavy_scan": "/predict/heavy-scan/batch",
                    "latency_spike": "/predict/latency-spike/batch",
                    "query_failure": "/predict/query-failure/batch"
                },
                "freshness_anomalies": {
                    "freshness_anomaly": "/predict/freshness-anomaly/batch"
                }
            },
            "model_info": "/models/info",
            "docs": "/docs"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


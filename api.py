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
    'null_spike': None
}
scalers = {
    'threshold_breach': None,
    'outofrange_values': None,
    'null_spike': None
}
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
            
    except Exception as e:
        print(f"Error during model loading: {e}")
        print("Please run train_models.py first to create the models")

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
            "threshold_breach": "/predict/threshold-breach",
            "out_of_range": "/predict/out-of-range",
            "null_spike": "/predict/null-spike",
            "batch_predictions": {
                "threshold_breach": "/predict/threshold-breach/batch",
                "out_of_range": "/predict/out-of-range/batch",
                "null_spike": "/predict/null-spike/batch"
            },
            "model_info": "/models/info",
            "docs": "/docs"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


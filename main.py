from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
from typing import List, Optional
import io
import os

# Initialize FastAPI app
app = FastAPI(
    title="Row Count Anomaly Detection API",
    description="API for detecting anomalies in row count data using Isolation Forest",
    version="1.0.0"
)

# Global model variable
model = None

# Pydantic models for request/response
class RowCountPrediction(BaseModel):
    row_count: int

class PredictionResponse(BaseModel):
    row_count: int
    prediction: str
    # confidence: Optional[float] = None

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_anomalies: int
    total_normal: int

# Load model on startup
@app.on_event("startup")
async def load_model():
    global model
    try:
        model_path = "iforest_model.pkl"
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            print(f"Model loaded successfully from {model_path}")
        else:
            print(f"Model file not found at {model_path}")
            print("Please run demo_training.py first to create the model")
    except Exception as e:
        print(f"Error loading model: {e}")

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy", "model_loaded": True}

# Single prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
async def predict_single(request: RowCountPrediction):
    """
    Predict if a single row count is anomalous
    
    - **row_count**: The row count value to check for anomalies
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please run training first.")
    
    try:
        # Make prediction
        prediction = model.predict([[request.row_count]])[0]
        result = "Normal" if prediction == 1 else "Anomaly"
        
        # Get confidence score (anomaly score)
        confidence = -model.decision_function([[request.row_count]])[0]
        
        return PredictionResponse(
            row_count=request.row_count,
            prediction=result,
            confidence=float(confidence)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# Batch prediction endpoint
@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(file: UploadFile = File(...)):
    """
    Predict anomalies for multiple row counts from a CSV file
    
    The CSV file should contain a 'row_count' column
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please run training first.")
    
    try:
        # Read CSV file
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        # Validate CSV structure
        if "row_count" not in df.columns:
            raise HTTPException(
                status_code=400, 
                detail="CSV file must contain a 'row_count' column"
            )
        
        # Make predictions
        predictions = model.predict(df[["row_count"]])
        confidence_scores = -model.decision_function(df[["row_count"]])
        
        # Create response
        prediction_responses = []
        total_anomalies = 0
        total_normal = 0
        
        for i, (row_count, pred, conf) in enumerate(zip(df["row_count"], predictions, confidence_scores)):
            result = "Normal" if pred == 1 else "Anomaly"
            if result == "Anomaly":
                total_anomalies += 1
            else:
                total_normal += 1
                
            prediction_responses.append(PredictionResponse(
                row_count=int(row_count),
                prediction=result,
                confidence=float(conf)
            ))
        
        return BatchPredictionResponse(
            predictions=prediction_responses,
            total_anomalies=total_anomalies,
            total_normal=total_normal
        )
        
    except pd.errors.EmptyDataError:
        raise HTTPException(status_code=400, detail="CSV file is empty")
    except pd.errors.ParserError:
        raise HTTPException(status_code=400, detail="Invalid CSV format")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

# Get model info endpoint
@app.get("/model/info")
async def get_model_info():
    """Get information about the loaded model"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": type(model).__name__,
        "contamination": getattr(model, 'contamination', 'N/A'),
        "n_estimators": getattr(model, 'n_estimators', 'N/A'),
        "random_state": getattr(model, 'random_state', 'N/A')
    }

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Row Count Anomaly Detection API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "single_prediction": "/predict",
            "batch_prediction": "/predict/batch",
            "model_info": "/model/info",
            "docs": "/docs"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

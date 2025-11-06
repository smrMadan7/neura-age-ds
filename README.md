# Multi-Model Anomaly Detection System

A comprehensive anomaly detection system using Isolation Forest models to detect multiple types of anomalies:

## Data-Level Anomalies
1. **Threshold Breach**: Record count anomalies (spikes/drops in volume)
2. **Out-of-Range Values**: Sensor value anomalies (values outside expected ranges)
3. **Null Values Spike**: Data quality anomalies (unusual increases in null/missing values)

## Query-Level Anomalies
4. **Schema Drift**: Queries using unexpected schema versions
5. **Empty Result**: Queries returning no data when they should
6. **Heavy Scan**: Queries scanning excessive amounts of data
7. **Latency Spike**: Queries with unusually high execution times
8. **Query Failure**: Queries that fail with error codes

## 🎯 Features

- **Eight Specialized Models**: Each trained for specific anomaly types
- **REST API**: FastAPI-based production-ready API
- **Batch Processing**: Handle single predictions or batch CSV files
- **Model Evaluation**: Comprehensive metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- **Interactive Docs**: Auto-generated Swagger UI documentation
- **Query Performance Monitoring**: Real-time SQL query anomaly detection

## 📋 Prerequisites

- Python 3.8+
- pip

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Models

Train all models on your datasets:

```bash
# Train data-level anomaly models
python train_models.py

# Train query-level anomaly models
python train_query_anomaly_models.py
```

This will:
- Train Isolation Forest models for each anomaly type
- Save models to `models/` directory
- Save scalers and metadata

**Output:**
```
models/
  ├── threshold_breach_model.pkl
  ├── threshold_breach_scaler.pkl
  ├── outofrange_values_model.pkl
  ├── outofrange_values_scaler.pkl
  ├── null_spike_model.pkl
  ├── null_spike_scaler.pkl
  ├── schema_drift_model.pkl
  ├── schema_drift_scaler.pkl
  ├── empty_result_model.pkl
  ├── empty_result_scaler.pkl
  ├── heavy_scan_model.pkl
  ├── heavy_scan_scaler.pkl
  ├── latency_spike_model.pkl
  ├── latency_spike_scaler.pkl
  ├── query_failure_model.pkl
  ├── query_failure_scaler.pkl
  └── model_metadata.pkl
```

### 3. Evaluate Models

Generate performance reports:

```bash
python evaluate_models.py
```

**Output:**
```
reports/
  ├── model_evaluation_report_YYYYMMDD_HHMMSS.csv
  └── model_evaluation_report_YYYYMMDD_HHMMSS.md
```

**Example Output:**

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Notes |
|-------|----------|-----------|--------|----------|---------|-------|
| Threshold Breach | 0.8500 | 0.7800 | 0.7200 | 0.7500 | 0.8800 | Detects volume/count anomalies |
| Out-of-Range Values | 0.9000 | 0.8500 | 0.8000 | 0.8200 | 0.9100 | Detects sensor/value violations |
| Null Values Spike | 0.8800 | 0.8200 | 0.7800 | 0.8000 | 0.8900 | Detects data quality issues |

### 4. Start API Server

```bash
python api.py
```

Or using uvicorn:

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at: `http://localhost:8000`

## 📚 API Documentation

### Interactive Documentation

Visit `http://localhost:8000/docs` for interactive Swagger UI documentation.

### Endpoints

#### Health Check
```bash
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "models_loaded": {
    "threshold_breach": true,
    "outofrange_values": true,
    "null_spike": true
  },
  "total_models": 3,
  "loaded_count": 3
}
```

#### 1. Threshold Breach Detection

**Single Prediction:**
```bash
POST /predict/threshold-breach
```

**Request Body:**
```json
{
  "record_count": 120000,
  "delta_count": 15000,
  "rolling_mean_7d": 100200,
  "rolling_std_7d": 800,
  "breach_score": 2.5
}
```

**Response:**
```json
{
  "prediction": "Anomaly",
  "anomaly_score": 0.85,
  "model_used": "threshold_breach"
}
```

**Batch Prediction:**
```bash
POST /predict/threshold-breach/batch
```
Upload CSV file with required columns.

#### 2. Out-of-Range Values Detection

**Single Prediction:**
```bash
POST /predict/out-of-range
```

**Request Body:**
```json
{
  "min_value": -10.5,
  "max_value": 135.0,
  "mean_value": 32.5,
  "std_value": 5.9,
  "out_of_range_ratio": 0.059,
  "zscore_max": 17.3,
  "zscore_min": 7.1
}
```

#### 3. Null Values Spike Detection

**Single Prediction:**
```bash
POST /predict/null-spike
```

**Request Body:**
```json
{
  "null_rate_customer_id": 0.025,
  "null_rate_transaction_date": 0.0,
  "null_rate_total_amount": 0.090,
  "avg_null_rate": 0.038,
  "delta_null_rate": -0.0015
}
```

## 🔍 Query-Level Anomaly Detection

#### 4. Schema Drift Detection

**Single Prediction:**
```bash
POST /predict/schema-drift
```

**Request Body:**
```json
{
  "execution_time_sec": 35.5,
  "rows_returned": 8500,
  "rows_scanned": 450000,
  "io_bytes": 12000000,
  "cpu_time_ms": 8500,
  "scan_efficiency": 0.019,
  "io_per_row": 1411.76,
  "cpu_per_row": 1.0,
  "rows_vs_expected_ratio": 0.85,
  "partition_usage_pct": 75.5,
  "query_type_encoded": 1,
  "user_type_encoded": 2,
  "hour_of_day": 14,
  "day_of_week": 2,
  "schema_version_encoded": 1,
  "is_success": 1
}
```

#### 5. Empty Result Detection

**Single Prediction:**
```bash
POST /predict/empty-result
```

**Request Body:**
```json
{
  "execution_time_sec": 45.2,
  "rows_returned": 0,
  "rows_scanned": 750000,
  "io_bytes": 18000000,
  "cpu_time_ms": 12000,
  "scan_efficiency": 0.0,
  "io_per_row": 0.0,
  "cpu_per_row": 0.0,
  "rows_vs_expected_ratio": 0.0,
  "partition_usage_pct": 85.0,
  "query_type_encoded": 1,
  "user_type_encoded": 0,
  "hour_of_day": 10,
  "day_of_week": 1,
  "is_success": 1,
  "has_error": 0
}
```

#### 6. Heavy Scan Detection

**Single Prediction:**
```bash
POST /predict/heavy-scan
```

#### 7. Latency Spike Detection

**Single Prediction:**
```bash
POST /predict/latency-spike
```

#### 8. Query Failure Detection

**Single Prediction:**
```bash
POST /predict/query-failure
```

#### Model Information

**Get All Models Info:**
```bash
GET /models/info
```

**Get Specific Model Info:**
```bash
GET /models/threshold-breach/info
```

## 💻 Usage Examples

### Using cURL

**Threshold Breach Detection:**
```bash
curl -X POST "http://localhost:8000/predict/threshold-breach" \
     -H "Content-Type: application/json" \
     -d '{
       "record_count": 120000,
       "delta_count": 15000,
       "rolling_mean_7d": 100200,
       "rolling_std_7d": 800,
       "breach_score": 2.5
     }'
```

**Batch Prediction:**
```bash
curl -X POST "http://localhost:8000/predict/threshold-breach/batch" \
     -F "file=@Threshold_Breach/1-Month_Threshold_Breach_Data.csv"
```

### Using Python

```python
import requests

# Single prediction
url = "http://localhost:8000/predict/threshold-breach"
data = {
    "record_count": 120000,
    "delta_count": 15000,
    "rolling_mean_7d": 100200,
    "rolling_std_7d": 800,
    "breach_score": 2.5
}

response = requests.post(url, json=data)
print(response.json())

# Batch prediction
url = "http://localhost:8000/predict/out-of-range/batch"
files = {"file": open("Out-of-Range/1-Month_Out-of-Range_Values_Data.csv", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

### Using Python with Model Directly

```python
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("models/threshold_breach_model.pkl")
scaler = joblib.load("models/threshold_breach_scaler.pkl")
metadata = joblib.load("models/model_metadata.pkl")

# Prepare features
features = {
    "record_count": 120000,
    "delta_count": 15000,
    "rolling_mean_7d": 100200,
    "rolling_std_7d": 800,
    "breach_score": 2.5
}

# Get feature order from metadata
feature_names = metadata['threshold_breach']['features']
X = np.array([[features[f] for f in feature_names]])

# Scale and predict
X_scaled = scaler.transform(X)
prediction = model.predict(X_scaled)[0]
anomaly_score = -model.decision_function(X_scaled)[0]

result = "Anomaly" if prediction == -1 else "Normal"
print(f"Prediction: {result}, Score: {anomaly_score:.4f}")
```

## 📊 Dataset Format

### Threshold Breach Dataset
Required columns:
- `record_count`: Number of records
- `delta_count`: Change from expected
- `rolling_mean_7d`: 7-day rolling mean
- `rolling_std_7d`: 7-day rolling standard deviation
- `breach_score`: Breach severity score
- `is_anomaly`: Ground truth label (0=normal, 1=anomaly)

### Out-of-Range Dataset
Required columns:
- `min_value`: Minimum value observed
- `max_value`: Maximum value observed
- `mean_value`: Mean value
- `std_value`: Standard deviation
- `out_of_range_ratio`: Ratio of out-of-range values
- `zscore_max`: Maximum z-score
- `zscore_min`: Minimum z-score (absolute value)
- `is_anomaly`: Ground truth label

### Null Spike Dataset
Required columns:
- `null_rate_customer_id`: Null rate for customer_id column
- `null_rate_transaction_date`: Null rate for transaction_date column
- `null_rate_total_amount`: Null rate for total_amount column
- `avg_null_rate`: Average null rate across columns
- `delta_null_rate`: Change in null rate from baseline
- `is_anomaly`: Ground truth label

## 🔧 Configuration

### Model Hyperparameters

Models are trained with the following default parameters:

```python
IsolationForest(
    contamination=auto,  # Calculated from training data
    random_state=42,
    n_estimators=100
)
```

To modify hyperparameters, edit `train_models.py` before training.

## 📈 Model Performance Metrics

- **Accuracy**: Overall correctness
- **Precision**: Of predicted anomalies, how many were correct
- **Recall**: Of actual anomalies, how many were detected
- **F1 Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Model's discrimination ability

## 🏭 Production Deployment

### Using Docker

Create a `Dockerfile`:

```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t anomaly-detection-api .
docker run -p 8000:8000 anomaly-detection-api
```

### Using Gunicorn (Production)

```bash
pip install gunicorn
gunicorn api:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

## 🧪 Testing

Test the API endpoints:

```bash
# Health check
curl http://localhost:8000/health

# Test prediction
curl -X POST "http://localhost:8000/predict/threshold-breach" \
     -H "Content-Type: application/json" \
     -d '{"record_count": 120000, "delta_count": 15000, "rolling_mean_7d": 100200, "rolling_std_7d": 800, "breach_score": 2.5}'
```

## 📁 Project Structure

```
synthetic-data/
├── api.py                          # FastAPI application
├── train_models.py                 # Model training script
├── evaluate_models.py              # Model evaluation script
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── models/                         # Trained models (generated)
│   ├── threshold_breach_model.pkl
│   ├── outofrange_values_model.pkl
│   ├── null_spike_model.pkl
│   └── model_metadata.pkl
├── reports/                        # Evaluation reports (generated)
│   ├── model_evaluation_report_*.csv
│   └── model_evaluation_report_*.md
├── Threshold_Breach/               # Training data
│   └── 1-Month_Threshold_Breach_Data.csv
├── Out-of-Range/                   # Training data
│   └── 1-Month_Out-of-Range_Values_Data.csv
└── Null_Values-Spikes/             # Training data
    └── 1-Month_Null_Missing_Spike_Data.csv
```

## 🤝 Contributing

To add a new model type:

1. Add training logic in `train_models.py`
2. Add evaluation logic in `evaluate_models.py`
3. Add API endpoint in `api.py`
4. Update this README

## 📝 License

MIT License

## 🐛 Troubleshooting

**Issue**: Models not loading
- **Solution**: Run `python train_models.py` first

**Issue**: Missing features error
- **Solution**: Ensure your data has all required columns

**Issue**: Low model performance
- **Solution**: 
  - Increase training data size
  - Adjust contamination parameter
  - Feature engineering
  - Try different hyperparameters

## 📞 Support

For issues and questions, please check:
- API Documentation: `http://localhost:8000/docs`
- Model evaluation reports in `reports/`


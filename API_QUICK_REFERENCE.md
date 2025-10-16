# API Quick Reference Guide

## 🚀 Start the API

```bash
python3 api.py
# or
./quickstart.sh
```

Access at: `http://localhost:8000`

## 📖 Documentation

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## 🔍 Endpoints

### Health Check
```bash
curl http://localhost:8000/health
```

### 1️⃣ Threshold Breach Detection

**Use Case**: Detect unusual spikes or drops in record counts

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

**Response:**
```json
{
  "prediction": "Anomaly",
  "anomaly_score": 0.85,
  "model_used": "threshold_breach"
}
```

**Batch:**
```bash
curl -X POST "http://localhost:8000/predict/threshold-breach/batch" \
  -F "file=@Threshold_Breach/1-Month_Threshold_Breach_Data.csv"
```

### 2️⃣ Out-of-Range Values Detection

**Use Case**: Detect sensor values or data points outside expected ranges

```bash
curl -X POST "http://localhost:8000/predict/out-of-range" \
  -H "Content-Type: application/json" \
  -d '{
    "min_value": -10.5,
    "max_value": 135.0,
    "mean_value": 32.5,
    "std_value": 5.9,
    "out_of_range_ratio": 0.059,
    "zscore_max": 17.3,
    "zscore_min": 7.1
  }'
```

**Batch:**
```bash
curl -X POST "http://localhost:8000/predict/out-of-range/batch" \
  -F "file=@Out-of-Range/1-Month_Out-of-Range_Values_Data.csv"
```

### 3️⃣ Null Values Spike Detection

**Use Case**: Detect unusual increases in null/missing values (data quality issues)

```bash
curl -X POST "http://localhost:8000/predict/null-spike" \
  -H "Content-Type: application/json" \
  -d '{
    "null_rate_customer_id": 0.25,
    "null_rate_transaction_date": 0.15,
    "null_rate_total_amount": 0.20,
    "avg_null_rate": 0.20,
    "delta_null_rate": 0.15
  }'
```

**Batch:**
```bash
curl -X POST "http://localhost:8000/predict/null-spike/batch" \
  -F "file=@Null_Values-Spikes/1-Month_Null_Missing_Spike_Data.csv"
```

### 📊 Model Information

**Get all models:**
```bash
curl http://localhost:8000/models/info
```

**Get specific model:**
```bash
curl http://localhost:8000/models/threshold-breach/info
```

## 🐍 Python Examples

### Single Prediction

```python
import requests

url = "http://localhost:8000/predict/threshold-breach"
data = {
    "record_count": 120000,
    "delta_count": 15000,
    "rolling_mean_7d": 100200,
    "rolling_std_7d": 800,
    "breach_score": 2.5
}

response = requests.post(url, json=data)
result = response.json()

print(f"Prediction: {result['prediction']}")
print(f"Anomaly Score: {result['anomaly_score']:.4f}")
```

### Batch Prediction

```python
import requests

url = "http://localhost:8000/predict/out-of-range/batch"
files = {"file": open("Out-of-Range/1-Month_Out-of-Range_Values_Data.csv", "rb")}

response = requests.post(url, files=files)
result = response.json()

print(f"Total Records: {result['total_records']}")
print(f"Anomalies: {result['total_anomalies']}")
print(f"Anomaly Rate: {result['anomaly_rate']:.2%}")
```

### Bulk Testing

```python
import requests

# Test multiple scenarios
test_cases = [
    {"record_count": 120000, "delta_count": 15000, "rolling_mean_7d": 100200, 
     "rolling_std_7d": 800, "breach_score": 2.5},
    {"record_count": 100500, "delta_count": 300, "rolling_mean_7d": 100200, 
     "rolling_std_7d": 800, "breach_score": 0.15},
]

url = "http://localhost:8000/predict/threshold-breach"

for i, data in enumerate(test_cases, 1):
    response = requests.post(url, json=data)
    result = response.json()
    print(f"Test {i}: {result['prediction']} (score: {result['anomaly_score']:.4f})")
```

## 📋 Feature Requirements

### Threshold Breach Model
- `record_count`: int - Number of records
- `delta_count`: int - Change from expected
- `rolling_mean_7d`: float - 7-day rolling mean
- `rolling_std_7d`: float - 7-day rolling std dev
- `breach_score`: float - Breach severity (0-5+)

### Out-of-Range Model
- `min_value`: float - Minimum observed value
- `max_value`: float - Maximum observed value
- `mean_value`: float - Mean value
- `std_value`: float - Standard deviation
- `out_of_range_ratio`: float - Ratio outside valid range (0-1)
- `zscore_max`: float - Max z-score (absolute)
- `zscore_min`: float - Min z-score (absolute)

### Null Spike Model
- `null_rate_customer_id`: float - Null rate (0-1)
- `null_rate_transaction_date`: float - Null rate (0-1)
- `null_rate_total_amount`: float - Null rate (0-1)
- `avg_null_rate`: float - Average null rate (0-1)
- `delta_null_rate`: float - Change in null rate (-1 to 1)

## 🎯 Response Format

All predictions return:
```json
{
  "prediction": "Normal" | "Anomaly",
  "anomaly_score": 0.0-1.0,
  "model_used": "model_name"
}
```

- **prediction**: Classification result
- **anomaly_score**: Higher = more anomalous (0 = normal, 1+ = anomaly)
- **model_used**: Which model made the prediction

Batch predictions return:
```json
{
  "model_used": "model_name",
  "total_records": 100,
  "total_anomalies": 15,
  "total_normal": 85,
  "anomaly_rate": 0.15,
  "predictions": [...]
}
```

## 🔧 Testing

Run the test suite:
```bash
python3 test_api.py
```

## 📈 Interpreting Anomaly Scores

- **0.0 - 0.3**: Likely normal
- **0.3 - 0.5**: Borderline, review
- **0.5 - 0.7**: Probable anomaly
- **0.7+**: High confidence anomaly

## ⚡ Performance Tips

1. Use batch endpoints for processing multiple records
2. Cache model predictions if features don't change frequently
3. Set appropriate thresholds based on your use case
4. Monitor false positive/negative rates

## 🐛 Common Issues

**503 Service Unavailable**
- Models not loaded
- Run: `python3 train_models.py`

**400 Bad Request**
- Missing required fields
- Check feature names match exactly

**422 Validation Error**
- Wrong data types
- Check field types (int vs float)

## 📞 Support

- API Docs: `http://localhost:8000/docs`
- Model Reports: `reports/`
- Main README: `README.md`


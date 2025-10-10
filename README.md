# Row Count Anomaly Detection API

A FastAPI-based REST API for detecting anomalies in row count data using Isolation Forest machine learning model.

## Features

- **Single Prediction**: Check if a single row count value is anomalous
- **Batch Prediction**: Process multiple row counts from CSV files
- **Health Check**: Monitor API and model status
- **Model Information**: Get details about the loaded model
- **Interactive Documentation**: Auto-generated API docs at `/docs`

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model** (if not already done):
   ```bash
   python demo_training.py
   ```

3. **Start the API Server**:
   ```bash
   python api.py
   ```
   
   Or using uvicorn directly:
   ```bash
   uvicorn api:app --host 0.0.0.0 --port 8000 --reload
   ```

## API Endpoints

### 1. Health Check
- **GET** `/health`
- Returns API and model status

### 2. Single Prediction
- **POST** `/predict`
- **Request Body**:
  ```json
  {
    "row_count": 15000
  }
  ```
- **Response**:
  ```json
  {
    "row_count": 15000,
    "prediction": "Anomaly",
    "confidence": 0.85
  }
  ```

### 3. Batch Prediction
- **POST** `/predict/batch`
- **Request**: Upload CSV file with `row_count` column
- **Response**: List of predictions with summary statistics

### 4. Model Information
- **GET** `/model/info`
- Returns model configuration details

### 5. API Documentation
- **GET** `/docs` - Interactive Swagger UI
- **GET** `/redoc` - Alternative ReDoc documentation

## Usage Examples

### Using curl

**Single Prediction**:
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"row_count": 15000}'
```

**Health Check**:
```bash
curl -X GET "http://localhost:8000/health"
```

**Batch Prediction**:
```bash
curl -X POST "http://localhost:8000/predict/batch" \
     -F "file=@your_data.csv"
```

### Using Python requests

```python
import requests

# Single prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={"row_count": 15000}
)
print(response.json())

# Batch prediction
with open("data.csv", "rb") as f:
    response = requests.post(
        "http://localhost:8000/predict/batch",
        files={"file": f}
    )
print(response.json())
```

## Response Format

### Single Prediction Response
```json
{
  "row_count": 15000,
  "prediction": "Anomaly",
  "confidence": 0.85
}
```

### Batch Prediction Response
```json
{
  "predictions": [
    {
      "row_count": 1000,
      "prediction": "Normal",
      "confidence": 0.12
    },
    {
      "row_count": 15000,
      "prediction": "Anomaly", 
      "confidence": 0.85
    }
  ],
  "total_anomalies": 1,
  "total_normal": 1
}
```

## Error Handling

The API returns appropriate HTTP status codes:
- `200`: Success
- `400`: Bad Request (invalid input)
- `503`: Service Unavailable (model not loaded)
- `500`: Internal Server Error

## Development

To run in development mode with auto-reload:
```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

## Production Deployment

For production, consider using a production ASGI server like Gunicorn with Uvicorn workers:

```bash
pip install gunicorn
gunicorn api:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

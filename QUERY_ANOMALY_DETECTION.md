# SQL/Query-Level Anomaly Detection

This document describes the SQL/Query-Level Anomaly Detection system that has been integrated into the Multi-Model Anomaly Detection API.

## Overview

The query anomaly detection system uses machine learning models to identify various types of anomalies in SQL query execution patterns. It analyzes query performance metrics, resource usage, and execution characteristics to detect unusual patterns that may indicate issues.

## Supported Anomaly Types

### 1. Schema Drift
**Description**: Queries using unexpected schema versions  
**Detection**: Identifies queries that use different schema versions than expected  
**Features**: Schema version encoding, query execution metrics, success status  
**Use Case**: Detect when applications are using outdated or incorrect schema versions

### 2. Empty Result
**Description**: Queries that return no data when they should  
**Detection**: Identifies queries that return 0 rows but consumed resources  
**Features**: Rows returned, success status, error flags, execution metrics  
**Use Case**: Detect queries that may have incorrect WHERE clauses or data issues

### 3. Heavy Scan
**Description**: Queries that scan excessive amounts of data  
**Detection**: Identifies queries with very low scan efficiency  
**Features**: Rows scanned, I/O bytes, scan efficiency, partition usage  
**Use Case**: Detect poorly optimized queries or missing indexes

### 4. Latency Spike
**Description**: Queries with unusually high execution times  
**Detection**: Identifies queries with abnormally long execution times  
**Features**: Execution time, CPU time, CPU per row metrics  
**Use Case**: Detect performance degradation or resource contention

### 5. Query Failure
**Description**: Queries that fail with error codes  
**Detection**: Identifies queries that fail during execution  
**Features**: Success status, error flags, execution metrics  
**Use Case**: Detect systematic query failures or data integrity issues

## API Endpoints

### Individual Predictions

#### Schema Drift Detection
```http
POST /predict/schema-drift
```

**Request Body**:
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

#### Empty Result Detection
```http
POST /predict/empty-result
```

**Request Body**:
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

#### Heavy Scan Detection
```http
POST /predict/heavy-scan
```

#### Latency Spike Detection
```http
POST /predict/latency-spike
```

#### Query Failure Detection
```http
POST /predict/query-failure
```

### Batch Predictions

All individual endpoints have corresponding batch endpoints that accept CSV files:

- `POST /predict/schema-drift/batch`
- `POST /predict/empty-result/batch`
- `POST /predict/heavy-scan/batch`
- `POST /predict/latency-spike/batch`
- `POST /predict/query-failure/batch`

## Feature Engineering

### Base Features (All Models)
- `execution_time_sec`: Query execution time in seconds
- `rows_returned`: Number of rows returned
- `rows_scanned`: Number of rows scanned
- `io_bytes`: I/O bytes processed
- `cpu_time_ms`: CPU time in milliseconds
- `scan_efficiency`: rows_returned / rows_scanned
- `io_per_row`: io_bytes / rows_returned
- `cpu_per_row`: cpu_time_ms / rows_returned
- `rows_vs_expected_ratio`: rows_returned / expected_rows
- `partition_usage_pct`: Partition usage percentage
- `query_type_encoded`: Encoded query type (0=INSERT, 1=SELECT, 2=UPDATE)
- `user_type_encoded`: Encoded user type
- `hour_of_day`: Hour of day (0-23)
- `day_of_week`: Day of week (0-6)

### Model-Specific Features

#### Schema Drift Model
- `schema_version_encoded`: Encoded schema version
- `is_success`: Success flag (0/1)

#### Empty Result Model
- `is_success`: Success flag (0/1)
- `has_error`: Error flag (0/1)

#### Heavy Scan Model
- Uses base features only

#### Latency Spike Model
- Uses base features only

#### Query Failure Model
- `is_success`: Success flag (0/1)
- `has_error`: Error flag (0/1)

## Encoding Mappings

### Query Types
- `INSERT`: 0
- `SELECT`: 1
- `UPDATE`: 2

### User Types
- `api_user`: 0
- `etl_user`: 1
- `finance_job`: 2
- `ingest_bot`: 3
- `system_user`: 4

### Schema Versions
- `v12`: 0
- `v13`: 1

## Model Performance

The models were trained on synthetic data with the following performance:

| Model | F1-Score | Precision | Recall | Test Accuracy |
|-------|----------|-----------|--------|---------------|
| Schema Drift | 0.000 | 0.000 | 0.000 | 0.910 |
| Empty Result | 0.500 | 0.333 | 1.000 | 0.960 |
| Heavy Scan | 0.400 | 0.250 | 1.000 | 0.970 |
| Latency Spike | 0.000 | 0.000 | 0.000 | 0.950 |
| Query Failure | 0.000 | 0.000 | 0.000 | 0.940 |

## Response Format

All prediction endpoints return:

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

## Usage Examples

### Python Example

```python
import requests

# Test schema drift detection
data = {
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

response = requests.post("http://localhost:8000/predict/schema-drift", json=data)
result = response.json()
print(f"Prediction: {result['prediction']}")
print(f"Anomaly Score: {result['anomaly_score']}")
```

### cURL Example

```bash
curl -X POST "http://localhost:8000/predict/empty-result" \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

## Training Data

The models were trained using the `synthetic_query_anomalies.csv` dataset which contains:

- **500 query records** with various anomaly types
- **6 anomaly categories**: Normal, Schema Drift, Empty Result, Heavy Scan, Latency Spike, Query Failure
- **Realistic query metrics** including execution time, resource usage, and performance indicators

## Model Files

The following model files are created during training:

- `models/schema_drift_model.pkl` - Schema drift detection model
- `models/schema_drift_scaler.pkl` - Feature scaler for schema drift
- `models/empty_result_model.pkl` - Empty result detection model
- `models/empty_result_scaler.pkl` - Feature scaler for empty result
- `models/heavy_scan_model.pkl` - Heavy scan detection model
- `models/heavy_scan_scaler.pkl` - Feature scaler for heavy scan
- `models/latency_spike_model.pkl` - Latency spike detection model
- `models/latency_spike_scaler.pkl` - Feature scaler for latency spike
- `models/query_failure_model.pkl` - Query failure detection model
- `models/query_failure_scaler.pkl` - Feature scaler for query failure

## Integration

The query anomaly detection system is fully integrated with the existing Multi-Model Anomaly Detection API:

- **Unified API**: All endpoints are available under the same base URL
- **Consistent Response Format**: Same response structure as other anomaly detection models
- **Batch Processing**: Support for CSV file uploads for bulk analysis
- **Health Monitoring**: Included in the health check endpoint
- **Model Management**: Integrated with the model information endpoints

## Monitoring and Alerting

The system can be used for:

- **Real-time Monitoring**: Detect anomalies as queries execute
- **Performance Analysis**: Identify queries that need optimization
- **Data Quality Monitoring**: Detect issues with data or queries
- **System Health**: Monitor overall database performance
- **Alerting**: Trigger alerts when anomalies are detected

## Future Enhancements

Potential improvements for the query anomaly detection system:

1. **Additional Anomaly Types**: Support for more specific anomaly patterns
2. **Temporal Analysis**: Time-series analysis for trend detection
3. **Adaptive Thresholds**: Dynamic threshold adjustment based on historical data
4. **Root Cause Analysis**: Automated analysis of anomaly causes
5. **Integration**: Better integration with database monitoring tools
6. **Visualization**: Dashboard for anomaly visualization and analysis

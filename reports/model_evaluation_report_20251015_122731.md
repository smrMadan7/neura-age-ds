# Model Evaluation Report
Generated: 2025-10-15 12:27:31

## Performance Summary

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Notes |
|-------|----------|-----------|--------|----------|---------|-------|
| Threshold Breach | 0.5000 | 0.0000 | 0.0000 | 0.0000 | N/A | Detects volume/count anomalies in record counts |
| Out-of-Range Values | 0.6667 | 0.2857 | 0.2857 | 0.2857 | 0.4782608695652174 | Detects sensor/value range violations |
| Null Values Spike | 0.9000 | 0.0000 | 0.0000 | 0.0000 | N/A | Detects data quality issues (null/missing spikes) |

## Metrics Explanation

- **Accuracy**: Overall correctness (TP+TN)/(Total)
- **Precision**: Of predicted anomalies, how many were correct? TP/(TP+FP)
- **Recall**: Of actual anomalies, how many did we catch? TP/(TP+FN)
- **F1 Score**: Harmonic mean of Precision and Recall
- **ROC-AUC**: Area under the ROC curve (discrimination ability)

## Model Files

1. **Threshold Breach Model**
   - Model: `models/threshold_breach_model.pkl`
   - Scaler: `models/threshold_breach_scaler.pkl`
   
2. **Out-of-Range Values Model**
   - Model: `models/outofrange_values_model.pkl`
   - Scaler: `models/outofrange_values_scaler.pkl`
   
3. **Null Values Spike Model**
   - Model: `models/null_spike_model.pkl`
   - Scaler: `models/null_spike_scaler.pkl`

## Usage in Production

Load models using:
```python
import joblib

# Load model and scaler
model = joblib.load("models/threshold_breach_model.pkl")
scaler = joblib.load("models/threshold_breach_scaler.pkl")

# Prepare features and predict
X_scaled = scaler.transform(X)
predictions = model.predict(X_scaled)
anomaly_scores = -model.decision_function(X_scaled)
```

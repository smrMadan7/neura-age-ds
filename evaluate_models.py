"""
Evaluate all trained Isolation Forest models and generate performance reports.
Creates a comparison table with Accuracy, Precision, Recall, F1, and ROC-AUC scores.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import joblib
import os
from datetime import datetime

# Create reports directory if it doesn't exist
os.makedirs("reports", exist_ok=True)

print("="*80)
print("EVALUATING ISOLATION FOREST MODELS")
print("="*80)

# Load metadata
metadata = joblib.load("models/model_metadata.pkl")

# Store results
evaluation_results = []

# ============================================================================
# 1. EVALUATE THRESHOLD BREACH MODEL
# ============================================================================
print("\n[1/3] Evaluating Threshold Breach Model...")
print("-"*80)

# Load model and scaler
model_threshold = joblib.load("models/threshold_breach_model.pkl")
scaler_threshold = joblib.load("models/threshold_breach_scaler.pkl")

# Load data
threshold_df = pd.read_csv("data/1-Month_Threshold_Breach_Data.csv", parse_dates=["date"])

# Prepare features
threshold_features = metadata['threshold_breach']['features']
X_threshold = threshold_df[threshold_features].fillna(threshold_df[threshold_features].mean())
X_threshold_scaled = scaler_threshold.transform(X_threshold)

# Get predictions
y_true_threshold = threshold_df['is_anomaly']
y_pred_threshold = model_threshold.predict(X_threshold_scaled)
y_pred_threshold_binary = (y_pred_threshold == -1).astype(int)  # Convert -1 to 1 (anomaly)

# Get anomaly scores for ROC-AUC
y_scores_threshold = -model_threshold.decision_function(X_threshold_scaled)

# Calculate metrics
accuracy = accuracy_score(y_true_threshold, y_pred_threshold_binary)
precision = precision_score(y_true_threshold, y_pred_threshold_binary, zero_division=0)
recall = recall_score(y_true_threshold, y_pred_threshold_binary, zero_division=0)
f1 = f1_score(y_true_threshold, y_pred_threshold_binary, zero_division=0)

# ROC-AUC (only if we have both classes)
try:
    if len(np.unique(y_true_threshold)) > 1:
        roc_auc = roc_auc_score(y_true_threshold, y_scores_threshold)
    else:
        roc_auc = None
except:
    roc_auc = None

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
if roc_auc:
    print(f"ROC-AUC:   {roc_auc:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_true_threshold, y_pred_threshold_binary)
print("\nConfusion Matrix:")
print(f"TN: {cm[0,0]}  FP: {cm[0,1]}")
print(f"FN: {cm[1,0]}  TP: {cm[1,1]}")

evaluation_results.append({
    'Model': 'Threshold Breach',
    'Accuracy': accuracy,
    'Precision': precision,
    'Recall': recall,
    'F1 Score': f1,
    'ROC-AUC': roc_auc if roc_auc else 'N/A',
    'Notes': 'Detects volume/count anomalies in record counts'
})

# ============================================================================
# 2. EVALUATE OUT-OF-RANGE VALUES MODEL
# ============================================================================
print("\n[2/3] Evaluating Out-of-Range Values Model...")
print("-"*80)

# Load model and scaler
model_outofrange = joblib.load("models/outofrange_values_model.pkl")
scaler_outofrange = joblib.load("models/outofrange_values_scaler.pkl")

# Load data
outofrange_df = pd.read_csv("data/1-Month_Out-of-Range_Values_Data.csv", parse_dates=["date"])

# Prepare features
outofrange_features = metadata['outofrange_values']['features']
X_outofrange = outofrange_df[outofrange_features].fillna(outofrange_df[outofrange_features].mean())
X_outofrange_scaled = scaler_outofrange.transform(X_outofrange)

# Get predictions
y_true_outofrange = outofrange_df['is_anomaly']
y_pred_outofrange = model_outofrange.predict(X_outofrange_scaled)
y_pred_outofrange_binary = (y_pred_outofrange == -1).astype(int)

# Get anomaly scores
y_scores_outofrange = -model_outofrange.decision_function(X_outofrange_scaled)

# Calculate metrics
accuracy = accuracy_score(y_true_outofrange, y_pred_outofrange_binary)
precision = precision_score(y_true_outofrange, y_pred_outofrange_binary, zero_division=0)
recall = recall_score(y_true_outofrange, y_pred_outofrange_binary, zero_division=0)
f1 = f1_score(y_true_outofrange, y_pred_outofrange_binary, zero_division=0)

# ROC-AUC
try:
    if len(np.unique(y_true_outofrange)) > 1:
        roc_auc = roc_auc_score(y_true_outofrange, y_scores_outofrange)
    else:
        roc_auc = None
except:
    roc_auc = None

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
if roc_auc:
    print(f"ROC-AUC:   {roc_auc:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_true_outofrange, y_pred_outofrange_binary)
print("\nConfusion Matrix:")
print(f"TN: {cm[0,0]}  FP: {cm[0,1]}")
print(f"FN: {cm[1,0]}  TP: {cm[1,1]}")

evaluation_results.append({
    'Model': 'Out-of-Range Values',
    'Accuracy': accuracy,
    'Precision': precision,
    'Recall': recall,
    'F1 Score': f1,
    'ROC-AUC': roc_auc if roc_auc else 'N/A',
    'Notes': 'Detects sensor/value range violations'
})

# ============================================================================
# 3. EVALUATE NULL VALUES SPIKE MODEL
# ============================================================================
print("\n[3/3] Evaluating Null Values Spike Model...")
print("-"*80)

# Load model and scaler
model_null = joblib.load("models/null_spike_model.pkl")
scaler_null = joblib.load("models/null_spike_scaler.pkl")

# Load data
null_df = pd.read_csv("data/1-Month_Null_Missing_Spike_Data.csv", parse_dates=["date"])

# Prepare features
null_features = metadata['null_spike']['features']
X_null = null_df[null_features].fillna(0)
X_null_scaled = scaler_null.transform(X_null)

# Get predictions
y_true_null = null_df['is_anomaly']
y_pred_null = model_null.predict(X_null_scaled)
y_pred_null_binary = (y_pred_null == -1).astype(int)

# Get anomaly scores
y_scores_null = -model_null.decision_function(X_null_scaled)

# Calculate metrics
accuracy = accuracy_score(y_true_null, y_pred_null_binary)
precision = precision_score(y_true_null, y_pred_null_binary, zero_division=0)
recall = recall_score(y_true_null, y_pred_null_binary, zero_division=0)
f1 = f1_score(y_true_null, y_pred_null_binary, zero_division=0)

# ROC-AUC
try:
    if len(np.unique(y_true_null)) > 1:
        roc_auc = roc_auc_score(y_true_null, y_scores_null)
    else:
        roc_auc = None
except:
    roc_auc = None

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
if roc_auc:
    print(f"ROC-AUC:   {roc_auc:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_true_null, y_pred_null_binary)
print("\nConfusion Matrix:")
print(f"TN: {cm[0,0]}  FP: {cm[0,1]}")
print(f"FN: {cm[1,0]}  TP: {cm[1,1]}")

evaluation_results.append({
    'Model': 'Null Values Spike',
    'Accuracy': accuracy,
    'Precision': precision,
    'Recall': recall,
    'F1 Score': f1,
    'ROC-AUC': roc_auc if roc_auc else 'N/A',
    'Notes': 'Detects data quality issues (null/missing spikes)'
})

# ============================================================================
# GENERATE COMPARISON REPORT
# ============================================================================
print("\n" + "="*80)
print("MODEL COMPARISON REPORT")
print("="*80)

results_df = pd.DataFrame(evaluation_results)

# Format numeric columns
numeric_cols = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
for col in numeric_cols:
    results_df[col] = results_df[col].apply(lambda x: f"{x:.4f}")

print("\n")
print(results_df.to_string(index=False))

# Save to CSV
report_path = f"reports/model_evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
results_df.to_csv(report_path, index=False)
print(f"\n✓ Report saved to: {report_path}")

# Generate detailed report with markdown
markdown_report = f"""# Model Evaluation Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Performance Summary

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Notes |
|-------|----------|-----------|--------|----------|---------|-------|
"""

for _, row in results_df.iterrows():
    markdown_report += f"| {row['Model']} | {row['Accuracy']} | {row['Precision']} | {row['Recall']} | {row['F1 Score']} | {row['ROC-AUC']} | {row['Notes']} |\n"

markdown_report += """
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
"""

markdown_path = f"reports/model_evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
with open(markdown_path, 'w') as f:
    f.write(markdown_report)
print(f"✓ Markdown report saved to: {markdown_path}")

print("\n" + "="*80)
print("✅ EVALUATION COMPLETE")
print("="*80)


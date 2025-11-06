"""
Test script for Query Anomaly Detection API endpoints
Tests all 5 query anomaly detection models with sample data
"""

import requests
import json
import pandas as pd
import numpy as np
from datetime import datetime

# API base URL
BASE_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint"""
    print("Testing health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    return response.status_code == 200

def test_schema_drift():
    """Test schema drift detection"""
    print("\n" + "="*50)
    print("Testing Schema Drift Detection")
    print("="*50)
    
    # Sample data for schema drift (using v13 instead of v12)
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
        "query_type_encoded": 1,  # SELECT
        "user_type_encoded": 2,   # api_user
        "hour_of_day": 14,
        "day_of_week": 2,
        "schema_version_encoded": 1,  # v13 (anomalous)
        "is_success": 1
    }
    
    response = requests.post(f"{BASE_URL}/predict/schema-drift", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    return response.status_code == 200

def test_empty_result():
    """Test empty result detection"""
    print("\n" + "="*50)
    print("Testing Empty Result Detection")
    print("="*50)
    
    # Sample data for empty result
    data = {
        "execution_time_sec": 45.2,
        "rows_returned": 0,  # Empty result
        "rows_scanned": 750000,
        "io_bytes": 18000000,
        "cpu_time_ms": 12000,
        "scan_efficiency": 0.0,
        "io_per_row": 0.0,
        "cpu_per_row": 0.0,
        "rows_vs_expected_ratio": 0.0,
        "partition_usage_pct": 85.0,
        "query_type_encoded": 1,  # SELECT
        "user_type_encoded": 0,   # finance_job
        "hour_of_day": 10,
        "day_of_week": 1,
        "is_success": 1,
        "has_error": 0
    }
    
    response = requests.post(f"{BASE_URL}/predict/empty-result", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    return response.status_code == 200

def test_heavy_scan():
    """Test heavy scan detection"""
    print("\n" + "="*50)
    print("Testing Heavy Scan Detection")
    print("="*50)
    
    # Sample data for heavy scan (excessive data scanning)
    data = {
        "execution_time_sec": 60.0,
        "rows_returned": 5000,
        "rows_scanned": 5000000,  # Very high scan
        "io_bytes": 50000000,
        "cpu_time_ms": 15000,
        "scan_efficiency": 0.001,  # Very low efficiency
        "io_per_row": 10000.0,
        "cpu_per_row": 3.0,
        "rows_vs_expected_ratio": 0.5,
        "partition_usage_pct": 95.0,  # High partition usage
        "query_type_encoded": 1,  # SELECT
        "user_type_encoded": 3,   # ingest_bot
        "hour_of_day": 16,
        "day_of_week": 3
    }
    
    response = requests.post(f"{BASE_URL}/predict/heavy-scan", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    return response.status_code == 200

def test_latency_spike():
    """Test latency spike detection"""
    print("\n" + "="*50)
    print("Testing Latency Spike Detection")
    print("="*50)
    
    # Sample data for latency spike (very high execution time)
    data = {
        "execution_time_sec": 300.0,  # 5 minutes - very high
        "rows_returned": 10000,
        "rows_scanned": 800000,
        "io_bytes": 25000000,
        "cpu_time_ms": 45000,  # Very high CPU time
        "scan_efficiency": 0.0125,
        "io_per_row": 2500.0,
        "cpu_per_row": 4.5,  # High CPU per row
        "rows_vs_expected_ratio": 0.8,
        "partition_usage_pct": 80.0,
        "query_type_encoded": 1,  # SELECT
        "user_type_encoded": 1,   # etl_user
        "hour_of_day": 9,
        "day_of_week": 4
    }
    
    response = requests.post(f"{BASE_URL}/predict/latency-spike", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    return response.status_code == 200

def test_query_failure():
    """Test query failure detection"""
    print("\n" + "="*50)
    print("Testing Query Failure Detection")
    print("="*50)
    
    # Sample data for query failure
    data = {
        "execution_time_sec": 15.0,
        "rows_returned": 0,
        "rows_scanned": 100000,
        "io_bytes": 5000000,
        "cpu_time_ms": 3000,
        "scan_efficiency": 0.0,
        "io_per_row": 0.0,
        "cpu_per_row": 0.0,
        "rows_vs_expected_ratio": 0.0,
        "partition_usage_pct": 60.0,
        "query_type_encoded": 1,  # SELECT
        "user_type_encoded": 0,   # finance_job
        "hour_of_day": 11,
        "day_of_week": 2,
        "is_success": 0,  # Failed
        "has_error": 1    # Has error
    }
    
    response = requests.post(f"{BASE_URL}/predict/query-failure", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    return response.status_code == 200

def test_batch_prediction():
    """Test batch prediction with sample CSV data"""
    print("\n" + "="*50)
    print("Testing Batch Prediction")
    print("="*50)
    
    # Create sample CSV data
    sample_data = {
        'execution_time_sec': [35.5, 45.2, 60.0, 300.0, 15.0],
        'rows_returned': [8500, 0, 5000, 10000, 0],
        'rows_scanned': [450000, 750000, 5000000, 800000, 100000],
        'io_bytes': [12000000, 18000000, 50000000, 25000000, 5000000],
        'cpu_time_ms': [8500, 12000, 15000, 45000, 3000],
        'scan_efficiency': [0.019, 0.0, 0.001, 0.0125, 0.0],
        'io_per_row': [1411.76, 0.0, 10000.0, 2500.0, 0.0],
        'cpu_per_row': [1.0, 0.0, 3.0, 4.5, 0.0],
        'rows_vs_expected_ratio': [0.85, 0.0, 0.5, 0.8, 0.0],
        'partition_usage_pct': [75.5, 85.0, 95.0, 80.0, 60.0],
        'query_type_encoded': [1, 1, 1, 1, 1],
        'user_type_encoded': [2, 0, 3, 1, 0],
        'hour_of_day': [14, 10, 16, 9, 11],
        'day_of_week': [2, 1, 3, 4, 2],
        'schema_version_encoded': [1, 0, 0, 0, 0],
        'is_success': [1, 1, 1, 1, 0],
        'has_error': [0, 0, 0, 0, 1]
    }
    
    df = pd.DataFrame(sample_data)
    
    # Test schema drift batch prediction
    print("Testing Schema Drift Batch Prediction...")
    csv_content = df.to_csv(index=False)
    
    files = {'file': ('test_data.csv', csv_content, 'text/csv')}
    response = requests.post(f"{BASE_URL}/predict/schema-drift/batch", files=files)
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Total records: {result['total_records']}")
        print(f"Anomalies detected: {result['total_anomalies']}")
        print(f"Anomaly rate: {result['anomaly_rate']:.2%}")
    else:
        print(f"Error: {response.text}")
    
    return response.status_code == 200

def test_model_info():
    """Test model information endpoint"""
    print("\n" + "="*50)
    print("Testing Model Information")
    print("="*50)
    
    response = requests.get(f"{BASE_URL}/models/info")
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        models = response.json()
        print(f"Total models: {len(models)}")
        for model in models:
            print(f"  - {model['model_name']}: {model['status']} ({len(model['features'])} features)")
    else:
        print(f"Error: {response.text}")
    
    return response.status_code == 200

def main():
    """Run all tests"""
    print("="*80)
    print("QUERY ANOMALY DETECTION API TEST SUITE")
    print("="*80)
    
    tests = [
        ("Health Check", test_health),
        ("Schema Drift Detection", test_schema_drift),
        ("Empty Result Detection", test_empty_result),
        ("Heavy Scan Detection", test_heavy_scan),
        ("Latency Spike Detection", test_latency_spike),
        ("Query Failure Detection", test_query_failure),
        ("Batch Prediction", test_batch_prediction),
        ("Model Information", test_model_info)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
            print(f"\n✓ {test_name}: {'PASSED' if result else 'FAILED'}")
        except Exception as e:
            results.append((test_name, False))
            print(f"\n✗ {test_name}: FAILED - {str(e)}")
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{test_name:25} | {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("\n🎉 All tests passed! Query anomaly detection is working correctly.")
    else:
        print(f"\n⚠️  {total-passed} test(s) failed. Please check the API server and models.")

if __name__ == "__main__":
    main()

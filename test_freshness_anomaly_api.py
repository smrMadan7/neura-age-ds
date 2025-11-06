"""
Test script for Freshness Anomaly Detection API
"""

import requests
import json
import pandas as pd
from datetime import datetime

BASE_URL = "http://localhost:8000"

def test_health_check():
    """Test health check endpoint"""
    print("\n" + "="*80)
    print("Testing health endpoint...")
    print("-"*80)
    
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    
    if response.status_code == 200:
        print("✓ Health Check: PASSED")
        return True
    else:
        print("✗ Health Check: FAILED")
        return False

def test_freshness_anomaly_detection():
    """Test freshness anomaly detection endpoint"""
    print("\n" + "="*80)
    print("Testing Freshness Anomaly Detection")
    print("-"*80)
    
    # Test data for different anomaly types
    test_cases = [
        {
            "name": "Normal Update",
            "data": {
                "delay_hours": 0.5,
                "has_update": 1,
                "expected_hour": 10,
                "expected_dayofweek": 1,
                "expected_is_weekend": 0,
                "hour_diff": 0,
                "dayofweek_diff": 0,
                "time_diff_hours": 0.5,
                "delay_mean_3h": 0.4,
                "delay_std_3h": 0.1,
                "delay_max_3h": 0.6,
                "time_since_last_expected": 1.0,
                "time_since_last_actual": 1.0,
                "is_irregular_frequency": 0,
                "frequency_gap": 0.0,
                "is_stuck": 0,
                "is_delayed": 0,
                "is_severely_delayed": 0,
                "is_missed": 0
            }
        },
        {
            "name": "Delayed Update",
            "data": {
                "delay_hours": 5.5,
                "has_update": 1,
                "expected_hour": 10,
                "expected_dayofweek": 1,
                "expected_is_weekend": 0,
                "hour_diff": 5,
                "dayofweek_diff": 0,
                "time_diff_hours": 5.5,
                "delay_mean_3h": 4.0,
                "delay_std_3h": 1.5,
                "delay_max_3h": 6.0,
                "time_since_last_expected": 1.0,
                "time_since_last_actual": 1.0,
                "is_irregular_frequency": 0,
                "frequency_gap": 0.0,
                "is_stuck": 0,
                "is_delayed": 1,
                "is_severely_delayed": 1,
                "is_missed": 0
            }
        },
        {
            "name": "Missed Update",
            "data": {
                "delay_hours": 999.0,
                "has_update": 0,
                "expected_hour": 10,
                "expected_dayofweek": 1,
                "expected_is_weekend": 0,
                "hour_diff": 0,
                "dayofweek_diff": 0,
                "time_diff_hours": 999.0,
                "delay_mean_3h": 500.0,
                "delay_std_3h": 200.0,
                "delay_max_3h": 999.0,
                "time_since_last_expected": 1.0,
                "time_since_last_actual": 0.0,
                "is_irregular_frequency": 0,
                "frequency_gap": 0.0,
                "is_stuck": 0,
                "is_delayed": 0,
                "is_severely_delayed": 0,
                "is_missed": 1
            }
        },
        {
            "name": "Stuck Ingestion",
            "data": {
                "delay_hours": 0.8,
                "has_update": 1,
                "expected_hour": 10,
                "expected_dayofweek": 1,
                "expected_is_weekend": 0,
                "hour_diff": 0,
                "dayofweek_diff": 0,
                "time_diff_hours": 0.8,
                "delay_mean_3h": 0.7,
                "delay_std_3h": 0.1,
                "delay_max_3h": 0.9,
                "time_since_last_expected": 1.0,
                "time_since_last_actual": 1.0,
                "is_irregular_frequency": 0,
                "frequency_gap": 0.0,
                "is_stuck": 1,
                "is_delayed": 0,
                "is_severely_delayed": 0,
                "is_missed": 0
            }
        },
        {
            "name": "Irregular Frequency",
            "data": {
                "delay_hours": 24.0,
                "has_update": 1,
                "expected_hour": 10,
                "expected_dayofweek": 1,
                "expected_is_weekend": 0,
                "hour_diff": 14,
                "dayofweek_diff": 1,
                "time_diff_hours": 24.0,
                "delay_mean_3h": 20.0,
                "delay_std_3h": 5.0,
                "delay_max_3h": 24.0,
                "time_since_last_expected": 24.0,
                "time_since_last_actual": 24.0,
                "is_irregular_frequency": 1,
                "frequency_gap": 23.0,
                "is_stuck": 0,
                "is_delayed": 1,
                "is_severely_delayed": 1,
                "is_missed": 0
            }
        }
    ]
    
    for test_case in test_cases:
        print(f"\nTesting: {test_case['name']}")
        print("-" * 50)
        
        try:
            response = requests.post(
                f"{BASE_URL}/predict/freshness-anomaly",
                json=test_case['data']
            )
            
            print(f"Status: {response.status_code}")
            
            if response.status_code == 200:
                result = response.json()
                print(f"Prediction: {result.get('prediction')}")
                print(f"Anomaly Type: {result.get('anomaly_type')}")
                print(f"Anomaly Score: {result.get('anomaly_score', 0):.4f}")
                print(f"Confidence: {result.get('confidence', 0):.4f}")
                print(f"✓ {test_case['name']}: PASSED")
            else:
                print(f"Response: {response.text}")
                print(f"✗ {test_case['name']}: FAILED")
                
        except Exception as e:
            print(f"✗ {test_case['name']}: FAILED - {str(e)}")

def test_batch_prediction():
    """Test batch prediction endpoint"""
    print("\n" + "="*80)
    print("Testing Batch Prediction")
    print("-"*80)
    
    # Create sample test data
    test_data = pd.DataFrame({
        'delay_hours': [0.5, 5.5, 999.0, 0.8, 24.0],
        'has_update': [1, 1, 0, 1, 1],
        'expected_hour': [10, 10, 10, 10, 10],
        'expected_dayofweek': [1, 1, 1, 1, 1],
        'expected_is_weekend': [0, 0, 0, 0, 0],
        'hour_diff': [0, 5, 0, 0, 14],
        'dayofweek_diff': [0, 0, 0, 0, 1],
        'time_diff_hours': [0.5, 5.5, 999.0, 0.8, 24.0],
        'delay_mean_3h': [0.4, 4.0, 500.0, 0.7, 20.0],
        'delay_std_3h': [0.1, 1.5, 200.0, 0.1, 5.0],
        'delay_max_3h': [0.6, 6.0, 999.0, 0.9, 24.0],
        'time_since_last_expected': [1.0, 1.0, 1.0, 1.0, 24.0],
        'time_since_last_actual': [1.0, 1.0, 0.0, 1.0, 24.0],
        'is_irregular_frequency': [0, 0, 0, 0, 1],
        'frequency_gap': [0.0, 0.0, 0.0, 0.0, 23.0],
        'is_stuck': [0, 0, 0, 1, 0],
        'is_delayed': [0, 1, 0, 0, 1],
        'is_severely_delayed': [0, 1, 0, 0, 1],
        'is_missed': [0, 0, 1, 0, 0]
    })
    
    # Save to CSV
    test_data.to_csv('test_freshness_batch.csv', index=False)
    
    try:
        with open('test_freshness_batch.csv', 'rb') as f:
            files = {'file': ('test_freshness_batch.csv', f, 'text/csv')}
            response = requests.post(
                f"{BASE_URL}/predict/freshness-anomaly/batch",
                files=files
            )
        
        print(f"Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Total Records: {result.get('total_records')}")
            print(f"Anomalies Detected: {result.get('anomalies_detected')}")
            print(f"Anomaly Rate: {result.get('anomaly_rate')}")
            print(f"Anomaly Types: {json.dumps(result.get('anomaly_types', {}), indent=2)}")
            print("✓ Batch Prediction: PASSED")
        else:
            print(f"Response: {response.text}")
            print("✗ Batch Prediction: FAILED")
            
    except Exception as e:
        print(f"✗ Batch Prediction: FAILED - {str(e)}")
    finally:
        # Clean up
        import os
        if os.path.exists('test_freshness_batch.csv'):
            os.remove('test_freshness_batch.csv')

def main():
    """Run all tests"""
    print("="*80)
    print("FRESHNESS ANOMALY DETECTION API TEST SUITE")
    print("="*80)
    
    # Test health check
    if not test_health_check():
        print("\n⚠️  API is not healthy. Please check the server.")
        return
    
    # Test freshness anomaly detection
    test_freshness_anomaly_detection()
    
    # Test batch prediction
    test_batch_prediction()
    
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    print("All tests completed. Check output above for results.")

if __name__ == "__main__":
    main()

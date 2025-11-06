import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

n = 8000
np.random.seed(42)

anom_types = ["Latency Spike", "Empty Result", "Heavy Scan", "Query Failure", "Schema Drift", "Normal"]
weights = [0.10, 0.10, 0.10, 0.10, 0.10, 0.50]

data = []
start_time = datetime(2025,1,1)

for i in range(n):
    anomaly = np.random.choice(anom_types, p=weights)
    timestamp = start_time + timedelta(minutes=i)
    
    execution_time = np.random.normal(500,100)
    rows_returned = abs(int(np.random.normal(10000,2000)))
    scanned_rows = rows_returned + np.random.randint(0,5000)
    status="SUCCESS"
    error=""

    if anomaly=="Latency Spike":
        execution_time=np.random.uniform(5000,15000)
    elif anomaly=="Empty Result":
        rows_returned=0; execution_time=np.random.uniform(100,1000)
    elif anomaly=="Heavy Scan":
        scanned_rows=np.random.uniform(5e6,50e6); execution_time=np.random.uniform(2000,8000)
    elif anomaly=="Query Failure":
        status="FAILED"; error=random.choice(["Timeout","Syntax Error","Connection Lost","Out of Memory"]); rows_returned=0; execution_time=np.random.uniform(0,2000)
    elif anomaly=="Schema Drift":
        status="FAILED"; error=random.choice(["Column not found","Type mismatch","Invalid schema"]); rows_returned=0; execution_time=np.random.uniform(0,1500)

    data.append([i+1, timestamp, random.choice(["SELECT","INSERT","UPDATE","DELETE"]), f"table_{random.randint(1,20)}", max(0,execution_time), max(0,rows_returned), max(0,int(scanned_rows)), status, error, anomaly if anomaly!="Normal" else "None"])

df = pd.DataFrame(data, columns=["query_id","timestamp","query_type","table_name","execution_time_ms","rows_returned","scanned_rows","status","error_message","anomaly_type"])

file_path="./sql_query_anomaly_dataset.csv"
df.to_csv(file_path,index=False)

file_path

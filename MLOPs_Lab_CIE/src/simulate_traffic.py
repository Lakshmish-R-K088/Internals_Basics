import pandas as pd
import requests
import time

def send_traffic():
    train_df = pd.read_csv('data/training_data.csv')
    new_df = pd.read_csv('data/new_data.csv')
    
    # 30 Normal requests (we repeat some training data to get 30)
    normal_data = train_df.sample(n=30, replace=True, random_state=42)
    
    # 20 Drifted requests (we use the new data)
    drifted_data = new_df.sample(n=20, replace=True, random_state=42)
    
    combined_data = pd.concat([normal_data, drifted_data])
    
    print("Simulating traffic (50 requests)...")
    for _, row in combined_data.iterrows():
        payload = {
            "panel_area_sqm": row['panel_area_sqm'],
            "sunlight_hours": row['sunlight_hours'],
            "cloud_cover_pct": row['cloud_cover_pct'],
            "panel_age_years": row['panel_age_years']
        }
        requests.post("http://localhost:8500/infer", json=payload)
    print("✅ Traffic simulation complete!")

if __name__ == '__main__':
    send_traffic()
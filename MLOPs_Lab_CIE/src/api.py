from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import uvicorn
import json
import os
from datetime import datetime

app = FastAPI()

os.makedirs("logs", exist_ok=True)

try:
    with open("models/best_model.pkl", "rb") as f:
        model = pickle.load(f)
except Exception as e:
    model = None

class SolarFeatures(BaseModel):
    # Removed strict upper bounds so the drifted data doesn't get rejected (HTTP 422)
    panel_area_sqm: float
    sunlight_hours: float
    cloud_cover_pct: float
    panel_age_years: float

@app.get("/health")
def health():
    return {"status": "running", "model": "Ridge", "version": "1.0"}

@app.post("/infer")
def infer(features: SolarFeatures):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    X = [[
        features.panel_area_sqm,
        features.sunlight_hours,
        features.cloud_cover_pct,
        features.panel_age_years
    ]]
    
    pred = round(model.predict(X)[0], 2)
    
    # Task 4 Requirement: Log every prediction
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "input": features.dict(),
        "prediction": pred
    }
    
    with open("logs/predictions.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")
        
    return {"prediction": pred}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8500)
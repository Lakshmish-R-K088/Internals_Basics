import pandas as pd
import json
import mlflow
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score, mean_absolute_percentage_error

# 1. Load Data
df = pd.read_csv('data/training_data.csv')
X = df[['panel_area_sqm', 'sunlight_hours', 'cloud_cover_pct', 'panel_age_years']]
y = df['power_output_kwh']

# 2. Strict Train/Test Split (as per instructions)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Setup MLflow Experiment
experiment_name = "solaredge-power-output-kwh"
mlflow.set_experiment(experiment_name)

models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge()
}

results_list = []

# 4. Train, Evaluate, and Track
for name, model in models.items():
    with mlflow.start_run(run_name=name):
        # Set required tag
        mlflow.set_tag("domain", "solar_energy")
        
        # Train model
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        # Calculate metrics
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        mape = float(mean_absolute_percentage_error(y_test, preds))
        
        # Log to MLflow
        mlflow.log_params(model.get_params())
        mlflow.log_metrics({"mae": mae, "rmse": rmse, "r2": r2, "mape": mape})
        
        # Store for JSON output
        results_list.append({
            "name": name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mape": mape
        })

# 5. Select Best Model (lower RMSE is better)
best_model = min(results_list, key=lambda x: x['rmse'])

# 6. Format and Save Output JSON
output_data = {
    "experiment_name": experiment_name,
    "models": results_list,
    "best_model": best_model['name'],
    "best_metric_name": "rmse",
    "best_metric_value": best_model['rmse']
}

# Ensure results directory exists and save
os.makedirs('results', exist_ok=True)
with open('results/step1_s1.json', 'w') as f:
    json.dump(output_data, f, indent=4)

print("✅ Task 1 Complete! MLflow tracked. Results saved to results/step1_s1.json")
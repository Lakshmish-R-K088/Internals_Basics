import argparse
import pickle
import json
import warnings

# Suppress sklearn version warnings
warnings.filterwarnings('ignore')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--panel_area_sqm', type=float, required=True)
    parser.add_argument('--sunlight_hours', type=float, required=True)
    parser.add_argument('--cloud_cover_pct', type=float, required=True)
    parser.add_argument('--panel_age_years', type=float, required=True)
    args = parser.parse_args()

    # Load the model
    with open('models/best_model.pkl', 'rb') as f:
        model = pickle.load(f)

    # Predict
    features = [[args.panel_area_sqm, args.sunlight_hours, args.cloud_cover_pct, args.panel_age_years]]
    pred = model.predict(features)[0]

    # Format JSON exact to assignment specs
    output = {
        "image_name": "solaredge-predictor",
        "image_tag": "v1",
        "base_image": "python:3.10-slim",
        "test_input": {
            "panel_area_sqm": args.panel_area_sqm,
            "sunlight_hours": args.sunlight_hours,
            "cloud_cover_pct": args.cloud_cover_pct,
            "panel_age_years": args.panel_age_years
        },
        "prediction": round(pred, 2)
    }
    
    print(json.dumps(output, indent=4))

if __name__ == '__main__':
    main()
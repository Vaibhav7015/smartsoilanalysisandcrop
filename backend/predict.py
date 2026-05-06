"""
predict.py — Called by Node.js server to make crop predictions
Usage: python3 predict.py N P K temperature humidity ph rainfall
"""

import sys
import json
import joblib
import numpy as np

def main():
    if len(sys.argv) != 8:
        print(json.dumps({"error": "Expected 7 parameters: N P K temp hum ph rain"}))
        sys.exit(1)

    try:
        params = [float(x) for x in sys.argv[1:]]
    except ValueError as e:
        print(json.dumps({"error": f"Invalid parameter: {e}"}))
        sys.exit(1)

    # Load model
    try:
        model = joblib.load('crop_model.pkl')
        le = joblib.load('label_encoder.pkl')
    except FileNotFoundError:
        print(json.dumps({"error": "Model not found. Run model.py first."}))
        sys.exit(1)

    X = np.array(params).reshape(1, -1)

    # Predict top class
    pred_idx = model.predict(X)[0]
    crop = le.inverse_transform([pred_idx])[0]

    # Get probabilities for all classes
    proba = model.predict_proba(X)[0]
    top_indices = np.argsort(proba)[::-1][:8]

    top8 = [
        {"crop": le.inverse_transform([i])[0], "score": round(float(proba[i]) * 100, 2)}
        for i in top_indices
    ]

    result = {
        "crop": crop,
        "confidence": round(float(proba[pred_idx]) * 100, 2),
        "top8": top8,
        "params": {
            "N": params[0], "P": params[1], "K": params[2],
            "temperature": params[3], "humidity": params[4],
            "ph": params[5], "rainfall": params[6]
        }
    }

    print(json.dumps(result))

if __name__ == '__main__':
    main()
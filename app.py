"""
app.py — Flask web application for Heart Disease Prediction.

Run:
    python app.py
Then open: http://127.0.0.1:5000
"""

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

# ── App Setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')

# Load artefacts once at startup
try:
    model      = joblib.load(os.path.join(MODEL_DIR, 'model.pkl'))
    scaler     = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    features   = joblib.load(os.path.join(MODEL_DIR, 'features.pkl'))
    model_name = joblib.load(os.path.join(MODEL_DIR, 'model_name.pkl'))
    print(f"✅ Model loaded: {model_name}")
except FileNotFoundError:
    raise RuntimeError(
        "Model files not found. Run  `python train_model.py`  first."
    )

# ── Feature Engineering Helper ────────────────────────────────────────────────
def engineer_features(data: dict) -> list:
    """Add derived features and return ordered feature vector."""
    age      = int(data['age'])
    thalach  = int(data['thalach'])
    chol     = int(data['chol'])
    trestbps = int(data['trestbps'])

    data['age_group'] = (
        0 if age <= 40 else
        1 if age <= 50 else
        2 if age <= 60 else 3
    )
    data['high_chol'] = 1 if chol > 240      else 0
    data['high_bp']   = 1 if trestbps > 140  else 0
    data['low_hr']    = 1 if thalach < (220 - age) * 0.85 else 0

    return [float(data[f]) for f in features]


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', model_name=model_name)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        form = request.form.to_dict()

        # Parse & validate inputs
        raw = {
            'age':      int(form['age']),
            'sex':      int(form['sex']),
            'cp':       int(form['cp']),
            'trestbps': int(form['trestbps']),
            'chol':     int(form['chol']),
            'fbs':      int(form['fbs']),
            'restecg':  int(form['restecg']),
            'thalach':  int(form['thalach']),
            'exang':    int(form['exang']),
            'oldpeak':  float(form['oldpeak']),
            'slope':    int(form['slope']),
            'ca':       int(form['ca']),
            'thal':     int(form['thal']),
        }

        vec   = engineer_features(raw)
        vec_df = pd.DataFrame([vec], columns=features)
        vec_s  = scaler.transform(vec_df)

        prediction  = int(model.predict(vec_s)[0])
        probability = float(model.predict_proba(vec_s)[0][1])

        # Risk level
        if probability < 0.35:
            risk_level  = 'Low'
            risk_color  = 'success'
            risk_emoji  = '✅'
        elif probability < 0.65:
            risk_level  = 'Moderate'
            risk_color  = 'warning'
            risk_emoji  = '⚠️'
        else:
            risk_level  = 'High'
            risk_color  = 'danger'
            risk_emoji  = '🚨'

        # Human-readable input summary
        cp_map      = {0:'Typical Angina', 1:'Atypical Angina', 2:'Non-Anginal Pain', 3:'Asymptomatic'}
        restecg_map = {0:'Normal', 1:'ST-T Abnormality', 2:'LV Hypertrophy'}
        slope_map   = {0:'Upsloping', 1:'Flat', 2:'Downsloping'}
        thal_map    = {1:'Normal', 2:'Fixed Defect', 3:'Reversible Defect'}

        summary = {
            'Age':                    raw['age'],
            'Sex':                    'Male' if raw['sex'] == 1 else 'Female',
            'Chest Pain Type':        cp_map.get(raw['cp'], raw['cp']),
            'Resting BP (mm Hg)':     raw['trestbps'],
            'Cholesterol (mg/dl)':    raw['chol'],
            'Fasting Blood Sugar':    'Yes (> 120 mg/dl)' if raw['fbs'] else 'No',
            'Resting ECG':            restecg_map.get(raw['restecg'], raw['restecg']),
            'Max Heart Rate':         raw['thalach'],
            'Exercise Angina':        'Yes' if raw['exang'] else 'No',
            'ST Depression':          raw['oldpeak'],
            'ST Slope':               slope_map.get(raw['slope'], raw['slope']),
            'Major Vessels':          raw['ca'],
            'Thalassemia':            thal_map.get(raw['thal'], raw['thal']),
        }

        return render_template(
            'result.html',
            prediction=prediction,
            probability=round(probability * 100, 1),
            risk_level=risk_level,
            risk_color=risk_color,
            risk_emoji=risk_emoji,
            model_name=model_name,
            summary=summary,
        )

    except (KeyError, ValueError) as exc:
        return render_template('index.html', model_name=model_name,
                               error=f"Input error: {exc}. Please check all fields.")


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """JSON API endpoint for programmatic access."""
    try:
        data = request.get_json(force=True)
        vec   = engineer_features(data)
        vec_df = pd.DataFrame([vec], columns=features)
        vec_s  = scaler.transform(vec_df)
        prediction  = int(model.predict(vec_s)[0])
        probability = float(model.predict_proba(vec_s)[0][1])
        return jsonify({
            'prediction':  prediction,
            'label':       'Disease' if prediction == 1 else 'No Disease',
            'probability': round(probability, 4),
            'model':       model_name,
        })
    except Exception as exc:
        return jsonify({'error': str(exc)}), 400


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

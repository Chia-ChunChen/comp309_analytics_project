# -*- coding: utf-8 -*-
"""
COMP309 Group Project 2 - Flask Prediction Service (HTML Frontend + Postman JSON API)
@author: Group 5
@author: Po-Kai Chao
@author: Chia Chun Chen
@author: Ruifeng Jin
@author: Huiyu (Diana) Ren
@author: Xinya Tang
"""

import os
import sys
import pickle
import traceback
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__, template_folder='templates')

# Load serialized model artifact
path = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
model_path = os.path.join(path, 'bike_best_model.pkl')

with open(model_path, 'rb') as f:
    artifact = pickle.load(f)

model = artifact['model']
model_name = artifact['model_name']
feature_cols = artifact['features']

print(f"Model loaded successfully: {model_name}")
print(f"Expected features: {feature_cols}")


def parse_float(value):
    """Convert form input to float; return np.nan if blank so SimpleImputer handles it."""
    if value is None or str(value).strip() == '':
        return np.nan
    return float(value)


# ---------------------------------------------------------
# Route 1: HTML Frontend Home Page
# ---------------------------------------------------------
@app.route('/', methods=['GET'])
def home():
    return render_template('index.html', model_name=model_name)


# ---------------------------------------------------------
# Route 2: HTML Form Prediction Result Page
# ---------------------------------------------------------
@app.route('/result', methods=['POST'])
def result():
    try:
        input_record = {
            'BIKE_COST': parse_float(request.form.get('BIKE_COST')),
            'BIKE_SPEED': parse_float(request.form.get('BIKE_SPEED')),
            'OCC_HOUR': parse_float(request.form.get('OCC_HOUR')),
            'OCC_YEAR': parse_float(request.form.get('OCC_YEAR')),
            'REPORT_DELAY_HOURS': parse_float(request.form.get('REPORT_DELAY_HOURS')),
            'PREMISES_TYPE': request.form.get('PREMISES_TYPE') or 'Unknown',
            'BIKE_TYPE': request.form.get('BIKE_TYPE') or 'Unknown'
        }

        query_df = pd.DataFrame([input_record])[feature_cols]
        pred_class = int(model.predict(query_df)[0])
        prob_recovered = float(model.predict_proba(query_df)[0][1]) * 100

        label = "Likely RECOVERED (Higher Recovery Chance)" if pred_class == 1 else "Likely NOT Recovered (STOLEN)"

        return render_template(
            'result.html',
            prediction=pred_class,
            label=label,
            probability=round(prob_recovered, 2),
            model_name=model_name,
            input_data=input_record
        )
    except Exception as e:
        return f"<h3>Error during prediction:</h3><pre>{traceback.format_exc()}</pre>", 500


# ---------------------------------------------------------
# Route 3: Postman / REST JSON API Endpoint
# ---------------------------------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        json_data = request.get_json()
        if json_data is None:
            return jsonify({'error': 'Please send valid JSON in request body.'}), 400

        # Allow either a single JSON object or a list of objects
        if isinstance(json_data, dict):
            json_data = [json_data]

        query_df = pd.DataFrame(json_data)

        # Ensure all expected feature columns exist and are in the exact order
        for col in feature_cols:
            if col not in query_df.columns:
                query_df[col] = np.nan
        query_df = query_df[feature_cols]

        preds = [int(p) for p in model.predict(query_df).tolist()]
        probs = [round(float(p) * 100, 2) for p in model.predict_proba(query_df)[:, 1].tolist()]
        labels = ['RECOVERED' if p == 1 else 'STOLEN' for p in preds]

        response = {
            'model_used': model_name,
            'predictions': preds,
            'labels': labels,
            'recovery_score_%': probs
        }
        print("POST /predict ->", response)
        return jsonify(response)
    except Exception:
        return jsonify({'trace': traceback.format_exc()}), 500


if __name__ == '__main__':
    try:
        port = int(sys.argv[1])
    except Exception:
        port = 12345
    app.run(host='127.0.0.1', port=port, debug=True)
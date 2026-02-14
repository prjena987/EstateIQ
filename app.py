from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model
def load_model():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('features.pkl', 'rb') as f:
        features = pickle.load(f)
    return model, scaler, features

model, scaler, features = load_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        input_data = {
            'longitude': float(data['longitude']),
            'latitude': float(data['latitude']),
            'housing_median_age': float(data['housing_median_age']),
            'median_income': float(data['median_income']),
            'rooms_per_household': float(data['rooms_per_household']),
            'bedrooms_per_room': float(data['bedrooms_per_room']),
            'population_per_household': float(data['population_per_household']),
            'ocean_proximity_<1H OCEAN': 1 if data['ocean_proximity'] == '<1H OCEAN' else 0,
            'ocean_proximity_INLAND': 1 if data['ocean_proximity'] == 'INLAND' else 0,
            'ocean_proximity_ISLAND': 1 if data['ocean_proximity'] == 'ISLAND' else 0,
            'ocean_proximity_NEAR BAY': 1 if data['ocean_proximity'] == 'NEAR BAY' else 0,
            'ocean_proximity_NEAR OCEAN': 1 if data['ocean_proximity'] == 'NEAR OCEAN' else 0,
        }
        
        input_df = pd.DataFrame([input_data])
        
        for col in features:
            if col not in input_df.columns:
                input_df[col] = 0
        
        input_df = input_df[features]
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]
        
        low = prediction * 0.88
        high = prediction * 1.12
        
        return jsonify({
            'success': True,
            'prediction': round(float(prediction), 2),
            'low': round(float(low), 2),
            'high': round(float(high), 2)
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True)
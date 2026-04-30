import os
from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Mendapatkan path absolut direktori saat ini
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

# Load the model and encoders
with open(MODEL_PATH, "rb") as f:
    model_data = pickle.load(f)

model = model_data['model']
encoders = model_data['encoders']
features = model_data['features']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Prepare input data
        # Jika gender tidak dikirim dari frontend, default ke 'Female'
        input_dict = {
            'Jenis Ikan': data['jenis_ikan'],
            'Ukuran': int(data['ukuran']),
            'Gender': data.get('gender', 'Female'),
            'Umur': data['umur'],
            'Jumlah Corak': int(data['jumlah_corak']),
            'Corak Dominan': data['corak_dominan'],
            'Spesifikasi': data['spesifikasi'],
            'Tempat': data['tempat']
        }
        
        # Convert categorical data using the same encoders
        for col, le in encoders.items():
            val = input_dict[col]
            if val in le.classes_:
                input_dict[col] = le.transform([val])[0]
            else:
                input_dict[col] = 0 # Fallback
                
        # Create DataFrame to ensure column order matches training
        input_df = pd.DataFrame([input_dict])[features]
        
        # Prediction
        prediction = model.predict(input_df)[0]
        
        # Format angka ke mata uang IDR untuk keamanan jika JS gagal memproses
        return jsonify({'prediction': float(prediction)})
    
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)

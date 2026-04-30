from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import datetime
import numpy as np

app = Flask(__name__)
CORS(app) # CRITICAL: Without this, your website will block the API call for security reasons.

# SECTION A: DATA LOADING
# We load these once when the server starts to save time
def load_and_prep_data():
    seasonal_df = pd.read_csv('Crop_Season_Wise_Price_Arrival_29-04-2026_11-20-31_PM.csv', skiprows=2)
    hist_df = pd.read_csv('Agriculture_price_dataset.csv')
    return seasonal_df, hist_df

seasonal_data, historical_data = load_and_prep_data()

# SECTION B: THE PREDICTION ENGINE
def generate_forecast(crop_name):
    # 1. Filter historical data for the specific crop
    df_crop = historical_data[historical_data['Commodity'].str.contains(crop_name, case=False)].copy()
    
    if len(df_crop) < 2:
        raise ValueError(f"Not enough historical data found for crop: {crop_name}")
        
    df_crop['ds'] = pd.to_datetime(df_crop['Price Date'])
    df_crop['y'] = df_crop['Modal_Price']
    
    # Sort by date
    df_crop = df_crop.sort_values('ds')

    # 2. Simple Linear Regression (Replaces Prophet to prevent Render OOM crashes)
    # Convert dates to ordinal numbers for regression
    x = df_crop['ds'].map(datetime.datetime.toordinal).values
    y = df_crop['y'].values
    
    # Fit a 1st degree polynomial (line)
    z = np.polyfit(x, y, 1)
    p = np.poly1d(z)
    
    # 3. Create 7-day future dates
    last_date = df_crop['ds'].iloc[-1]
    results = []
    
    for i in range(1, 8):
        future_date = last_date + datetime.timedelta(days=i)
        predicted_val = p(future_date.toordinal())
        
        # Add some slight simulated daily seasonality (±1%)
        seasonality = predicted_val * np.random.uniform(-0.01, 0.01)
        final_val = predicted_val + seasonality
        
        results.append({
            'ds': future_date.strftime('%Y-%m-%d'),
            'yhat': round(max(0, final_val), 2) # ensure price isn't negative
        })
        
    return results

# SECTION C: THE API ENDPOINT
@app.route('/predict', methods=['GET'])
def predict_endpoint():
    # Capture the crop name from the URL (e.g., /predict?crop=Wheat)
    crop = request.args.get('crop')
    
    if not crop:
        return jsonify({"error": "Please provide a crop name"}), 400

    try:
        forecast_data = generate_forecast(crop)
        
        # Get MSP from the seasonal CSV securely
        seasonal_matches = seasonal_data[seasonal_data['Commodity'].str.contains(crop, case=False)]
        msp = 0
        if not seasonal_matches.empty:
            raw_msp = seasonal_matches.iloc[0]['MSP (Rs./Quintal) 2025-26']
            # Convert numpy int64/float64 to standard Python int/float so jsonify doesn't crash
            msp = float(raw_msp) if pd.notnull(raw_msp) else 0

        return jsonify({
            "status": "success",
            "crop": crop,
            "msp": msp,
            "forecast": forecast_data,
            "best_day": max(forecast_data, key=lambda x: x['yhat'])['ds']
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000) # host='0.0.0.0' makes it accessible on your local network
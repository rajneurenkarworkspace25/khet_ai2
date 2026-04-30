from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
from prophet import Prophet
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
    df_crop['ds'] = pd.to_datetime(df_crop['Price Date'])
    df_crop['y'] = df_crop['Modal_Price']

    # 2. Train the Prophet Model
    if len(df_crop) < 2:
        raise ValueError(f"Not enough historical data found for crop: {crop_name}")
        
    model = Prophet(yearly_seasonality=True, daily_seasonality=False)
    model.fit(df_crop[['ds', 'y']])

    # 3. Create 7-day future dates
    future = model.make_future_dataframe(periods=7)
    forecast = model.predict(future)
    
    # 4. Extract only the future 7 days and convert to a list of dictionaries
    results = forecast.tail(7)[['ds', 'yhat']].to_dict('records')
    
    # Format the dates for JSON
    for item in results:
        item['ds'] = item['ds'].strftime('%Y-%m-%d')
        item['yhat'] = round(item['yhat'], 2)
        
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
import streamlit as st
import joblib
import pandas as pd

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("models/best_rf_model.joblib")

model = load_model()

# App title
st.title("🚚 Amazon Delivery Time Prediction")
st.write("Enter order details below to predict delivery time (in hours).")

# Input fields
distance = st.number_input("Distance (km)", min_value=0.0, value=5.0)
agent_age = st.number_input("Agent Age", min_value=18, value=28)
agent_rating = st.number_input("Agent Rating", min_value=1.0, max_value=5.0, value=4.5)
pickup_lag_minutes = st.number_input("Pickup Lag (minutes)", min_value=0.0, value=10.0)
order_hour = st.number_input("Order Hour (0-23)", min_value=0, max_value=23, value=12)
order_dow = st.selectbox("Day of Week (0=Mon ... 6=Sun)", list(range(7)))

traffic = st.selectbox("Traffic", ["Light", "Moderate", "Heavy"])
weather = st.selectbox("Weather", ["Clear", "Rain", "Storm", "Fog", "Unknown"])
vehicle = st.selectbox("Vehicle", ["Bike", "Car", "Van"])
area = st.selectbox("Area", ["Urban", "Metropolitan", "Rural"])
category = st.selectbox("Category", ["Grocery", "Electronics", "Clothing", "Furniture"])

# Prediction button
if st.button("Predict Delivery Time"):
    X = pd.DataFrame([{
        "distance_km": distance,
        "agent_age": agent_age,
        "agent_rating": agent_rating,
        "pickup_lag_minutes": pickup_lag_minutes,
        "order_hour": order_hour,
        "order_dow": order_dow,
        "traffic": traffic,
        "weather": weather,
        "vehicle": vehicle,
        "area": area,
        "category": category
    }])
    
    prediction = model.predict(X)[0]
    st.success(f"✅ Predicted delivery time: {prediction:.2f} hours")

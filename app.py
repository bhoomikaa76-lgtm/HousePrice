"""
app.py
------
A simple Streamlit web app for the House Price/Rent Predictor.

Run:
    streamlit run app.py

Then open the URL it prints (usually http://localhost:8501) in your browser.
"""

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")

MODEL_PATH = "models/best_model.joblib"
LOCATIONS = ["Downtown", "Suburb North", "Suburb South", "Tech Park Area", "Old Town", "Riverside"]
FURNISHING = ["Unfurnished", "Semi-Furnished", "Fully-Furnished"]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("🏠 House Price / Rent Predictor")
st.write("Fill in the property details below to get an estimated price.")

try:
    model = load_model()
except FileNotFoundError:
    st.error("No trained model found. Run `python src/train.py` first to create models/best_model.joblib.")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    location = st.selectbox("Location", LOCATIONS)
    area_sqft = st.number_input("Area (sqft)", min_value=200, max_value=10000, value=1200, step=50)
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=2)
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
    age_years = st.number_input("Property age (years)", min_value=0, max_value=100, value=5)
    floor = st.number_input("Floor number", min_value=0, max_value=100, value=3)

with col2:
    total_floors = st.number_input("Total floors in building", min_value=1, max_value=100, value=10)
    distance_to_center_km = st.number_input("Distance to city center (km)", min_value=0.0, max_value=100.0, value=5.0, step=0.5)
    parking_spaces = st.number_input("Parking spaces", min_value=0, max_value=10, value=1)
    furnishing = st.selectbox("Furnishing", FURNISHING)
    has_garden = st.checkbox("Has garden")

if st.button("Predict price", type="primary"):
    row = pd.DataFrame([{
        "location": location,
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age_years": age_years,
        "floor": floor,
        "total_floors": total_floors,
        "distance_to_center_km": distance_to_center_km,
        "parking_spaces": parking_spaces,
        "furnishing": furnishing,
        "has_garden": int(has_garden),
    }])
    prediction = model.predict(row)[0]
    st.success(f"### Estimated price: {prediction:,.0f}")
    st.caption("This is a model estimate based on synthetic training data — treat it as a starting point, not an appraisal.")

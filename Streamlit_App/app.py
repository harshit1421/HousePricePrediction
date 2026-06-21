import streamlit as st
import pandas as pd
import joblib
import os

# Page setup
st.set_page_config(page_title="House Price Predictor", layout="centered")

st.title("🏡 House Price Prediction System")
st.write("Apne property ki details dalein aur estimated price dekhein!")

# Automatic rasta (path) dhoondhne ka code taaki error na aaye
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '..', 'model', 'rf_house_price_model.pkl')

# Model load karna
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# User se input lene ke liye form
with st.form("prediction_form"):
    st.subheader("Property Specifications")
    
    col1, col2 = st.columns(2)
    with col1:
        area_sqft = st.number_input("Area (in sqft)", min_value=100, max_value=10000, value=1500)
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=2)
        property_age_years = st.number_input("Property Age (Years)", min_value=0, max_value=100, value=5)
        amenities_score = st.slider("Amenities Score (1-10)", min_value=1, max_value=10, value=5)
        floor_number = st.number_input("Floor Number", min_value=0, max_value=50, value=1)
        
    with col2:
        location = st.selectbox("Location", ['Downtown', 'Riverside', 'Suburban', 'City Center', 'University Zone', 'Tech Hub', 'Green Park', 'Industrial Area'])
        bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
        parking_spaces = st.number_input("Parking Spaces", min_value=0, max_value=5, value=1)
        distance_to_city_km = st.number_input("Distance to City Center (km)", min_value=0.0, max_value=100.0, value=10.0)

    submit_button = st.form_submit_button(label="Predict Price")

# Prediction dikhana
if submit_button:
    input_data = pd.DataFrame({
        'area_sqft': [area_sqft],
        'location': [location],
        'bedrooms': [bedrooms],
        'bathrooms': [bathrooms],
        'property_age_years': [property_age_years],
        'parking_spaces': [parking_spaces],
        'amenities_score': [amenities_score],
        'distance_to_city_km': [distance_to_city_km],
        'floor_number': [floor_number]
    })
    
    prediction = model.predict(input_data)[0]
    st.success(f"### Estimated Property Price: ₹ {prediction:,.2f}")
    st.balloons()
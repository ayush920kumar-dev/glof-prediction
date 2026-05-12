import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load the saved model and encoders
model = joblib.load('glof_model.pkl')
le_lake = joblib.load('le_lake.pkl')
le_country = joblib.load('le_country.pkl')

st.set_page_config(page_title="GLOF Hazard Detector", page_icon="🏔️")
st.title("🏔️ GLOF Hazard Prediction System")

# User Inputs
lat = st.number_input("Lake Latitude", value=35.0)
lon = st.number_input("Lake Longitude", value=77.0)
elev = st.number_input("Elevation (meters)", value=4000)
lake_type = st.selectbox("Lake Type", le_lake.classes_)
country = st.selectbox("Country", le_country.classes_)
region = st.slider("Region ID (HiMAP)", 1, 15, 9)

if st.button("Predict Hazard Level"):
    lake_enc = le_lake.transform([lake_type])[0]
    country_enc = le_country.transform([country])[0]
    features = np.array([[lat, lon, elev, lake_enc, country_enc, region]])
    
    prediction = model.predict(features)
    prob = model.predict_proba(features)[0][1]

    if prediction[0] == 1:
        st.error(f"⚠️ HIGH RISK: Probability of high impact flood is {prob*100:.1f}%")
    else:
        st.success(f"✅ LOW RISK: Probability is low ({prob*100:.1f}%)")
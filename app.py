# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import pickle as pk
import streamlit as st
from xgboost import XGBRegressor

try:
    model = XGBRegressor()
    model.load_model('model.json')
    preprocessor = pk.load(open('preprocessor.pkl', 'rb'))
    brand_mapping = pk.load(open('brand_mapping.pkl', 'rb'))
except Exception as e:
    st.error("Error loading necessary files: {}".format(e))
    st.stop()

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="wide")
st.title('🚗 Used Car Price Predictor')
st.markdown("This app uses an **XGBoost model** to predict the price of a used car.")

st.sidebar.header("Choose Car Specifications")
try:
    cars_data = pd.read_csv('CarDetails_105k.csv')
except FileNotFoundError:
    st.error("Error: 'CarDetails_105k.csv' not found.")
    st.stop()

name = st.sidebar.selectbox('Car Brand', sorted(brand_mapping.keys()))
year = st.sidebar.slider('Manufactured Year', 1994, 2024, 2018)
km_driven = st.sidebar.slider('Kilometers Driven', 100, 200000, 50000)
fuel = st.sidebar.selectbox('Fuel Type', cars_data['fuel'].unique())
seller_type = st.sidebar.selectbox('Seller Type', cars_data['seller_type'].unique())
transmission = st.sidebar.selectbox('Transmission Type', cars_data['transmission'].unique())
owner = st.sidebar.selectbox('Owner Type', cars_data['owner'].unique())
mileage = st.sidebar.slider('Mileage (kmpl)', 10.0, 40.0, 19.0)
engine = st.sidebar.slider('Engine (CC)', 700, 5000, 1400)
max_power = st.sidebar.slider('Max Power (bhp)', 30, 250, 100)
seats = st.sidebar.selectbox('Number of Seats', [2, 4, 5, 6, 7, 8, 9, 10], index=2)

if st.sidebar.button('**Predict Price**'):
    input_data = pd.DataFrame(
        [[year, km_driven, mileage, engine, max_power, seats, fuel, seller_type, transmission, owner, name]],
        columns=['year', 'km_driven', 'mileage', 'engine', 'max_power', 'seats', 'fuel', 'seller_type', 'transmission', 'owner', 'brand']
    )

    input_data['owner'].replace(['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car'], [1, 2, 3, 4, 5], inplace=True)
    input_data['fuel'].replace(['Diesel', 'Petrol', 'LPG', 'CNG'], [1, 2, 3, 4], inplace=True)
    input_data['seller_type'].replace(['Individual', 'Dealer', 'Trustmark Dealer'], [1, 2, 3], inplace=True)
    input_data['transmission'].replace(['Manual', 'Automatic'], [1, 2], inplace=True)
    input_data['brand'].replace(brand_mapping, inplace=True)

    input_data_scaled = preprocessor.transform(input_data)
    car_price = model.predict(input_data_scaled)
    predicted_price = abs(round(car_price[0]))

    st.success("### Predicted Price: ₹ {:,}".format(predicted_price))
else:
    st.info("Please select features in the sidebar and click 'Predict Price'.")
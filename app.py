import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Load model and data
pipe = pickle.load(open('xgboost_pipeline.pkl', 'rb'))
df = pickle.load(open('df.pkl', 'rb'))

st.title("Laptop Price Predictor")

# User inputs
company = st.selectbox('Brand', df['Company'].unique())
laptop_type = st.selectbox('Type', df['TypeName'].unique())
ram = st.selectbox('RAM (in GB)', [2, 4, 6, 8, 12, 16, 24, 32, 64])
weight = st.number_input('Weight of the Laptop (kg)', min_value=0.5, max_value=5.0, step=0.1)
touchscreen = st.selectbox('Touchscreen', ['No', 'Yes'])
ips = st.selectbox('IPS', ['No', 'Yes'])
screen_size = st.slider('Screen Size (in inches)', 10.0, 18.0, 13.0)
resolution = st.selectbox('Screen Resolution',
                          ['1920x1080', '1366x768', '1600x900', '3840x2160', '3200x1800', '2880x1800',
                           '2560x1600', '2560x1440', '2304x1440'])
cpu = st.selectbox('CPU', df['Cpu_brand'].unique())
hdd = st.selectbox('HDD (in GB)', [0, 128, 256, 512, 1024, 2048])
ssd = st.selectbox('SSD (in GB)', [0, 8, 128, 256, 512, 1024])
gpu = st.selectbox('GPU', df['Gpu_brand'].unique())
os = st.selectbox('OS', df['os'].unique())

if st.button('Predict Price'):
    try:
        # Convert inputs for model
        touchscreen_val = 1 if touchscreen == 'Yes' else 0
        ips_val = 1 if ips == 'Yes' else 0

        # Calculate PPI
        X_res = int(resolution.split('x')[0])
        Y_res = int(resolution.split('x')[1])
        ppi = ((X_res ** 2) + (Y_res ** 2)) ** 0.5 / screen_size

        # Prepare input DataFrame
        query_dict = {
            'Company': company,
            'TypeName': laptop_type,
            'Ram': ram,
            'Weight': weight,
            'Touchscreen': touchscreen_val,
            'IPS': ips_val,
            'ppi': ppi,
            'Cpu_brand': cpu,
            'HDD': hdd,
            'SSD': ssd,
            'Gpu_brand': gpu,
            'os': os
        }

        query = pd.DataFrame([query_dict])

        # Add missing columns with zeros
        missing_cols = [col for col in df.columns if col not in query.columns]
        for col in missing_cols:
            query[col] = 0

        # Arrange columns in correct order
        query = query[df.columns]

        # Predict price (log scale)
        price_log = pipe.predict(query)[0]
        # Convert back from log scale
        price = np.exp(price_log)

        st.success(f"Predicted Price: ₹{int(price)}")

    except Exception as e:
        st.error(f"Error in prediction: {e}")

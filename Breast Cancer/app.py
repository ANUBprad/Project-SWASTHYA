import streamlit as st
import pandas as pd
import joblib
from PIL import Image
import numpy as np
import tensorflow as tf

# Load models
try:
    tab_model = joblib.load('tabular_model.joblib')
    img_model = tf.keras.models.load_model('image_model.h5')
except FileNotFoundError:
    st.error("Model files not found. Ensure tabular_model.joblib and image_model.h5 are in the same directory.")
    st.stop()

st.title('Breast Cancer Prediction')

tab1, tab2 = st.tabs(['Tabular Prediction', 'Image Prediction'])

with tab1:
    st.header('Tabular Data Prediction')
    st.write('Upload a CSV with 30 features (e.g., radius_mean, texture_mean) matching the UCI Breast Cancer dataset.')
    uploaded_csv = st.file_uploader('Choose CSV file', type='csv', key='tabular')
    if uploaded_csv:
        df = pd.read_csv(uploaded_csv)
        expected_cols = tab_model['model'].named_steps['preprocessor'].transformers_[0][2]
        if set(expected_cols).issubset(df.columns):
            pred = tab_model['model'].predict(df[expected_cols])
            prob = tab_model['model'].predict_proba(df[expected_cols])[:, 1]
            st.write('Predictions (0=Benign, 1=Malignant):', pred)
            st.write('Malignant Probabilities:', prob)
        else:
            st.error('CSV must contain the required feature columns.')

with tab2:
    st.header('Image Prediction')
    st.write('Upload a 50x50 RGB image for histopathology prediction.')
    uploaded_img = st.file_uploader('Choose image file', type=['png', 'jpg'], key='image')
    if uploaded_img:
        img = Image.open(uploaded_img).resize((50, 50))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        pred = img_model.predict(img_array)[0][0]
        label = 'Malignant (IDC)' if pred > 0.5 else 'Benign (non-IDC)'
        st.write(f'Prediction: {label} (Probability of Malignant: {pred:.4f})')
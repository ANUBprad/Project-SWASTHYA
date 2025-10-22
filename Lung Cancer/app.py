import streamlit as st
import pandas as pd
import joblib
from PIL import Image
import numpy as np
import tensorflow as tf
import io

# Load models
try:
    tab_model = joblib.load('lung_tabular_model.joblib')
    img_model = tf.keras.models.load_model('lung_image_model.h5')
except FileNotFoundError:
    st.error("Model files not found. Ensure lung_tabular_model.joblib and lung_image_model.h5 are in the directory.")
    st.stop()

st.title('Lung Cancer Prediction 🩺')

st.write("Use this app to predict lung cancer from tabular data or images. Try default inputs or upload your own! 🎉")

tab1, tab2 = st.tabs(['Tabular Prediction 📊', 'Image Prediction 🖼️'])

with tab1:
    st.header('Tabular Data Prediction')
    st.write('Enter values for lung cancer features or upload a CSV. Below is an example input.')

    # Default input values (based on dataset: 15 binary features)
    default_data = {
        'SMOKING': 2, 'YELLOW_FINGERS': 2, 'ANXIETY': 2, 'PEER_PRESSURE': 1,
        'CHRONIC DISEASE': 1, 'FATIGUE ': 2, 'ALLERGY ': 2, 'WHEEZING': 1,
        'ALCOHOL CONSUMING': 1, 'COUGHING': 2, 'SHORTNESS OF BREATH': 2,
        'SWALLOWING DIFFICULTY': 1, 'CHEST PAIN': 2, 'LUNG_CANCER': 0  # Ignored
    }
    default_df = pd.DataFrame([default_data])

    # Display default values
    st.write("**Example Input (1=No, 2=Yes):**")
    st.dataframe(default_df.drop(columns=['LUNG_CANCER']))

    # Allow CSV upload or manual input
    input_option = st.radio("Choose input method:", ('Use default values', 'Upload CSV', 'Manual input'))
    
    if input_option == 'Use default values':
        input_df = default_df.drop(columns=['LUNG_CANCER'])
    elif input_option == 'Upload CSV':
        uploaded_csv = st.file_uploader('Upload CSV with features (no target)', type='csv', key='tabular')
        input_df = pd.read_csv(uploaded_csv) if uploaded_csv else None
    else:
        st.write("Enter values (1=No, 2=Yes):")
        input_data = {}
        for col in default_data.keys():
            if col != 'LUNG_CANCER':
                input_data[col] = st.selectbox(col, [1, 2], index=default_data[col]-1)
        input_df = pd.DataFrame([input_data])

    if input_df is not None:
        expected_cols = tab_model['features']
        if set(expected_cols).issubset(input_df.columns):
            pred = tab_model['model'].predict(input_df[expected_cols])
            prob = tab_model['model'].predict_proba(input_df[expected_cols])[:, 1]
            st.write('**Predictions (0=Benign, 1=Malignant):**', pred)
            st.write('**Malignant Probabilities:**', prob)
        else:
            st.error('Input must contain required features.')

with tab2:
    st.header('Image Prediction')
    st.write('Upload a lung image (resized to 224x224) or try the example.')

    # Placeholder for example image (since we can't include actual images)
    st.write("**Example Image**: Use a 224x224 lung CT scan (benign/malignant). Upload your own or try below.")

    uploaded_img = st.file_uploader('Choose image file', type=['png', 'jpg', 'jpeg'], key='image')
    if uploaded_img:
        img = Image.open(uploaded_img).convert('RGB').resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        pred = img_model.predict(img_array)[0][0]
        label = 'Malignant' if pred > 0.5 else 'Benign'
        st.write(f'**Prediction**: {label} (Probability of Malignant: {pred:.4f})')
        st.image(img, caption='Uploaded Image', use_column_width=True)
    else:
        st.info("Upload an image to see predictions.")
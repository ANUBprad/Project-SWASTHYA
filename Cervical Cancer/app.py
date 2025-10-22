import streamlit as st
import pandas as pd
import joblib
import numpy as np
import sklearn

# Load model
try:
    model = joblib.load('cervical_cancer_model.pkl')
except FileNotFoundError:
    st.error("Model file 'cervical_cancer_model.pkl' not found.")
    st.stop()
except Exception as e:
    st.error(f"Error loading model: {str(e)}. Try scikit-learn==1.2.2 or retraining.")
    st.stop()

st.title('Cervical Cancer Risk Prediction 🩺')

st.write("Predict cervical cancer risk (Biopsy: 0=healthy, 1=cancer) using patient features. Try defaults or upload a CSV! 🎉")

# Default input values (28 features)
default_data = {
    'Age': 18,
    'Number of sexual partners': 4.0,
    'First sexual intercourse': 15.0,
    'Num of pregnancies': 1.0,
    'Smokes': 0.0,
    'Smokes (years)': 0.0,
    'Smokes (packs/year)': 0.0,
    'Hormonal Contraceptives': 0.0,
    'Hormonal Contraceptives (years)': 0.0,
    'IUD': 0.0,
    'IUD (years)': 0.0,
    'STDs': 0.0,
    'STDs (number)': 0.0,
    'STDs:condylomatosis': 0.0,
    'STDs:cervical condylomatosis': 0.0,
    'STDs:vaginal condylomatosis': 0.0,
    'STDs:vulvo-perineal condylomatosis': 0.0,
    'STDs:syphilis': 0.0,
    'STDs:pelvic inflammatory disease': 0.0,
    'STDs:genital herpes': 0.0,
    'STDs:molluscum contagiosum': 0.0,
    'STDs:AIDS': 0.0,
    'STDs:HIV': 0.0,
    'STDs:Hepatitis B': 0.0,
    'STDs:HPV': 0.0,
    'STDs: Number of diagnosis': 0,
    'Dx:Cancer': 0
}
default_df = pd.DataFrame([default_data])

st.write("**Example Input:**")
st.dataframe(default_df)

# Input options
input_option = st.radio("Choose input method:", ('Use default values', 'Upload CSV', 'Manual input'))

if input_option == 'Use default values':
    input_df = default_df
elif input_option == 'Upload CSV':
    uploaded_csv = st.file_uploader('Choose CSV file with 28 features (no Biopsy column)', type='csv')
    input_df = pd.read_csv(uploaded_csv) if uploaded_csv else None
else:
    st.write("Enter values:")
    input_data = {}
    for col in default_data.keys():
        input_data[col] = st.number_input(col, value=float(default_data[col]) if isinstance(default_data[col], float) else int(default_data[col]), format="%.1f" if isinstance(default_data[col], float) else "%d")
    input_df = pd.DataFrame([input_data])

if input_df is not None:
    try:
        expected_cols = list(default_data.keys())
        if set(expected_cols).issubset(input_df.columns):
            pred = model.predict(input_df[expected_cols])
            prob = model.predict_proba(input_df[expected_cols])[:, 1]
            st.write('**Predictions (0=Healthy, 1=Cancer):**', pred)
            st.write('**Cancer Probabilities:**', prob)
        else:
            st.error(f"Input must contain: {expected_cols}")
    except Exception as e:
        st.error(f"Prediction error: {str(e)}. Ensure scikit-learn==1.2.2 and correct features.")
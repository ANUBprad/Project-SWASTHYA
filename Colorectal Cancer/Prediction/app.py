import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Set page configuration
st.set_page_config(page_title="Colorectal Cancer Survival Prediction", page_icon="🩺", layout="wide")

# Title and description
st.title("🩺 Colorectal Cancer Survival Prediction")
st.markdown("""
This app predicts 5-year survival for colorectal cancer patients based on clinical and lifestyle factors.
Enter the patient details below, and the model will provide a survival prediction.
""")

# Load model, scaler, and feature names
try:
    model = joblib.load(os.path.join('model_outputs', 'colorectal_global_model.pkl'))
    scaler = joblib.load(os.path.join('model_outputs', 'colorectal_global_scaler.pkl'))
    feature_names = joblib.load(os.path.join('model_outputs', 'colorectal_global_features.pkl'))
except FileNotFoundError:
    st.error("Error: Model, scaler, or feature files not found in 'model_outputs' directory. Please ensure the files are available.")
    st.stop()

# Define input fields for features
st.subheader("Patient Information")

# Numeric inputs
age = st.number_input("Age", min_value=0, max_value=120, value=50, step=1)
tumor_size = st.number_input("Tumor Size (mm)", min_value=0.0, max_value=200.0, value=30.0, step=0.1)

# Categorical inputs with appropriate options
gender = st.selectbox("Gender", options=["Male", "Female"])
cancer_stage = st.selectbox("Cancer Stage", options=["Localized", "Regional", "Metastatic"])
family_history = st.selectbox("Family History of Cancer", options=["Yes", "No"])
smoking_history = st.selectbox("Smoking History", options=["Yes", "No"])
alcohol_consumption = st.selectbox("Alcohol Consumption", options=["Yes", "No"])
obesity_bmi = st.selectbox("Obesity (BMI)", options=["Normal", "Overweight", "Obese"])
diet_risk = st.selectbox("Diet Risk", options=["Low", "Moderate", "High"])
physical_activity = st.selectbox("Physical Activity Level", options=["Low", "Moderate", "High"])
diabetes = st.selectbox("Diabetes", options=["Yes", "No"])
inflammatory_bowel_disease = st.selectbox("Inflammatory Bowel Disease", options=["Yes", "No"])
genetic_mutation = st.selectbox("Genetic Mutation", options=["Yes", "No"])
screening_history = st.selectbox("Screening History", options=["Regular", "Irregular", "Never"])
early_detection = st.selectbox("Early Detection", options=["Yes", "No"])
treatment_type = st.selectbox("Treatment Type", options=["Surgery", "Chemotherapy", "Radiotherapy", "Combination"])

# Button to trigger prediction
if st.button("Predict Survival"):
    # Create a dictionary with input data
    input_data = {
        "Age": age,
        "Gender": gender,
        "Cancer_Stage": cancer_stage,
        "Tumor_Size_mm": tumor_size,
        "Family_History": family_history,
        "Smoking_History": smoking_history,
        "Alcohol_Consumption": alcohol_consumption,
        "Obesity_BMI": obesity_bmi,
        "Diet_Risk": diet_risk,
        "Physical_Activity": physical_activity,
        "Diabetes": diabetes,
        "Inflammatory_Bowel_Disease": inflammatory_bowel_disease,
        "Genetic_Mutation": genetic_mutation,
        "Screening_History": screening_history,
        "Early_Detection": early_detection,
        "Treatment_Type": treatment_type
    }

    # Convert input data to DataFrame
    input_df = pd.DataFrame([input_data])

    # Encode categorical variables (mimicking training preprocessing)
    categorical_columns = [
        "Gender", "Cancer_Stage", "Family_History", "Smoking_History", "Alcohol_Consumption",
        "Obesity_BMI", "Diet_Risk", "Physical_Activity", "Diabetes", "Inflammatory_Bowel_Disease",
        "Genetic_Mutation", "Screening_History", "Early_Detection", "Treatment_Type"
    ]
    
    # Define encoding mappings (based on typical LabelEncoder behavior during training)
    encoding_maps = {
        "Gender": {"Male": 1, "Female": 0},
        "Cancer_Stage": {"Localized": 0, "Regional": 1, "Metastatic": 2},
        "Family_History": {"Yes": 1, "No": 0},
        "Smoking_History": {"Yes": 1, "No": 0},
        "Alcohol_Consumption": {"Yes": 1, "No": 0},
        "Obesity_BMI": {"Normal": 0, "Overweight": 1, "Obese": 2},
        "Diet_Risk": {"Low": 0, "Moderate": 1, "High": 2},
        "Physical_Activity": {"Low": 0, "Moderate": 1, "High": 2},
        "Diabetes": {"Yes": 1, "No": 0},
        "Inflammatory_Bowel_Disease": {"Yes": 1, "No": 0},
        "Genetic_Mutation": {"Yes": 1, "No": 0},
        "Screening_History": {"Regular": 2, "Irregular": 1, "Never": 0},
        "Early_Detection": {"Yes": 1, "No": 0},
        "Treatment_Type": {"Surgery": 2, "Chemotherapy": 0, "Radiotherapy": 1, "Combination": 3}
    }

    # Apply encoding
    for col in categorical_columns:
        input_df[col] = input_df[col].map(encoding_maps[col])

    # Ensure all features are in the correct order
    input_df = input_df[feature_names]

    # Scale the input data
    input_scaled = scaler.transform(input_df)

    # Make prediction
    prediction = model.predict(input_scaled)[0]
    prediction_proba = model.predict_proba(input_scaled)[0]

    # Display results
    st.subheader("Prediction Results")
    result = "Yes (Survives)" if prediction == 1 else "No (Does not survive)"
    confidence = prediction_proba[prediction] * 100
    st.write(f"**Survival Prediction**: {result}")
    st.write(f"**Confidence Score**: {confidence:.2f}%")
    st.markdown("""
    **Note**: This prediction is based on a RandomForest model trained on colorectal cancer data. 
    Consult a medical professional for accurate diagnosis and advice.
    """)

# Footer
st.markdown("---")
st.markdown("Developed using Streamlit and trained on the Colorectal Cancer Global Dataset.")
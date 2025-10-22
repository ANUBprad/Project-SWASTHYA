import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import numpy as np
from PIL import Image
import os

# Set page config
st.set_page_config(page_title="Colorectal Cancer Classifier", page_icon="🩺", layout="wide")

# Title and description
st.title("🩺 Colorectal Cancer Histopathological Image Classifier")
st.markdown("""
Upload a histopathological image (JPEG, 768x768 preferred) to classify it as Cancer (Adenocarcinoma) or Normal tissue.
The model uses ResNet50 transfer learning trained on the Kaggle dataset.
""")

# Load model
@st.cache_resource
def load_saved_model():
    model_path = 'colon_cancer_model_final.h5'
    if not os.path.exists(model_path):
        st.error("Model file 'colon_cancer_model.h5' not found. Please place it in the same directory.")
        st.stop()
    return load_model(model_path)

model = load_saved_model()

# Image upload
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)

    # Preprocess image
    img = load_img(uploaded_file, target_size=(224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = tf.keras.applications.resnet50.preprocess_input(img_array)

    # Predict
    if st.button("Classify"):
        prediction = model.predict(img_array)[0][0]
        class_name = "Cancer (Adenocarcinoma)" if prediction < 0.5 else "Normal Tissue"
        confidence = (1 - prediction) * 100 if prediction < 0.5 else prediction * 100
        st.subheader("Prediction Results")
        st.write(f"**Class**: {class_name}")
        st.write(f"**Confidence**: {confidence:.2f}%")
        st.markdown("""
        **Note**: This is an ML model for educational purposes. Consult a medical professional for accurate diagnosis.
        """)

# Footer
st.markdown("---")
st.markdown("Developed using Streamlit and TensorFlow. Model trained on Kaggle LC25000 dataset (Colon subset).")
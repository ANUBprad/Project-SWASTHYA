import streamlit as st

# 🧠 Must be the first Streamlit command
st.set_page_config(page_title="Blood Cancer Detection", page_icon="🩸", layout="centered")

import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.preprocessing import image

# --------------------------------------------------------------
# Load the trained model
MODEL_PATH = "blood_cancer_detection_model.h5"

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

# --------------------------------------------------------------
# Streamlit App UI
st.title("🩸 Blood Cancer Detection")
st.write("""
Upload a **microscopic image of a blood cell sample** to predict whether it indicates 
**normal cells** or possible **cancerous conditions**.  
The model analyzes features using a deep learning network trained on blood cell images.
""")

uploaded_file = st.file_uploader("📤 Choose a blood cell image...", type=["jpg", "jpeg", "png"])

# --------------------------------------------------------------
# Prediction Function
def predict(img):
    IMG_SIZE = 224
    img = cv2.imdecode(np.frombuffer(img.read(), np.uint8), cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_array = np.expand_dims(img_resized / 255.0, axis=0)
    predictions = model.predict(img_array)
    return predictions, img_rgb

# --------------------------------------------------------------
# Make Prediction
if uploaded_file is not None:
    preds, display_img = predict(uploaded_file)

    # ⚠️ Replace with your actual class names
    class_names = ['Normal', 'Early Cancer', 'Intermediate Cancer', 'Severe Cancer']
    pred_idx = np.argmax(preds)
    confidence = np.max(preds) * 100
    predicted_class = class_names[pred_idx]

    # Display image
    st.image(display_img, caption="🧫 Uploaded Blood Sample", use_column_width=True)

    # Display result
    st.write("---")
    st.subheader(f"🧠 **Predicted Class:** {predicted_class}")
    st.write(f"🎯 **Confidence:** {confidence:.2f}%")
    st.write("---")

    # ----------------------------------------------------------
    # 🩺 Health guidance section
    if predicted_class == "Normal":
        st.success("✅ The sample appears **normal** with no visible signs of cancerous cells.")
        st.info("However, always consult a certified medical professional for confirmation.")
    else:
        st.error(f"⚠️ The model detected **{predicted_class.lower()}** characteristics.")
        st.warning("""
This may indicate the presence of abnormal or cancerous blood cells.
Please contact a qualified **hematologist or oncologist** for further diagnosis.
This AI prediction is only for **educational and research purposes**.
""")

# --------------------------------------------------------------
# Footer
st.markdown("---")
st.caption("Part of **Project SWASTHYA** | Powered by TensorFlow & Streamlit | © 2025 Anubhav")

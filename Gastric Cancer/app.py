import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.preprocessing import image

# --- Must be first Streamlit command ---
st.set_page_config(page_title="Gastric Cancer Detection", page_icon="🧫", layout="centered")

# Load Model
MODEL_PATH = "gastric_cancer_detection_model.h5"

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

# Define class names (same as training)
CLASS_NAMES = ['ADI', 'DEB', 'LYM', 'MUC', 'MUS', 'NOR', 'STR', 'TUM']

# Streamlit App UI
st.title("🧫 Gastric Cancer Tissue Detection")
st.write("""
Upload a **histopathology image** of a gastric tissue sample.  
The AI model will classify the tissue type and highlight if it appears **cancerous (TUM)**.
""")

uploaded_file = st.file_uploader("📤 Upload tissue image...", type=["jpg", "jpeg", "png"])

def predict(image_bytes):
    IMG_SIZE = 224
    img = cv2.imdecode(np.frombuffer(image_bytes.read(), np.uint8), cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_array = np.expand_dims(img_resized / 255.0, axis=0)
    predictions = model.predict(img_array)
    return predictions, img_rgb

# Prediction section
if uploaded_file is not None:
    with st.spinner("🔬 Analyzing tissue sample..."):
        preds, display_img = predict(uploaded_file)
    
    pred_idx = np.argmax(preds)
    confidence = np.max(preds) * 100
    predicted_class = CLASS_NAMES[pred_idx]

    # Display uploaded image
    st.image(display_img, caption="🧬 Uploaded Tissue Sample", use_column_width=True)
    st.write("---")

    # Color-coded result
    if predicted_class == "TUM":
        st.markdown(
            f"<h3 style='color:red;'>⚠️ Cancerous Tissue Detected (TUM)</h3>", 
            unsafe_allow_html=True
        )
        st.markdown(f"**Confidence:** {confidence:.2f}%")
        st.warning("""
This image shows **cancerous (tumor) tissue** characteristics.
Please consult a **pathologist or oncologist** for professional diagnosis.
This tool is intended for **research and educational use only**.
""")
    else:
        st.markdown(
            f"<h3 style='color:green;'>✅ Tissue Appears Non-Cancerous ({predicted_class})</h3>", 
            unsafe_allow_html=True
        )
        st.markdown(f"**Confidence:** {confidence:.2f}%")
        st.info("""
No clear cancerous patterns detected.  
However, always verify results with a certified medical expert.
""")

# Footer
st.markdown("---")
st.caption("Part of **Project SWASTHYA** | Powered by TensorFlow & Streamlit | © 2025 Anubhav")

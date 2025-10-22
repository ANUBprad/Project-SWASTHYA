# 🩸 Blood Cancer – Detection

This module focuses on **detecting blood cancer** from microscopic blood cell images using **deep learning (CNN)**.

---

## 📊 Dataset
**Source:** [Blood Cell Cancer All 4 Class (Kaggle)](https://www.kaggle.com/datasets/mohammadamireshraghi/blood-cell-cancer-all-4class)

- ~3,200 images  
- 4 categories (Normal and 3 Cancer-related classes)  
- Each class stored in its own folder  

---

## 🧠 Model Overview
- **Architecture:** Transfer Learning (EfficientNetB0)  
- **Framework:** TensorFlow / Keras  
- **Image size:** 224×224  
- **Augmentation:** Rotation, Zoom, Horizontal flip, etc.  
- **Optimizer:** Adam  
- **Loss Function:** Categorical Crossentropy  
- **Early Stopping & Checkpoints** used during training  

---

## 📈 Model Performance
| Metric | Value |
|--------|--------|
| Validation Accuracy | ~0.95 |
| Loss | ~0.12 |
| Evaluation Metrics | Accuracy, Precision, Recall, F1-Score |

---

## 💾 Outputs
- `blood_cancer_detection_model.h5` → trained model  
- `blood_cancer_detection.ipynb` → training notebook  
- `app.py` → Streamlit web app for prediction  

---

## 🚀 Running the Streamlit App
To test the trained model locally:

```bash
pip install -r requirements.txt
streamlit run app.py

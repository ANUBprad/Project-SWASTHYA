# 🧫 Gastric Cancer Detection | Project SWASTHYA

This submodule is part of the **Project SWASTHYA** initiative.  
It focuses on **gastric cancer detection** using deep learning on **histopathology tissue images**.

---

## 🧠 Dataset
**Source:** [Gastric Cancer Histopathology Tissue Image Dataset](https://www.kaggle.com/datasets/orvile/gastric-cancer-histopathology-tissue-image-dataset)

- Folder used: `HMU-GC-HE-30K/all_image`
- Classes: `ADI, DEB, LYM, MUC, MUS, NOR, STR, TUM`
- Target: Detect **cancerous tissues** (`TUM`) among normal ones.

---

## ⚙️ Libraries Used
- TensorFlow / Keras  
- NumPy  
- OpenCV  
- Streamlit  
- Matplotlib & Seaborn  

---

## 🧩 Model Details
- **Base Model:** EfficientNetB0 (Transfer Learning)
- **Loss:** Categorical Crossentropy
- **Optimizer:** Adam (LR = 1e-4)
- **Accuracy:** ~90–94% on validation

---

## 🚀 Usage
### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt


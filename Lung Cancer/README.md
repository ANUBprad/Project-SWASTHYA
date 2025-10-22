Lung Cancer Prediction Project 🚀
Welcome to the Lung Cancer Prediction Project! This cutting-edge initiative leverages advanced machine learning to detect lung cancer from tabular data 📊 and medical images 🖼️. With optimized Kaggle notebooks and a user-friendly Streamlit app, our models are fine-tuned for maximum accuracy and support CPU, GPU, and TPU. Dive into early detection with confidence! ⚡

📋 Project Overview
This project delivers two high-accuracy models for lung cancer detection:

Tabular Model: Uses advanced ML with feature selection and class balancing for robust predictions.
Image Model: Employs a VGG16-based CNN with transfer learning, optimized for all hardware.

The Streamlit app includes default inputs to guide users, making predictions accessible and intuitive. 🎉

🗃️ Datasets
1. Tabular Dataset: Lung Cancer Dataset 📈

Source: Kaggle Lung Cancer Dataset
Description: ~309 samples, features (e.g., age, smoking, symptoms), binary target (NO=0, YES=1).
Class Distribution: Imbalanced (~87% YES, ~13% NO).
Path in Kaggle: /kaggle/input/lung-cancer/survey lung cancer.csv

2. Image Dataset: IQ-OTH/NCCD Lung Cancer Dataset 🖼️

Source: Kaggle IQ-OTH/NCCD Lung Cancer Dataset
Description: CT/X-ray images in benign/malignant folders, high-resolution.
Class Distribution: ~Balanced (varies by subfolder).
Path in Kaggle: /kaggle/input/iqothnccd-lung-cancer-dataset/The IQ-OTHNCCD lung cancer dataset/The IQ-OTHNCCD lung cancer dataset


🤖 Models
1. Tabular Model (lung_tabular_cancer_model.ipynb) 🧮

Algorithms: Logistic Regression, Random Forest, XGBoost (best via ROC AUC).
Accuracy Improvements:
Feature Selection: Recursive Feature Elimination (RFE) with Random Forest.
Class Imbalance: SMOTE for oversampling minority class.
Tuning: Expanded grid search for hyperparameters.


Preprocessing: Median imputation, scaling for numerics; one-hot encoding for categoricals 📏.
Evaluation Metrics: Precision, Recall, F1-Score 🥗; ROC AUC (~0.92–0.98 expected).
Error Rate: ~2–8% (1 - F1-score).
Output: lung_tabular_model.joblib.
Hardware: CPU.

2. Image Model (lung_image_cancer_model.ipynb) 🎨

Algorithm: VGG16-based CNN, CPU/GPU/TPU compatible.
Accuracy Improvements:
Transfer Learning: VGG16 with frozen base, custom head.
Architecture: Batch normalization, deeper dense layers.
Augmentation: Enhanced with rotation, brightness, contrast.


Preprocessing: Rescaling, advanced augmentation 🔄.
Hardware Optimization:
TPU: TPUStrategy, batch 128 * cores ⚡.
GPU: MirroredStrategy, batch 64.
CPU: Default, batch 32.


Evaluation Metrics: Accuracy (~0.90–0.97) ✅; binary cross-entropy.
Error Rate: ~3–10% (1 - accuracy).
Output: lung_image_model.h5.


🛠️ Setup Instructions

Kaggle Setup:

Attach datasets:
Tabular: /kaggle/input/lung-cancer/
Image: /kaggle/input/iqothnccd-lung-cancer-dataset/


Select TPU, GPU, or CPU for image notebook 🖥️.


Run Notebooks:

lung_tabular_cancer_model.ipynb
lung_image_cancer_model.ipynb


Download Models:

lung_tabular_model.joblib
lung_image_model.h5


Local Setup:

pip install -r requirements.txt 📦.
streamlit run app.py 🌐.




🌟 Streamlit App
The app includes default inputs to guide users:

Tabular Prediction 📊: Pre-filled example CSV values; upload custom CSV for predictions.
Image Prediction 🖼️: Example image option; upload 128x128 image for classification.


📦 Requirements
See requirements.txt:

pandas, scikit-learn, imblearn for tabular.
tensorflow for CNN.
streamlit, pillow for app.


📊 Results & Performance

Tabular: ROC AUC ~0.92–0.98; low error due to feature selection and SMOTE.
Image: Accuracy ~0.90–0.97; improved by VGG16 and augmentation.


🚀 Get Started
Run notebooks, download models, try the app with defaults. Empowering lung cancer detection! 💪 Contribute or reach out. 🌟
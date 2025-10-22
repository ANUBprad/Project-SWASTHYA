Project SWASTHYA 🚀
SWASTHYA ("health" in Hindi) is an open-source project for early cancer detection using ML and DL. It includes modules for blood, breast, cervical, colorectal, gastric, and lung cancers, leveraging tabular and image data (e.g., histopathology). Models achieve ~80–99% accuracy and are accessible via Jupyter/Kaggle notebooks and Streamlit apps.
📋 Overview

Goal: AI-driven cancer detection for research (not clinical use).
Approaches:
Tabular: Random Forest, XGBoost, Logistic Regression with SMOTE.
Image: CNNs (EfficientNetB0, ResNet50, VGG16) with transfer learning.


Features: Modular design, Streamlit apps, TPU/GPU support.

🗃️ Modules

Blood Cancer: CNN (EfficientNetB0) on ~3,200 images; ~95% accuracy. Outputs: blood_cancer_detection_model.h5, app.
Breast Cancer:
Tabular: UCI dataset, XGBoost (~95–99% ROC AUC).
Image: TPU-optimized CNN (~80–90% accuracy). Outputs: tabular_model.joblib, image_model.h5.


Cervical Cancer: Random Forest on 835 samples (~90–95% ROC AUC). Output: cervical_cancer_model.pkl.
Colorectal Cancer (Image): ResNet50 on histopathology (~high accuracy). Output: colon_cancer_model.h5.
Colorectal Cancer (Tabular): XGBoost with SMOTE (~94–96% accuracy). Outputs: colorectal_cancer_model.pkl, colorectal_cancer_scaler.pkl.
Gastric Cancer: EfficientNetB0 on histopathology (~90–94% accuracy). Output: Model, app.
Lung Cancer:
Tabular: XGBoost with RFE (~92–98% ROC AUC).
Image: VGG16-based CNN (~90–97% accuracy). Outputs: lung_tabular_model.joblib, lung_image_model.h5.



⚙️ Technologies

Python: TensorFlow/Keras, Scikit-learn, XGBoost, Streamlit.
Data: Pandas, NumPy, OpenCV.
Visualization: Matplotlib, Seaborn.
Environments: Jupyter/Kaggle (TPU/GPU).

🛠️ Setup

Clone: git clone https://github.com/ANUBprad/Project-SWASTHYA.git
Install: pip install -r requirements.txt
Datasets: Download from Kaggle, place in /data/ per module.
Train: Run notebooks (e.g., blood_cancer_detection.ipynb).
Predict: streamlit run app.py in module directories.

📊 Performance

Accuracy: ~80–99% (varies by module).
Error Rates: ~1–20%, minimized via augmentation, balancing.
Metrics: Accuracy, ROC AUC, precision, recall, F1-score.

🤝 Contributing
Fork, branch, and submit PRs for new modules, optimizations, or fixes.
📝 License
MIT License. Datasets subject to Kaggle terms.
👤 Contact

Maintainer: ANUBprad
Issues: GitHub issues or email.
Updated: October 22, 2025

Thank you for supporting SWASTHYA—advancing health with AI! 💪

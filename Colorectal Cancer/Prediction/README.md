# 🧬 Colorectal Cancer Prediction

This module is part of **Project SWASTHYA**, focusing on predicting colorectal cancer using patient clinical data.

---

## 📊 Dataset
**Source:** [Colorectal Cancer Patient Dataset on Kaggle](https://www.kaggle.com/datasets/amandam1/colorectal-cancer-patients)

The dataset contains anonymized patient data with demographic and diagnostic attributes used to predict cancer status.

---

## ⚙️ Libraries Used
- **pandas, numpy** – data handling  
- **matplotlib, seaborn** – visualization  
- **scikit-learn** – preprocessing, model training, evaluation  
- **imbalanced-learn** – SMOTE for class imbalance  
- **xgboost** – high-performance gradient boosting  
- **joblib** – model serialization  
- **streamlit** – web app interface  

---

## 🧪 Model Details
- **Algorithm:** XGBoost Classifier  
- **Preprocessing:**  
  - Encoded categorical features  
  - Standardized numeric columns  
  - Balanced classes using **SMOTE**  
- **Evaluation Metrics:** Accuracy, Confusion Matrix, Classification Report  

**Average Accuracy:** ~94–96% (depending on random split)

---

## 💾 Output Files
- `colorectal_cancer_model.pkl` → trained model  
- `colorectal_cancer_scaler.pkl` → fitted scaler  

---

## 🚀 Run the Streamlit App
To test the model interactively:
```bash
streamlit run app.py

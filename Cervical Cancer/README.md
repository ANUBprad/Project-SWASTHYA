Cervical Cancer Prediction Project 🚀
This project predicts cervical cancer risk using a streamlined Random Forest model in a Jupyter environment. A Streamlit app provides user-friendly predictions with default inputs. 🎉

📋 Project Overview
The project uses tabular data to predict cervical cancer risk (Biopsy: 0=healthy, 1=cancer). The Jupyter notebook preprocesses data, trains a Random Forest model, and saves it. The Streamlit app supports input via defaults, manual entry, or CSV upload.

🗃️ Dataset
Cervical Cancer Dataset 📈

Source: Kaggle Cervical Cancer Dataset
Description: 835 samples, 28 features (e.g., Age, Smokes, STDs), binary target (Biopsy: 0=healthy, 1=cancer).
Removed Columns: STDs: Time since first diagnosis, STDs: Time since last diagnosis, Dx, Dx:CIN, Dx:HPV, Hinselmann, Schiller, Citology (high missingness or redundant).
Class Distribution: ~93% healthy, ~7% cancer.
Local Path: Place cervical-cancer_csv.csv in data/cervical-cancer_csv.csv.


🤖 Model
Cervical Cancer Model (cervical_cancer_model.ipynb) 🧮

Algorithm: Random Forest with class weighting.
Preprocessing:
Median imputation for missing values.
Standard scaling for numeric features.


Evaluation Metrics: Precision, Recall, F1-Score, ROC AUC (~0.90–0.95).
Error Rate: ~5–10% (1 - F1-score).
Output: cervical_cancer_model.pkl.
Environment: Jupyter, Python 3.12.


🛠️ Setup Instructions

Download Dataset:

Get cervical-cancer_csv.csv from Kaggle.
Place in data/ (e.g., C:\Users\ANUBHAV\machine_learning\Swasthya\Cervical Cancer\data\).


Install Dependencies:
pip install -r requirements.txt


Run Notebook:

Open cervical_cancer_model.ipynb in Jupyter.
Update DATA_PATH if needed.
Run all cells to train and save cervical_cancer_model.pkl.


Run Streamlit App:
streamlit run app.py


Troubleshooting:

Version Mismatch Error (InconsistentVersionWarning or ValueError):
Install scikit-learn 1.2.2: pip install scikit-learn==1.2.2
Or retrain with scikit-learn 1.6.1 and update app.py to load the new model.


Ensure cervical_cancer_model.pkl is in the project directory.




🌟 Streamlit App

Tabular Prediction 📊: Pre-filled defaults (e.g., Age=18); upload CSV or enter manually for Biopsy prediction.


📦 Requirements
See requirements.txt:

pandas, numpy, scikit-learn==1.2.2, joblib for modeling.
streamlit, pillow for the app.


📊 Results & Performance

Random Forest: ROC AUC ~0.90–0.95; error ~5–10%.
Suitable for risk assessment (not diagnostic).


🚀 Get Started
Place the dataset in data/, run the notebook in Jupyter, and launch the app with defaults. Advancing cervical cancer awareness! 💪

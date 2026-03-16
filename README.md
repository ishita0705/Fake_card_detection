# Fake_card_detection
End-to-end Credit Card Fraud Detection using SQLite, XGBoost and Streamlit
# 🛡️ Credit Card Fraud Detection

An end-to-end machine learning project that detects fraudulent credit card 
transactions using SQL-powered feature engineering and XGBoost classification.

## 🔧 Tech Stack
- **SQLite** — data storage and feature engineering (CTEs, window functions)
- **Pandas** — data manipulation
- **SMOTE** — class imbalance handling
- **XGBoost** — fraud classification (ROC-AUC: 0.9798)
- **Streamlit** — interactive web app

## 📁 Project Flow
Kaggle CSV → SQLite DB → SQL Feature Engineering 
→ SMOTE → XGBoost → Predictions → Streamlit App

## 📊 Results
| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.973 |
| Random Forest | 0.969 |
| **XGBoost** | **0.980** |

## 🚀 Run the App
pip install -r requirements.txt
streamlit run app.py

## 📦 Dataset
[Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

<h1 align="center">📉 Customer Churn Prediction</h1>
<p align="center"> <a href="https://customerchurnprediction0110.streamlit.app/"><strong>🚀 Launch App</strong></a></p>

A Machine Learning project that predicts whether a telecom customer will leave (churn) or stay using Logistic Regression and Random Forest 
models. Includes full EDA, data preprocessing, model comparison, and evaluation.


# 🔍 Overview
Customer churn is one of the biggest challenges in the telecom industry. Losing a customer is far more expensive than retaining one. This project 
builds and compares 3 ML models to predict which customers are likely to churn, helping businesses take proactive action.


# 📊 Dataset
Name: Telco Customer Churn Dataset
Source: Kaggle
File: WA_Fn-UseC_-Telco-Customer-Churn.csv


# 🧠 ML Pipeline
```text
Load Dataset
     ↓
Exploratory Data Analysis (EDA)
     ↓
Data Cleaning (Fix TotalCharges, Drop nulls, Drop CustomerID)
     ↓
Label Encoding (Categorical → Numbers)
     ↓
Train Test Split (70% Train / 30% Test)
     ↓
Feature Scaling (StandardScaler)
     ↓
Train 3 Models
     ↓
Compare & Evaluate
     ↓
Best Model → Confusion Matrix + Report
```

# 🤖 Models Compared

| Model | Description |
| :--- | :--- |
| **Model 1** | Logistic Regression (`max_iter = 200`) |
| **Model 2** | Logistic Regression (`C = 0.5, max_iter = 200`) |
| **Model 3** | Random Forest (`n_estimators = 200`) |


# 🛠️ Tech Stack

| Tool | Purpose |
| :--- | :--- |
| **Python** | Core programming language |
| **Pandas** | Data loading, cleaning, manipulation |
| **NumPy** | Numerical computation |
| **Matplotlib** | Data visualizations |
| **Seaborn** | Advanced statistical visualizations |
| **Scikit-learn** | ML models, preprocessing, evaluation |



# 📄 Results
- 3 models trained and compared on the same dataset
- Models ranked by a weighted scoring system prioritising Recall and F1 Score
- Best model selected based on Overall Score
- Final evaluation includes Confusion Matrix and full Classification Report

<div align="center">

# 📉 Customer Churn Prediction

**An end-to-end machine learning app that predicts whether a telecom customer will stay or leave.**
<p align="center"> <a href="https://customerchurnprediction0110.streamlit.app/"><strong>🚀 Launch App</strong></a></p>
</div>

---

## 📖 Overview

Acquiring a new customer costs far more than keeping an existing one, so telecom companies need to know **who is about to leave before they do**.

This project trains and compares three classification models on the Telco Customer Churn dataset and serves the best one through an interactive **Streamlit web app**. Enter a customer's account details and get an instant churn prediction with an estimated probability.

### ✨ Key Features

- **Interactive prediction** – fill in a customer profile and get a churn / stay verdict with probability.
- **Automatic model selection** – three models are trained on startup and ranked by a weighted score that favours Recall and F1.
- **Leak-free pipeline** – preprocessing lives inside a scikit-learn `Pipeline`, so the test set never influences scaling or encoding.
- **Class-imbalance aware** – stratified split and balanced class weights for the Random Forest.
- **Full EDA notebook** – exploratory analysis and experiments in `Customer_churn.ipynb`.

---


## 📸 Screenshots

| Enter customer details and get an instant prediction |
| :---: |
| <img width="1850" height="1406" alt="Customer_Churn_Prediction01" src="https://github.com/user-attachments/assets/975b0d96-e00a-4658-8f3d-0c542d051e3f" /> |
| Compare all three models side by side |
| <img width="1841" height="777" alt="Screenshot 2026-12-16 184042" src="https://github.com/user-attachments/assets/665e060b-9ba9-43ac-9416-ad2f01c82219" /> |
| Explore the cleaned dataset and churn rate |
| <img width="1862" height="1078" alt="Customer_Churn03" src="https://github.com/user-attachments/assets/90ae47ee-570e-4862-bb21-24252edb50d5" /> |


## 📊 Dataset

| | |
| :--- | :--- |
| **Name** | Telco Customer Churn |
| **Source** | [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample data) |
| **File** | `WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| **Size** | 7,032 customers after cleaning, 19 input features |
| **Target** | `Churn` (Yes / No), about **26.6%** of customers churned |

**Feature groups:** demographics (gender, senior citizen, partner, dependents), account info (tenure, contract, payment method, paperless billing), services (phone, internet, security, backup, streaming) and charges (monthly, total).

---

## 🧠 ML Pipeline

```mermaid
flowchart LR
    A[Load CSV] --> B[Clean data<br/>fix TotalCharges, drop nulls & customerID]
    B --> C[Stratified split<br/>70% train / 30% test]
    C --> D[Preprocess<br/>impute + scale numeric, impute + one-hot categorical]
    D --> E[Train 3 models]
    E --> F[Weighted scoring]
    F --> G[Best model serves predictions]
```

**Weighted score used to pick the best model:**

| Metric | Weight |
| :--- | :---: |
| Accuracy | 20% |
| Precision | 20% |
| Recall | 30% |
| F1 Score | 30% |

Recall and F1 carry the most weight because missing a customer who is about to churn is more costly than a false alarm.

---

## 🤖 Models Compared

| Model | Configuration |
| :--- | :--- |
| Logistic Regression | `max_iter=500` |
| Logistic Regression (C=0.5) | Stronger regularisation, `max_iter=500` |
| Random Forest | `n_estimators=200`, `class_weight="balanced"` |

---

## 📈 Results

Evaluated on a held-out, stratified 30% test set (`random_state=42`):

| Model | Accuracy | Precision | Recall | F1 | Overall Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** 🏆 | **0.806** | **0.657** | 0.567 | **0.609** | **0.645** |
| Logistic Regression (C=0.5) | 0.804 | 0.652 | 0.565 | 0.606 | 0.642 |
| Random Forest (200 trees) | 0.766 | 0.553 | **0.633** | 0.590 | 0.631 |

**Takeaways**

- Plain Logistic Regression wins on the weighted score and is also the simplest and most interpretable model.
- Random Forest catches the most churners (highest recall) but raises more false alarms, so it is a good choice if retention outreach is cheap.
- The app displays these same numbers live in the **Model Comparison** tab.

---

## ⚡ Quick Start

**Prerequisites:** Python 3.9 or newer.

```bash
# 1. Clone the repository
git clone https://github.com/Abhiggh/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`. Models train automatically on first load and are cached afterwards.

---

## 🗂️ Project Structure

```text
Customer-Churn-Prediction/
├── app.py                                # Streamlit app: training, comparison, prediction
├── Customer_churn.ipynb                  # EDA and model experiments
├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Dataset
├── requirements.txt                      # Python dependencies                  
└── README.md
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
| :--- | :--- |
| **Python** | Core language |
| **Pandas / NumPy** | Data cleaning and manipulation |
| **Scikit-learn** | Pipelines, preprocessing, models, evaluation |
| **Streamlit** | Interactive web interface |
| **Matplotlib / Seaborn** | Visualisations in the notebook |

---

<div align="center">

If you found this project useful, consider giving it a ⭐

</div>

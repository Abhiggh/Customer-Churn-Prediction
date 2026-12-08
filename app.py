import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")

DATA_PATH = Path(__file__).parent / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data = data.dropna(subset=["TotalCharges"]).drop(columns=["customerID"])
    return data

@st.cache_resource
def train_models(data):
    X = data.drop(columns=["Churn"])
    y = data["Churn"].map({"No": 0, "Yes": 1})

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, categorical_features)
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
        "Logistic Regression (C=0.5)": LogisticRegression(C=0.5, max_iter=500, random_state=42),
        "Random Forest (200 trees)": RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced"
        )
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    fitted = {}
    rows = []
    weights = {"Accuracy": 0.20, "Precision": 0.20, "Recall": 0.30, "F1 Score": 0.30}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", preprocess), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1 Score": f1_score(y_test, pred, zero_division=0)
        }
        metrics["Overall Score"] = sum(metrics[k] * weights[k] for k in weights)
        rows.append(metrics)
        fitted[name] = pipe

    results = pd.DataFrame(rows).sort_values("Overall Score", ascending=False)
    best_name = results.iloc[0]["Model"]
    return fitted, results, best_name

try:
    data = load_data()
except Exception as e:
    st.error("Could not load the project dataset. Make sure the CSV is in the same folder as app.py.")
    st.exception(e)
    st.stop()

models, results, best_model_name = train_models(data)
best_model = models[best_model_name]

st.title("📉 Customer Churn Prediction")
st.write("Estimate whether a telecom customer is likely to leave based on their service and account details.")
st.caption("This app trains the project models on the included Telco Customer Churn dataset. Predictions are estimates, not guarantees.")

tab_predict, tab_models, tab_data = st.tabs(["Predict Churn", "Model Comparison", "Dataset"])

with tab_predict:
    st.subheader("Customer details")
    with st.form("customer_input"):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Has partner?", ["Yes", "No"])
            dependents = st.selectbox("Has dependents?", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        with c2:
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online security", ["Yes", "No", "No internet service"])
            online_backup = st.selectbox("Online backup", ["Yes", "No", "No internet service"])
            device_protection = st.selectbox("Device protection", ["Yes", "No", "No internet service"])
            tech_support = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            streaming_movies = st.selectbox("Streaming movies", ["Yes", "No", "No internet service"])
        with c3:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox("Payment method", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            monthly = st.number_input("Monthly charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
            total = st.number_input("Total charges ($)", min_value=0.0, max_value=100000.0, value=float(monthly * tenure), step=10.0)

        submitted = st.form_submit_button("Predict churn", type="primary")

    if submitted:
        customer = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple_lines,
            "InternetService": internet, "OnlineSecurity": online_security, "OnlineBackup": online_backup,
            "DeviceProtection": device_protection, "TechSupport": tech_support, "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies, "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total
        }])
        probability = float(best_model.predict_proba(customer)[0][1])
        prediction = int(best_model.predict(customer)[0])
        if prediction == 1:
            st.error(f"Predicted: Likely to churn — {probability:.1%} estimated churn probability")
            st.write("Consider reviewing contract options, service issues, and customer support needs.")
        else:
            st.success(f"Predicted: Likely to stay — {(1-probability):.1%} estimated probability of staying")
        st.caption(f"Selected model: {best_model_name}. The probability is a model estimate.")

with tab_models:
    st.subheader("Test-set model comparison")
    st.write("Models are ranked using the weighted score described in the project: Accuracy 20%, Precision 20%, Recall 30%, and F1 30%.")
    st.dataframe(results.style.format({c: "{:.3f}" for c in results.columns if c != "Model"}), use_container_width=True, hide_index=True)
    st.metric("Best model", best_model_name)
    st.caption("Evaluation uses a stratified 70/30 train-test split with random_state=42.")

with tab_data:
    st.subheader("Dataset overview")
    m1, m2, m3 = st.columns(3)
    m1.metric("Customers", f"{len(data):,}")
    m2.metric("Input features", f"{data.shape[1]-1}")
    m3.metric("Churn rate", f"{(data['Churn']=='Yes').mean():.1%}")
    st.dataframe(data.head(100), use_container_width=True)
    st.caption("Preview shows the first 100 cleaned records. Customer IDs are excluded from modeling.")

st.divider()
st.caption("Built with Python, Streamlit and scikit-learn.")

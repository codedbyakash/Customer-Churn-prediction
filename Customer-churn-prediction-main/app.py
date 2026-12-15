import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="centered"
)

st.title("Customer Churn Prediction")
st.write("Predict customer churn using Machine Learning Models")

@st.cache_resource
def load_models():
    lr = joblib.load("models/logistic_regression.pkl")
    rf= joblib.load("models/random_forest.pkl")
    xb= joblib.load("models/xgboost.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return lr, rf, xb, scaler

lr, rf, xb, scaler = load_models()

@st.cache_data
def load_columns():
    df = pd.read_csv("datasets/EDA_data.csv")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

    df['avg_monthly_spend'] = df['TotalCharges'] / (df['tenure'] + 1)
    df['tenure_group'] = pd.cut(
        df['tenure'],
        bins=[0,12,24,36,48,60,72],
        labels=['0-1yr','1-2yr','2-3yr','3-4yr','4-5yr','5-6yr']
    )

    X = df.drop(columns=['customerID','Churn','Churn_num'])
    X = pd.get_dummies(X, drop_first=True)
    return X.columns

columns = load_columns()

st.subheader("Model Selection")
model_choice = st.selectbox(
    "Select Model",
    ["Logistic Regression", "Random Forest", "XGBoost"]
)

st.subheader("Customer Information")

tenure = st.slider("Tenure (Months)", 0, 72, 12)
monthly_charges = st.slider("Monthly Charges", 20.0, 120.0, 70.0)
total_charges = st.number_input("Total Charges", min_value=0.0, value=1000.0)

senior = st.selectbox("Senior Citizen", ["No", "Yes"])
partner = st.selectbox("Partner", ["No", "Yes"])
dependents = st.selectbox("Dependents", ["No", "Yes"])

contract = st.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"]
)

internet = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])

paperless = st.selectbox("Paperless Billing", ["No", "Yes"])

payment = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

input_dict = {
    "SeniorCitizen": 1 if senior == "Yes" else 0,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "InternetService": internet,
    "OnlineSecurity": online_security,
    "TechSupport": tech_support,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges
}

input_df = pd.DataFrame([input_dict])

input_df['avg_monthly_spend'] = input_df['TotalCharges'] / (input_df['tenure'] + 1)

input_df['tenure_group'] = pd.cut(
    input_df['tenure'],
    bins=[0,12,24,36,48,60,72],
    labels=['0-1yr','1-2yr','2-3yr','3-4yr','4-5yr','5-6yr']
)

input_df = pd.get_dummies(input_df)
input_df = input_df.reindex(columns=columns, fill_value=0)

if st.button("Predict"):
    input_scaled = scaler.transform(input_df)
    
    # Select model based on user choice
    if model_choice == "Logistic Regression":
        model = lr
    elif model_choice == "Random Forest":
        model = rf
    else: 
        model = xb
    
    churn_prob = model.predict_proba(input_scaled)[0][1]

    st.subheader("Prediction Result")
    st.write(f"**Model Used:** {model_choice}")
    st.write(f"Churn Probability: {churn_prob:.2%}")

    if churn_prob > 0.5:
        st.write("Customer is likely to churn")
    else:
        st.write("Customer is unlikely to churn")


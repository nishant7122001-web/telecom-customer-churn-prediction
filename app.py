import streamlit as st
import pandas as pd
import joblib

# ============================================
# LOAD MODEL
# ============================================

model = joblib.load(
    "churn_model.pkl"
)

feature_columns = joblib.load(
    "feature_columns.pkl"
)

# ============================================
# PAGE CONFIG
# ============================================

st.set_page_config(
    page_title="Advanced Churn Prediction",
    layout="wide"
)

# ============================================
# TITLE
# ============================================

st.title(
    "Advanced Telco Customer Churn Prediction"
)

st.markdown("""
This dashboard predicts customer churn using:
- XGBoost
- SMOTE
- Hyperparameter Tuning
- Feature Engineering
""")

# ============================================
# SIDEBAR
# ============================================

st.sidebar.header("Customer Information")

gender = st.sidebar.selectbox(
    "Gender",
    ["Female", "Male"]
)

SeniorCitizen = st.sidebar.selectbox(
    "Senior Citizen",
    [0,1]
)

Partner = st.sidebar.selectbox(
    "Partner",
    ["No", "Yes"]
)

Dependents = st.sidebar.selectbox(
    "Dependents",
    ["No", "Yes"]
)

tenure = st.sidebar.slider(
    "Tenure",
    0,
    72,
    12
)

PhoneService = st.sidebar.selectbox(
    "Phone Service",
    ["No", "Yes"]
)

MultipleLines = st.sidebar.selectbox(
    "Multiple Lines",
    ["No", "Yes"]
)

InternetService = st.sidebar.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

OnlineSecurity = st.sidebar.selectbox(
    "Online Security",
    ["No", "Yes"]
)

OnlineBackup = st.sidebar.selectbox(
    "Online Backup",
    ["No", "Yes"]
)

DeviceProtection = st.sidebar.selectbox(
    "Device Protection",
    ["No", "Yes"]
)

TechSupport = st.sidebar.selectbox(
    "Tech Support",
    ["No", "Yes"]
)

StreamingTV = st.sidebar.selectbox(
    "Streaming TV",
    ["No", "Yes"]
)

StreamingMovies = st.sidebar.selectbox(
    "Streaming Movies",
    ["No", "Yes"]
)

Contract = st.sidebar.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

PaperlessBilling = st.sidebar.selectbox(
    "Paperless Billing",
    ["No", "Yes"]
)

PaymentMethod = st.sidebar.selectbox(
    "Payment Method",
    [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check"
    ]
)

MonthlyCharges = st.sidebar.slider(
    "Monthly Charges",
    18.0,
    120.0,
    70.0
)

TotalCharges = st.sidebar.slider(
    "Total Charges",
    0.0,
    9000.0,
    1500.0
)

# ============================================
# ENCODING MAPS
# ============================================

binary_map = {
    "No":0,
    "Yes":1,
    "Female":0,
    "Male":1
}

internet_map = {
    "DSL":0,
    "Fiber optic":1,
    "No":2
}

contract_map = {
    "Month-to-month":0,
    "One year":1,
    "Two year":2
}

payment_map = {
    "Bank transfer (automatic)":0,
    "Credit card (automatic)":1,
    "Electronic check":2,
    "Mailed check":3
}

# ============================================
# FEATURE ENGINEERING
# ============================================

AvgMonthlySpend = (
    TotalCharges / (tenure + 1)
)

IsNewCustomer = (
    1 if tenure < 12 else 0
)

# ============================================
# PREDICTION BUTTON
# ============================================

if st.button("Predict Churn"):

    input_data = pd.DataFrame([[
        binary_map[gender],
        SeniorCitizen,
        binary_map[Partner],
        binary_map[Dependents],
        tenure,
        binary_map[PhoneService],
        binary_map[MultipleLines],
        internet_map[InternetService],
        binary_map[OnlineSecurity],
        binary_map[OnlineBackup],
        binary_map[DeviceProtection],
        binary_map[TechSupport],
        binary_map[StreamingTV],
        binary_map[StreamingMovies],
        contract_map[Contract],
        binary_map[PaperlessBilling],
        payment_map[PaymentMethod],
        MonthlyCharges,
        TotalCharges,
        AvgMonthlySpend,
        IsNewCustomer
    ]], columns=feature_columns)

    prediction = model.predict(
        input_data
    )[0]

    probability = model.predict_proba(
        input_data
    )[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(
            "Customer is likely to churn"
        )
    else:
        st.success(
            "Customer is likely to stay"
        )

    st.subheader("Churn Probability")

    st.progress(float(probability))

    st.write(
        f"Probability of Churn: {probability:.2%}"
    )

    # Risk level

    if probability < 0.3:
        st.success("Low Risk Customer")

    elif probability < 0.7:
        st.warning("Medium Risk Customer")

    else:
        st.error("High Risk Customer")

    st.subheader("Customer Information")

    st.dataframe(input_data)
   
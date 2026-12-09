import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn Prediction", page_icon="📉")


@st.cache_resource
def load_pipeline():
    # One file holds scaling + encoding + model, so the app can never drift from training
    return joblib.load("churn_pipeline.pkl")


pipeline = load_pipeline()

st.title("📉 Customer Churn Prediction")
st.write("Enter customer details and click **Predict** to estimate the probability of churn.")
st.caption("Trained on a synthetic 1,000-customer dataset, so treat results as a demo.")
st.divider()

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=40)
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=130, value=12)
    monthly_charge = st.number_input("Monthly charge", min_value=30.0, max_value=150.0, value=70.0)
    gender = st.selectbox("Gender", ["Male", "Female"])
with col2:
    contract = st.selectbox("Contract type", ["Month-to-Month", "One-Year", "Two-Year"])
    internet = st.selectbox("Internet service", ["Fiber Optic", "DSL", "None"])
    tech_support = st.selectbox("Tech support", ["Yes", "No"])

st.divider()

if st.button("Predict!", type="primary"):
    customer = pd.DataFrame([{
        "Age": age,
        "Tenure": tenure,
        "MonthlyCharges": monthly_charge,
        "Gender": gender,
        "ContractType": contract,
        "InternetService": internet,
        "TechSupport": tech_support,
    }])
    churn_prob = float(pipeline.predict_proba(customer)[0, 1])

    if churn_prob >= 0.5:
        st.error(f"⚠️ Likely to churn ({churn_prob:.0%} probability)")
    else:
        st.success(f"✅ Likely to stay ({1 - churn_prob:.0%} probability)")
    st.progress(churn_prob, text=f"Churn probability: {churn_prob:.1%}")
else:
    st.info("Fill in the details above and press Predict.")

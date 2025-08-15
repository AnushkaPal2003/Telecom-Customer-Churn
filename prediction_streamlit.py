import streamlit as st
import pandas as pd
from joblib import load
import io

# Load model, scaler, and feature list
selected_model_name = 'Random Forest'
selected_model = load('model_rforest.joblib')
scaler, scaler_columns = load('scaler_with_columns.joblib')
feature_list = load('feature_list.joblib')

# App title and description
st.title("📞 Telecom Churn Prediction Dashboard")
st.markdown("""
This dashboard uses a trained **Random Forest classifier** to estimate the likelihood of customer churn based on service and demographic features.  
Perfect for telecom analysts, product managers, and recruiters evaluating model deployment skills.
""")

# Sidebar for inputs
st.sidebar.header("📋 Customer Information")
senior = st.sidebar.selectbox("Senior Citizen", [0, 1])
tenure = st.sidebar.number_input("Tenure (months)", value=6)
monthly = st.sidebar.number_input("Monthly Charges", value=65.5)
total = st.sidebar.number_input("Total Charges", value=390.0)
gender = st.sidebar.selectbox("Gender", ['Male', 'Female'])
partner = st.sidebar.selectbox("Has Partner?", ['Yes', 'No'])
dependents = st.sidebar.selectbox("Has Dependents?", ['Yes', 'No'])
phone = st.sidebar.selectbox("Phone Service", ['Yes', 'No'])
multiple_lines = st.sidebar.selectbox("Multiple Lines", ['Yes', 'No phone service', 'No'])
internet = st.sidebar.selectbox("Internet Service", ['Fiber optic', 'DSL', 'No'])
contract = st.sidebar.selectbox("Contract Type", ['Month-to-month', 'One year', 'Two year'])
paperless = st.sidebar.selectbox("Paperless Billing", ['Yes', 'No'])
payment = st.sidebar.selectbox("Payment Method", [
    'Electronic check', 'Mailed check',
    'Credit card (automatic)', 'Bank transfer (automatic)'
])

# One-hot encode categorical inputs
input_dict = {
    'SeniorCitizen': senior,
    'tenure': tenure,
    'MonthlyCharges': monthly,
    'TotalCharges': total,
    f'gender_{gender}': 1,
    f'Partner_{partner}': 1,
    f'Dependents_{dependents}': 1,
    f'PhoneService_{phone}': 1,
    f'MultipleLines_{multiple_lines}': 1,
    f'InternetService_{internet}': 1,
    f'Contract_{contract}': 1,
    f'PaperlessBilling_{paperless}': 1,
    f'PaymentMethod_{payment}': 1
}

# Create input DataFrame
input_df = pd.DataFrame([input_dict])

# Add missing columns and reorder
for col in feature_list:
    if col not in input_df:
        input_df[col] = 0
input_df = input_df[feature_list]

# Scale numerical columns
input_df[scaler_columns] = scaler.transform(input_df[scaler_columns])

# Unified prediction and output
if st.button("🔍 Predict Churn"):
    churn_prob = selected_model.predict_proba(input_df)[0][1]
    churn_label = selected_model.predict(input_df)[0]

    # Results
    st.subheader("📊 Prediction Results")
    st.metric(label="Churn Probability", value=f"{churn_prob:.2%}")
    st.write(f"**Prediction using {selected_model_name}:** {'🛑 Churn' if churn_label == 1 else '✅ No Churn'}")

    # Confidence interpretation
    if churn_prob > 0.85:
        st.warning("🚨 Very high churn risk. Immediate retention action recommended.")
    elif churn_prob > 0.65:
        st.info("⚠️ Elevated churn risk. Customer may be dissatisfied.")
    elif churn_prob > 0.4:
        st.info("🟡 Moderate churn risk. Monitor engagement and satisfaction.")
    else:
        st.success("🟢 Low churn risk. Customer likely to remain loyal.")

    # Show processed input
    st.subheader("📄 Encoded & Scaled Input Data")
    st.dataframe(input_df)

    # Download report
    report = pd.DataFrame({
        'Feature': input_df.columns,
        'Value': input_df.iloc[0].values
    })
    report['Prediction'] = ['Churn' if churn_label == 1 else 'No Churn'] * len(report)
    csv = report.to_csv(index=False)
    st.download_button("📥 Download Prediction Report", data=csv, file_name="churn_prediction_report.csv", mime="text/csv")
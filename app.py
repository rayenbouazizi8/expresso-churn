import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/churn_model.pkl")

st.set_page_config(page_title="Expresso Churn Prediction")

st.title(" Expresso Churn Prediction App")
st.write("Enter customer information and click Predict")

inputs = {}

st.subheader("Customer Features")

for feature in model.named_steps["preprocessor"].feature_names_in_:
    inputs[feature] = st.text_input(feature)

if st.button("Predict"):
    input_df = pd.DataFrame([inputs])

    for col in input_df.columns:
        try:
            input_df[col] = pd.to_numeric(input_df[col])
        except:
            pass

    prediction = model.predict(input_df)[0]
    st.success(f"Prediction: {prediction}")

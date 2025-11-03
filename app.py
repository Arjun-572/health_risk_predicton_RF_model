import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("health_risk_model.pkl", "rb"))

st.title("🩺 Health Risk Prediction App")

st.write("Answer the following questions with Yes or No:")

sleep = st.selectbox("Do you sleep well?", ["Yes", "No"])
smoking = st.selectbox("Do you smoke?", ["Yes", "No"])
alcohol = st.selectbox("Do you drink alcohol?", ["Yes", "No"])
bad_habits = st.selectbox("Do you have bad habits (junk food, late nights, etc.)?", ["Yes", "No"])
exercise = st.selectbox("Do you exercise regularly?", ["Yes", "No"])

def encode(x): 
    return 1 if x == "Yes" else 0

inputs = np.array([[encode(sleep), encode(smoking), encode(alcohol), encode(bad_habits), encode(exercise)]])

if st.button("Predict Health Risk"):
    prediction = model.predict(inputs)[0]
    result = "High Risk 😟" if prediction == 1 else "Low Risk 😊"
    st.subheader(f"Your predicted health risk: **{result}**")

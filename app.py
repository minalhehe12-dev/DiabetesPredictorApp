import streamlit as st
import joblib
import numpy as np

# -----------------------------
# Load trained model and scaler
# -----------------------------
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

# -----------------------------
# Page Title
# -----------------------------
st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺")

st.title("🩺 Diabetes Prediction System")
st.write(
    "Enter the patient's clinical information below and click **Predict**."
)

st.markdown("---")

# -----------------------------
# User Inputs
# -----------------------------

pregnancies = st.number_input(
    "Pregnancies",
    min_value=0,
    max_value=20,
    value=1
)

glucose = st.number_input(
    "Glucose",
    min_value=0,
    max_value=300,
    value=120
)

blood_pressure = st.number_input(
    "Blood Pressure",
    min_value=0,
    max_value=200,
    value=70
)

skin_thickness = st.number_input(
    "Skin Thickness",
    min_value=0,
    max_value=100,
    value=20
)

insulin = st.number_input(
    "Insulin",
    min_value=0,
    max_value=900,
    value=80
)

bmi = st.number_input(
    "BMI",
    min_value=0.0,
    max_value=70.0,
    value=25.0
)

dpf = st.number_input(
    "Diabetes Pedigree Function",
    min_value=0.000,
    max_value=3.000,
    value=0.50,
    format="%.3f"
)

age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=30
)

st.markdown("---")

# -----------------------------
# Prediction Button
# -----------------------------

if st.button("Predict"):

    patient = np.array([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        dpf,
        age
    ]])

    # Scale input
    patient_scaled = scaler.transform(patient)

    # Predict class
    prediction = model.predict(patient_scaled)

    # Predict probability
    probability = model.predict_proba(patient_scaled)

    diabetes_probability = probability[0][1] * 100

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Diabetes")
    else:
        st.success("✅ Low Risk of Diabetes")

    st.write(
        f"**Estimated Probability of Diabetes:** {diabetes_probability:.2f}%"
    )

    st.progress(float(diabetes_probability / 100))

st.markdown("---")

st.caption(
    "This model is for educational purposes only and should not be used for medical diagnosis."
)
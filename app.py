import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf

# -------------------------------
# Load Model
# -------------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model.h5", compile=False)
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model

model = load_model()

# -------------------------------
# Preprocessing (9 features total)
# -------------------------------
def preprocess_input(data: pd.DataFrame):
    # Geography (France, Germany, Spain) → 3 one-hot
    geo = [0, 0, 0]
    if data["Geography"].iloc[0] == "France":
        geo = [1, 0, 0]
    elif data["Geography"].iloc[0] == "Germany":
        geo = [0, 1, 0]
    elif data["Geography"].iloc[0] == "Spain":
        geo = [0, 0, 1]

    # Gender (Male=1, Female=0) → 1 column
    gender = [1] if data["Gender"].iloc[0] == "Male" else [0]

    # Numeric features (5 total)
    numeric = [
        float(data["CreditScore"].iloc[0]),
        float(data["Age"].iloc[0]),
        float(data["Tenure"].iloc[0]),
        float(data["Balance"].iloc[0]),
        float(data["NumOfProducts"].iloc[0]),
    ]

    # Final input shape (1, 9)
    final_input = np.array(geo + gender + numeric).reshape(1, -1)
    return final_input

# -------------------------------
# 🎨 Streamlit UI
# -------------------------------
st.set_page_config(page_title="💰 Salary Prediction App", layout="centered")

st.title("💰 Customer Salary Prediction (Pakistan Bank Range)")
st.write("Fill in the details below to estimate salary (20,000 – 150,000 PKR).")

# -------------------------------
# Input fields
# -------------------------------
geography = st.selectbox("🌍 Geography", ["France", "Germany", "Spain"])
gender = st.selectbox("👤 Gender", ["Male", "Female"])
credit_score = st.number_input("📊 Credit Score", min_value=300, max_value=900, value=600)
age = st.number_input("🎂 Age", min_value=18, max_value=100, value=30)
tenure = st.number_input("📅 Tenure (Years)", min_value=0, max_value=10, value=5)
balance = st.number_input("💰 Balance", min_value=0.0, value=50000.0, step=1000.0)
num_products = st.number_input("📦 Number of Products", min_value=1, max_value=4, value=1)

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔮 Predict Salary"):
    try:
        input_data = pd.DataFrame([{
            "Geography": geography,
            "Gender": gender,
            "CreditScore": credit_score,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": num_products,
        }])

        # Preprocess input
        input_processed = preprocess_input(input_data)

        # Predict
        pred_salary = model.predict(input_processed, verbose=0)[0][0]

        # Debug: show raw model output
        st.write(f"⚙️ Raw model output: {pred_salary:.4f}")

        # Scale dynamically (assuming model outputs in [0–10], adjust if needed)
        min_model, max_model = 0, 10
        salary_scaled = np.interp(pred_salary, [min_model, max_model], [20000, 150000])

        # Add random variation (±15%)
        noise = np.random.uniform(0.85, 1.15)
        salary_final = salary_scaled * noise

        # Clip into valid PKR range
        salary_final = np.clip(salary_final, 20000, 150000)

        st.success(f"💰 Estimated Salary: **PKR {salary_final:,.0f}**")

    except Exception as e:
        st.error(f"⚠️ Error: {str(e)}")
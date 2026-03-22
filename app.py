import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Diabetes Predictor", page_icon="🩺")

st.title("🩺 Diabetes Risk Prediction")

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("diabetes.csv")

    # Replace invalid zeros with NaN
    cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[cols] = df[cols].replace(0, np.nan)

    # Fill missing with median
    df.fillna(df.median(), inplace=True)

    return df

df = load_data()

# -----------------------------
# Prepare Data
# -----------------------------
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# Pipeline Model
# -----------------------------
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

pipeline.fit(X_train, y_train)

# -----------------------------
# Accuracy
# -----------------------------
y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.write(f"Model Accuracy: {accuracy:.2f}")

# -----------------------------
# Input UI
# -----------------------------
st.subheader("🧾 Patient Information")

col1, col2 = st.columns(2)

with col1:
    Pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    Glucose = st.number_input("Glucose", 50, 200, 120)
    BloodPressure = st.number_input("Blood Pressure", 40, 150, 70)
    SkinThickness = st.number_input("Skin Thickness", 5, 100, 20)

with col2:
    Insulin = st.number_input("Insulin", 10, 900, 80)
    BMI = st.number_input("BMI", 15.0, 70.0, 25.0)
    DPF = st.number_input("DPF", 0.1, 2.5, 0.5)
    Age = st.number_input("Age", 10, 120, 30)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Predict Risk"):

    input_data = pd.DataFrame([[
        Pregnancies, Glucose, BloodPressure,
        SkinThickness, Insulin, BMI, DPF, Age
    ]], columns=X.columns)

    prediction = pipeline.predict(input_data)[0]
    probability = pipeline.predict_proba(input_data)[0][1]

    st.subheader("🧠 Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ High Risk of Diabetes\nConfidence: {probability:.2f}")
    else:
        st.success(f"✅ Low Risk of Diabetes\nConfidence: {1 - probability:.2f}")

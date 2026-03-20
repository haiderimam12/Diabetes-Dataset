import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Diabetes Predictor", page_icon="🩺", layout="centered")

st.title("🩺 Diabetes Risk Prediction")
st.markdown("Enter patient details to predict diabetes risk.")

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("diabetes.csv")
    return df

df = load_data()

# -----------------------------
# Prepare Data
# -----------------------------
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train Model
# -----------------------------
model = LogisticRegression(max_iter=1000, solver='liblinear')
model.fit(X_train, y_train)

# -----------------------------
# Accuracy
# -----------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# -----------------------------
# Input UI
# -----------------------------
st.subheader("🧾 Patient Information")

col1, col2 = st.columns(2)

with col1:
    Pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    Glucose = st.number_input("Glucose", 0, 200, 120)
    BloodPressure = st.number_input("Blood Pressure", 0, 150, 70)
    SkinThickness = st.number_input("Skin Thickness", 0, 100, 20)

with col2:
    Insulin = st.number_input("Insulin", 0, 900, 80)
    BMI = st.number_input("BMI", 0.0, 70.0, 25.0)
    DiabetesPedigreeFunction = st.number_input("DPF", 0.0, 2.5, 0.5)
    Age = st.number_input("Age", 1, 120, 30)

# -----------------------------
# Prediction Button
# -----------------------------
st.markdown("---")

if st.button("🔍 Predict Risk"):

    input_data = pd.DataFrame([[
        Pregnancies,
        Glucose,
        BloodPressure,
        SkinThickness,
        Insulin,
        BMI,
        DiabetesPedigreeFunction,
        Age
    ]], columns=X.columns)

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("🧠 Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ High Risk of Diabetes\n\nConfidence: {probability:.2f}")
    else:
        st.success(f"✅ Low Risk of Diabetes\n\nConfidence: {1 - probability:.2f}")
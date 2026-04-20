import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Load model
model = joblib.load("model.joblib")
scaler = joblib.load("scaler.joblib")

st.set_page_config(page_title="Student Evaluator", layout="wide")

# 🎯 SIDEBAR
st.sidebar.title("📘 About This App")
st.sidebar.write("ANN-based Student Performance Predictor")
st.sidebar.write("Model: MLPClassifier")
st.sidebar.write("Inputs: 5 Features")

# 🎓 TITLE
st.markdown("<h1 style='text-align:center;'>🎓 Student Performance Evaluator</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>ANN-Based Pass / Fail Predictor</p>", unsafe_allow_html=True)

st.info("Enter student data below. The ANN model will predict the result instantly.")

# 🎯 INPUT SECTION
st.subheader("📊 Student Input Features")

col1, col2 = st.columns(2)

with col1:
    attendance = st.slider("Attendance (%)", 0, 100, 70)
    assignment = st.slider("Assignment Score", 0, 100, 60)
    quiz = st.slider("Quiz Score", 0, 100, 60)

with col2:
    mid = st.slider("Mid-Term Score", 0, 100, 60)
    study_hours = st.slider("Study Hours / Week", 0, 50, 10)

# 🚀 BUTTON
if st.button("🚀 Evaluate Student"):

    # Prepare input
    data = [[attendance, assignment, quiz, mid, study_hours]]
    scaled = scaler.transform(data)

    prediction = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0]

    confidence = max(prob) * 100

    # 🎯 PERFORMANCE LEVEL
    if confidence > 80:
        level = "High Performance"
    elif confidence > 60:
        level = "Medium Performance"
    else:
        level = "Low Performance"

    # 🎨 RESULT BOX
    if str(prediction).lower() in ["pass", "1"]:
        st.markdown(f"""
        <div style="background-color:#d4edda;padding:20px;border-radius:10px">
        <h2 style="color:green;">✅ Prediction: PASS</h2>
        <p><b>Confidence:</b> {confidence:.1f}%</p>
        <p><b>Performance Tier:</b> {level}</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="background-color:#f8d7da;padding:20px;border-radius:10px">
        <h2 style="color:red;">❌ Prediction: FAIL</h2>
        <p><b>Confidence:</b> {confidence:.1f}%</p>
        <p><b>Performance Tier:</b> {level}</p>
        </div>
        """, unsafe_allow_html=True)

    # 📊 INPUT SUMMARY
    st.subheader("📋 Input Summary")

    df = pd.DataFrame({
        "Attendance": [attendance],
        "Assignment": [assignment],
        "Quiz": [quiz],
        "Mid": [mid],
        "Study Hours": [study_hours]
    })

    st.table(df)

    # 📉 PROBABILITY GRAPH
    st.subheader("📈 Prediction Probability")

    labels = model.classes_
    values = prob

    fig, ax = plt.subplots()
    ax.bar(labels, values)
    ax.set_ylabel("Probability")
    st.pyplot(fig)
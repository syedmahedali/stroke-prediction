
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Stroke Prediction System",
    page_icon="❤️",
    layout="wide"
)

# ------------------ CUSTOM CSS ------------------
st.markdown("""
<style>

.stApp{
    background: linear-gradient(135deg,#eef2ff,#dbeafe);
}

.main-title{
    font-size:42px;
    font-weight:bold;
    color:#0f172a;
    text-align:center;
}

.sub{
    text-align:center;
    color:#475569;
    font-size:18px;
}

.card{
background:white;
padding:25px;
border-radius:15px;
box-shadow:0px 8px 18px rgba(0,0,0,0.15);
margin-bottom:20px;
}

.result{
padding:20px;
border-radius:10px;
font-size:25px;
font-weight:bold;
text-align:center;
}

.footer{
text-align:center;
padding:20px;
color:gray;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = joblib.load("logistic_model.pkl")

# ---------------- TITLE ----------------

st.markdown("<p class='main-title'>🫀 Stroke Prediction System</p>", unsafe_allow_html=True)

st.markdown("<p class='sub'>Machine Learning based Stroke Risk Prediction using Logistic Regression</p>", unsafe_allow_html=True)

st.write("")

# ---------------- SIDEBAR ----------------

st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2966/2966486.png", width=120)

st.sidebar.title("About")

st.sidebar.info("""
This application predicts the possibility of Stroke using Machine Learning.

Model Used:
- Logistic Regression

Developed with Streamlit
""")

# ---------------- INPUTS ----------------

st.markdown("<div class='card'>", unsafe_allow_html=True)

col1,col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male","Female","Other"]
    )

    age = st.number_input(
        "Age",
        1,
        100,
        30
    )

    hypertension = st.selectbox(
        "Hypertension",
        ["No","Yes"]
    )

    heart = st.selectbox(
        "Heart Disease",
        ["No","Yes"]
    )

    married = st.selectbox(
        "Ever Married",
        ["No","Yes"]
    )

with col2:

    work = st.selectbox(
        "Work Type",
        ["Govt_job","Never_worked","Private","Self-employed","children"]
    )

    residence = st.selectbox(
        "Residence Type",
        ["Rural","Urban"]
    )

    glucose = st.number_input(
        "Average Glucose Level",
        40.0,
        300.0,
        100.0
    )

    bmi = st.number_input(
        "BMI",
        10.0,
        70.0,
        25.0
    )

    smoking = st.selectbox(
        "Smoking Status",
        ["Unknown","Formerly smoked","Never smoked","Smokes"]
    )

st.markdown("</div>", unsafe_allow_html=True)

# ---------------- ENCODING ----------------

gender_map={
"Female":0,
"Male":1,
"Other":2
}

married_map={
"No":0,
"Yes":1
}

work_map={
"Govt_job":0,
"Never_worked":1,
"Private":2,
"Self-employed":3,
"children":4
}

residence_map={
"Rural":0,
"Urban":1
}

smoke_map={
"Formerly smoked":0,
"Never smoked":1,
"Smokes":2,
"Unknown":3
}

# Dummy ID
id_value = 99999

input_data = np.array([[
id_value,
gender_map[gender],
age,
hypertension=="Yes",
heart=="Yes",
married_map[married],
work_map[work],
residence_map[residence],
glucose,
bmi,
smoke_map[smoking]
]])

# ---------------- BUTTON ----------------

if st.button("🔍 Predict Stroke Risk", use_container_width=True):

    with st.spinner("Predicting..."):

        prediction = model.predict(input_data)

        probability = model.predict_proba(input_data)[0][1]

    st.write("")

    if prediction[0]==1:

        st.markdown(f"""
        <div class='result' style='background:#fee2e2;color:#b91c1c'>
        ⚠ High Risk of Stroke
        <br><br>
        Probability : {probability*100:.2f}%
        </div>
        """,unsafe_allow_html=True)

    else:

        st.markdown(f"""
        <div class='result' style='background:#dcfce7;color:#15803d'>
        ✅ Low Risk of Stroke
        <br><br>
        Probability : {probability*100:.2f}%
        </div>
        """,unsafe_allow_html=True)

    st.progress(float(probability))

    st.success("Prediction Completed")

# ---------------- FOOTER ----------------

st.markdown("""
<div class='footer'>
Made using ❤️ Streamlit | Logistic Regression | Machine Learning
</div>
""",unsafe_allow_html=True)
import streamlit as st

from src.preprocessing import (
    load_data,
    preprocess_data
)

from src.predict import (
    predict_heart_disease
)


# LOAD DATA

df = load_data()

X, y, scaler = preprocess_data(df)


st.set_page_config(
    page_title='Heart Disease Prediction using SVC',
    layout='centered'
)

st.title(
    'Heart Disease Prediction using SVC'
)


# INPUTS

age = st.number_input(
    'Age',
    min_value=1,
    max_value=120
)

sex = st.selectbox(
    'Sex',
    [0, 1]
)

cp = st.selectbox(
    'Chest Pain Type',
    [0, 1, 2, 3]
)

trestbps = st.number_input(
    'Resting Blood Pressure'
)

chol = st.number_input(
    'Cholesterol'
)

fbs = st.selectbox(
    'Fasting Blood Sugar',
    [0, 1]
)

restecg = st.selectbox(
    'Rest ECG',
    [0, 1, 2]
)

thalach = st.number_input(
    'Maximum Heart Rate'
)

exang = st.selectbox(
    'Exercise Induced Angina',
    [0, 1]
)

oldpeak = st.number_input(
    'Old Peak',
    step=0.1
)

slope = st.selectbox(
    'Slope',
    [0, 1, 2]
)

ca = st.selectbox(
    'CA',
    [0, 1, 2, 3, 4]
)

thal = st.selectbox(
    'Thal',
    [0, 1, 2, 3]
)


if st.button('Predict'):

    prediction, probability = (
        predict_heart_disease(
            scaler,
            age,
            sex,
            cp,
            trestbps,
            chol,
            fbs,
            restecg,
            thalach,
            exang,
            oldpeak,
            slope,
            ca,
            thal
        )
    )

    if prediction == 1:

        st.error(
            'Heart Disease Detected'
        )

    else:

        st.success(
            'No Heart Disease Detected'
        )

    st.write(
        f'Prediction Probability: {probability}'
    )
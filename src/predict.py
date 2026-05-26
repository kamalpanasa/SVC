from pathlib import Path

import numpy as np

import joblib

from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent


model_path = (
    BASE_DIR / 'models' / 'svc_model.pkl'
)

model = joblib.load(model_path)


def predict_heart_disease(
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
):

    data = np.array([[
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
    ]])

    data_scaled = scaler.transform(data)

    prediction = model.predict(
        data_scaled
    )

    probability = model.predict_proba(
        data_scaled
    )

    return prediction[0], probability[0]
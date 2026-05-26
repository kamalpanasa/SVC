from pathlib import Path

from sklearn.svm import SVC

import joblib


BASE_DIR = Path(__file__).resolve().parent.parent


def train_svc_model(
    X_train,
    y_train
):

    model = SVC(
        kernel='rbf',
        probability=True
    )

    model.fit(
        X_train,
        y_train
    )

    model_path = (
        BASE_DIR / 'models' / 'svc_model.pkl'
    )

    joblib.dump(
        model,
        model_path
    )

    return model
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent


def load_data():

    data_path = (
        BASE_DIR / 'data' / 'raw' / 'heart.csv'
    )

    df = pd.read_csv(data_path)

    return df


def preprocess_data(df):

    X = df.drop(columns=['target'])

    y = df['target']

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler


def split_data(X, y):

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
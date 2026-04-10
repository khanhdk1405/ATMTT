import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler


# ===============================
# Load dataset
# ===============================

def load_data():

    print("Loading dataset...")

    train = pd.read_csv("/media/data/students/nguyenquangkhai/ATMTT/data/UNSW_NB15_training-set.csv")
    test = pd.read_csv("/media/data/students/nguyenquangkhai/ATMTT/data/UNSW_NB15_testing-set.csv")

    print("Train shape:", train.shape)
    print("Test shape:", test.shape)

    return train, test


# ===============================
# Handle missing values
# ===============================

def handle_missing(df):

    print("Handling missing values...")

    df = df.replace("?", np.nan)

    for col in df.columns:

        if pd.api.types.is_numeric_dtype(df[col]):

            df[col] = df[col].fillna(df[col].median())

        else:

            df[col] = df[col].fillna("unknown")

    return df


# ===============================
# Encode categorical features
# ===============================

def encode_features(train, test):

    print("Encoding categorical features...")

    categorical_cols = train.select_dtypes(include=["object","string"]).columns

    encoders = {}

    for col in categorical_cols:

        le = LabelEncoder()

        combined = pd.concat([train[col], test[col]], axis=0).astype(str)

        le.fit(combined)

        train[col] = le.transform(train[col].astype(str))
        test[col] = le.transform(test[col].astype(str))

        encoders[col] = le

    return train, test, encoders


# ===============================
# Feature scaling
# ===============================

def scale_features(X_train, X_test):

    print("Scaling features...")

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, scaler


# ===============================
# Full preprocessing pipeline
# ===============================

def load_dataset_pipeline():

    train, test = load_data()

    train = handle_missing(train)
    test = handle_missing(test)

    train, test, encoders = encode_features(train, test)

    if "id" in train.columns:
        train = train.drop("id", axis=1)
        test = test.drop("id", axis=1)

    target = "label"

    X_train = train.drop(target, axis=1)
    y_train = train[target]

    X_test = test.drop(target, axis=1)
    y_test = test[target]

    X_train, X_test, scaler = scale_features(X_train, X_test)

    print("Final shapes:")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    return X_train, X_test, y_train, y_test, scaler, encoders


# ===============================
# Run test
# ===============================

if __name__ == "__main__":

    X_train, X_test, y_train, y_test, scaler, encoders = load_dataset_pipeline()

    print("Preprocessing completed successfully!")
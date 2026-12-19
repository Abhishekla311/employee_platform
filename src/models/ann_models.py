import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from tensorflow.keras import callbacks, layers, regularizers
from tensorflow.keras.models import Sequential, load_model

from config.config_path import (
    ANN_BANK_BUNDLE_PATH,
    ANN_BANK_MODEL_PATH,
    ANN_SALARY_BUNDLE_PATH,
    ANN_SALARY_MODEL_PATH,
)
from src.data_integrity import load_verified, record
from src.data_preprocessing import hash_pii
from src.logger import get_logger

logger = get_logger(__name__)

class ANNModelsSuite:
    @staticmethod
    def train_salary_ann(train_df: pd.DataFrame, test_df: pd.DataFrame) -> float:
        tf.random.set_seed(42)
        features = ["clean_name", "age", "gender", "pf_hash"]

        X_train = train_df[features]
        y_train = train_df["salary"].values.reshape(-1, 1)
        X_test = test_df[features]
        y_test = test_df["salary"].values.reshape(-1, 1)

        preprocess = ColumnTransformer(
            transformers=[
                ("vectorizer", TfidfVectorizer(max_features=30), "clean_name"),
                ("encoding", OneHotEncoder(handle_unknown="ignore"), ["gender"]),
                ("num", StandardScaler(), ["age"]),
                ("pf_vec", TfidfVectorizer(max_features=30), "pf_hash"),
            ]
        )
        x_train_pre = preprocess.fit_transform(X_train).toarray()
        x_test_pre = preprocess.transform(X_test).toarray()

        scaler_y = StandardScaler()
        y_train_scaled = scaler_y.fit_transform(y_train)

        model = Sequential([
            layers.Input(shape=(x_train_pre.shape[1],)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.BatchNormalization(),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.2),
            layers.BatchNormalization(),
            layers.Dense(16, activation="relu"),
            layers.Dense(8, activation="relu"),
            layers.Dense(4, activation="relu"),
            layers.Dense(1),
        ])
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.01), loss="mse", metrics=["mae"])
        model.fit(x_train_pre, y_train_scaled, epochs=200, batch_size=8, verbose=0)

        preds = scaler_y.inverse_transform(model.predict(x_test_pre, verbose=0))
        mae = float(mean_absolute_error(y_test, preds))

        os.makedirs(os.path.dirname(ANN_SALARY_MODEL_PATH), exist_ok=True)
        model.save(ANN_SALARY_MODEL_PATH)
        joblib.dump({"preprocess": preprocess, "scaler_y": scaler_y}, ANN_SALARY_BUNDLE_PATH)
        record(ANN_SALARY_MODEL_PATH, stage="ann_salary_model")
        record(ANN_SALARY_BUNDLE_PATH, stage="ann_salary_bundle")
        logger.info(f"[ANN Salary] Saved & Verified | MAE: {mae:.2f}")
        return mae

    @staticmethod
    def train_bank_ann(train_df: pd.DataFrame, test_df: pd.DataFrame) -> float:
        tf.random.set_seed(42)
        features = ["gender", "age"]

        label_encoder = LabelEncoder()
        y_train = label_encoder.fit_transform(train_df["Bank_status"])
        y_test = label_encoder.transform(test_df["Bank_status"])
        num_classes = len(label_encoder.classes_)

        preprocess = ColumnTransformer(
            transformers=[
                ("encoding", OneHotEncoder(handle_unknown="ignore"), ["gender"]),
                ("num", StandardScaler(), ["age"]),
            ]
        )
        x_train_pre = preprocess.fit_transform(train_df[features])
        x_test_pre = preprocess.transform(test_df[features])

        ann_model = Sequential([
            layers.Input(shape=(x_train_pre.shape[1],)),
            layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(0.01)),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(16, kernel_regularizer=regularizers.l2(0.01), activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(8, kernel_regularizer=regularizers.l2(0.01), activation="relu"),
            layers.BatchNormalization(),
            layers.Dense(6, kernel_regularizer=regularizers.l2(0.01), activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(4, kernel_regularizer=regularizers.l2(0.01), activation="relu"),
            layers.BatchNormalization(),
            layers.Dense(num_classes, activation="softmax"),
        ])
        ann_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        early_stopping = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
        ann_model.fit(x_train_pre, y_train, epochs=100, validation_split=0.2, batch_size=8, callbacks=[early_stopping], verbose=0)

        _, acc = ann_model.evaluate(x_test_pre, y_test, verbose=0)

        os.makedirs(os.path.dirname(ANN_BANK_MODEL_PATH), exist_ok=True)
        ann_model.save(ANN_BANK_MODEL_PATH)
        joblib.dump({"preprocess": preprocess, "encoder": label_encoder}, ANN_BANK_BUNDLE_PATH)
        record(ANN_BANK_MODEL_PATH, stage="ann_bank_model")
        record(ANN_BANK_BUNDLE_PATH, stage="ann_bank_bundle")
        logger.info(f"[ANN Bank Status] Saved & Verified | Accuracy: {acc:.2%}")
        return float(acc)

    @staticmethod
    def predict_salary(clean_name: str, gender: str, age: int, pf_number: str) -> float:
        load_verified(ANN_SALARY_MODEL_PATH, loader=lambda p: None)
        load_verified(ANN_SALARY_BUNDLE_PATH, loader=lambda p: None)

        model = load_model(ANN_SALARY_MODEL_PATH, safe_mode=True)
        bundle = joblib.load(ANN_SALARY_BUNDLE_PATH)

        df = pd.DataFrame({
            "clean_name": [clean_name],
            "gender": [gender],
            "age": [age],
            "pf_hash": [hash_pii(pf_number)],
        })
        x_pre = bundle["preprocess"].transform(df).toarray()
        pred_scaled = model.predict(x_pre, verbose=0)
        return float(bundle["scaler_y"].inverse_transform(pred_scaled)[0][0])

    @staticmethod
    def predict_bank_status(gender: str, age: int) -> str:
        load_verified(ANN_BANK_MODEL_PATH, loader=lambda p: None)
        load_verified(ANN_BANK_BUNDLE_PATH, loader=lambda p: None)

        model = load_model(ANN_BANK_MODEL_PATH, safe_mode=True)
        bundle = joblib.load(ANN_BANK_BUNDLE_PATH)

        df = pd.DataFrame({"gender": [gender], "age": [age]})
        x_pre = bundle["preprocess"].transform(df)
        pred_idx = int(np.argmax(model.predict(x_pre, verbose=0), axis=1)[0])
        return str(bundle["encoder"].inverse_transform([pred_idx])[0])

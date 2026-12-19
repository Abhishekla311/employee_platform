import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.config_path import ML_SALARY_MODEL_PATH, ML_TX_MODEL_PATH
from src.data_integrity import load_verified, record
from src.logger import get_logger

logger = get_logger(__name__)

class MLModelsSuite:
    @staticmethod
    def train_salary_rf(train_df: pd.DataFrame, test_df: pd.DataFrame) -> float:
        features = ["clean_name", "age", "gender"]
        X_train, y_train = train_df[features], train_df["salary"].astype(float)
        X_test, y_test = test_df[features], test_df["salary"].astype(float)

        preprocessor = ColumnTransformer(
            transformers=[
                ("vectorizer", TfidfVectorizer(max_features=30), "clean_name"),
                ("encoding", OneHotEncoder(handle_unknown="ignore"), ["gender"]),
                ("num", StandardScaler(), ["age"]),
            ]
        )
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", RandomForestRegressor(n_estimators=248, random_state=42)),
            ]
        )
        pipeline.fit(X_train, y_train)
        mae = mean_absolute_error(y_test, pipeline.predict(X_test))

        os.makedirs(os.path.dirname(ML_SALARY_MODEL_PATH), exist_ok=True)
        joblib.dump(pipeline, ML_SALARY_MODEL_PATH)
        record(ML_SALARY_MODEL_PATH, stage="ml_salary_model")
        logger.info(f"[ML Salary RF] Saved & Verified | MAE: {mae:.2f}")
        return mae

    @staticmethod
    def train_transaction_rf(train_df: pd.DataFrame, test_df: pd.DataFrame) -> float:
        features = ["gender", "age", "salary"]
        X_train, y_train = train_df[features], train_df["Transactions"]
        X_test, y_test = test_df[features], test_df["Transactions"]

        preprocessor = ColumnTransformer(
            transformers=[
                ("encoding", OneHotEncoder(handle_unknown="ignore"), ["gender"]),
                ("num", StandardScaler(), ["age", "salary"]),
            ]
        )
        pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", RandomForestClassifier(n_estimators=200, random_state=42)),
            ]
        )
        pipeline.fit(X_train, y_train)
        acc = accuracy_score(y_test, pipeline.predict(X_test))

        os.makedirs(os.path.dirname(ML_TX_MODEL_PATH), exist_ok=True)
        joblib.dump(pipeline, ML_TX_MODEL_PATH)
        record(ML_TX_MODEL_PATH, stage="ml_tx_model")
        logger.info(f"[ML Transaction RF] Saved & Verified | Accuracy: {acc:.2%}")
        return acc

    @staticmethod
    def predict_salary(clean_name: str, gender: str, age: int) -> float:
        load_verified(ML_SALARY_MODEL_PATH, loader=lambda p: None)  # SHA-256 Check
        model = joblib.load(ML_SALARY_MODEL_PATH)
        df = pd.DataFrame({"clean_name": [clean_name], "gender": [gender], "age": [age]})
        return float(model.predict(df)[0])

    @staticmethod
    def predict_transaction(gender: str, age: int, salary: float) -> str:
        load_verified(ML_TX_MODEL_PATH, loader=lambda p: None)
        model = joblib.load(ML_TX_MODEL_PATH)
        df = pd.DataFrame({"gender": [gender], "age": [age], "salary": [salary]})
        return str(model.predict(df)[0])

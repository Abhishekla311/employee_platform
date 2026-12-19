import hashlib
import os
import sys
from config.config_path import (
    CONFIG_PATH,
    PREPROCESS_DIR,
    PREPROCESS_TEST_DATA_PATH,
    PREPROCESS_TRAIN_DATA_PATH,
    TEST_FILE_PATH,
    TRAIN_FILE_PATH,
)
from src.custom_exception import CustomException
from src.custom_function import read_yaml
from src.data_integrity import load_verified, record
from src.data_validation import validate
from src.logger import get_logger

logger = get_logger(__name__)

def hash_pii(value: str) -> str:
    """PII (जैसे PF Number) को वन-वे SHA-256 हैश में बदलता है ताकि डेटा सुरक्षित रहे।"""
    return hashlib.sha256(str(value).strip().encode("utf-8")).hexdigest()[:16]

class DataProcessor:
    def __init__(self, train_path, test_path, processed_dir, config_path):
        self.train_path = train_path
        self.test_path = test_path
        self.processed_dir = processed_dir
        self.config = read_yaml(config_path)
        os.makedirs(self.processed_dir, exist_ok=True)

    def save_data(self, df, file_path):
        try:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            df.to_csv(file_path, index=False)
            record(file_path, stage="preprocessed")
            logger.info(f"Verified dataset saved and recorded at {file_path}")
        except Exception as e:
            raise CustomException("Error while saving preprocessed data", sys) from e

    def _clean_master_dataframe(self, df):
        df = df.drop_duplicates().copy()

        # 1. Name cleaning
        df["clean_name"] = (
            df["name"]
            .astype(str)
            .str.replace(r"[^a-zA-Z\s]", "", regex=True)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.title()
        )

        # 2. Categorical & ID cleaning
        df["gender"] = df["gender"].fillna("Unknown").astype(str).str.strip().str.title()
        df["Transaction_id"] = df["Transaction_id"].astype(str).str.strip()
        df["Transactions"] = df["Transactions"].fillna("No").astype(str).str.strip().str.title()
        df["Bank_status"] = df["Bank_status"].fillna("Failed").astype(str).str.strip()

        # 3. PII Protection: PF Number hashing (अगर कॉलम न हो तो Transaction_id से सुरक्षित टोकन बनाएं)
        if "pf_number" in df.columns:
            df["pf_hash"] = df["pf_number"].apply(hash_pii)
        else:
            df["pf_hash"] = df["Transaction_id"].apply(hash_pii)

        required_cols = ["clean_name", "gender", "age", "salary", "Transaction_id", "Transactions", "Bank_status", "pf_hash"]
        df = df.dropna(subset=required_cols).copy()
        return df[required_cols]

    def process(self):
        try:
            logger.info("Starting MLSecOps master data preprocessing")
            train_df = load_verified(self.train_path)
            test_df = load_verified(self.test_path)

            train_df = validate(train_df)
            test_df = validate(test_df)

            train_clean = self._clean_master_dataframe(train_df)
            test_clean = self._clean_master_dataframe(test_df)

            self.save_data(train_clean, PREPROCESS_TRAIN_DATA_PATH)
            self.save_data(test_clean, PREPROCESS_TEST_DATA_PATH)
            logger.info("Master data preprocessing finished successfully")
        except Exception as e:
            logger.error(f"Preprocessing error: {e}")
            raise CustomException("Error in DataProcessor", sys) from e

if __name__ == "__main__":
    processor = DataProcessor(TRAIN_FILE_PATH, TEST_FILE_PATH, PREPROCESS_DIR, CONFIG_PATH)
    processor.process()

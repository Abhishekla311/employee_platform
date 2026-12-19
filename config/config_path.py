import os

CONFIG_PATH = "config/config.yaml"

# Raw & Processed Data Paths
RAW_DIR = "artifacts/raw"
TRAIN_FILE_PATH = os.path.join(RAW_DIR, "train.csv")
TEST_FILE_PATH = os.path.join(RAW_DIR, "test.csv")

PREPROCESS_DIR = "artifacts/processed"
PREPROCESS_TRAIN_DATA_PATH = os.path.join(PREPROCESS_DIR, "processed_train.csv")
PREPROCESS_TEST_DATA_PATH = os.path.join(PREPROCESS_DIR, "processed_test.csv")

# Model Artifacts Directory
MODELS_DIR = "artifacts/models"

# 1. ML Model Paths
ML_SALARY_MODEL_PATH = os.path.join(MODELS_DIR, "ml_salary_rf.joblib")
ML_TX_MODEL_PATH = os.path.join(MODELS_DIR, "ml_tx_rf.joblib")

# 2. ANN Model Paths
ANN_SALARY_MODEL_PATH = os.path.join(MODELS_DIR, "ann_salary.keras")
ANN_SALARY_BUNDLE_PATH = os.path.join(MODELS_DIR, "ann_salary_bundle.joblib")

ANN_BANK_MODEL_PATH = os.path.join(MODELS_DIR, "ann_bank.keras")
ANN_BANK_BUNDLE_PATH = os.path.join(MODELS_DIR, "ann_bank_bundle.joblib")

# 3. RNN Model Paths
RNN_M2M_MODEL_PATH = os.path.join(MODELS_DIR, "rnn_many_to_many.keras")
RNN_M2M_BUNDLE_PATH = os.path.join(MODELS_DIR, "rnn_many_to_many_bundle.joblib")

RNN_O2M_MODEL_PATH = os.path.join(MODELS_DIR, "rnn_one_to_many.keras")
RNN_O2M_BUNDLE_PATH = os.path.join(MODELS_DIR, "rnn_one_to_many_bundle.joblib")

RNN_M2O_MODEL_PATH = os.path.join(MODELS_DIR, "rnn_many_to_one.keras")
RNN_M2O_BUNDLE_PATH = os.path.join(MODELS_DIR, "rnn_many_to_one_bundle.joblib")

RNN_O2O_MODEL_PATH = os.path.join(MODELS_DIR, "rnn_one_to_one.keras")
RNN_O2O_BUNDLE_PATH = os.path.join(MODELS_DIR, "rnn_one_to_one_bundle.joblib")

# 4. EasyOCR Dual Pipeline Path
OCR_DUAL_BUNDLE_PATH = os.path.join(MODELS_DIR, "ocr_dual_rf_bundle.joblib")

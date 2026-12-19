import threading
import joblib
from tensorflow.keras.models import load_model
from src.data_integrity import verify
from config.config_path import (
    ANN_BANK_BUNDLE_PATH,
    ANN_BANK_MODEL_PATH,
    ANN_SALARY_BUNDLE_PATH,
    ANN_SALARY_MODEL_PATH,
    ML_SALARY_MODEL_PATH,
    ML_TX_MODEL_PATH,
    OCR_DUAL_BUNDLE_PATH,
    RNN_M2M_BUNDLE_PATH,
    RNN_M2M_MODEL_PATH,
    RNN_M2O_BUNDLE_PATH,
    RNN_M2O_MODEL_PATH,
    RNN_O2M_BUNDLE_PATH,
    RNN_O2M_MODEL_PATH,
    RNN_O2O_BUNDLE_PATH,
    RNN_O2O_MODEL_PATH,
)

from src.logger import get_logger

logger = get_logger(__name__)

class ThreadSafeModelRegistry:
    _instance = None
    _instance_lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._cache = {}
                    cls._instance._load_lock = threading.Lock()
                    logger.info("Initialized Thread-Safe Singleton ModelRegistry")
        return cls._instance

    def get_artifact(self, key: str, path: str, loader_type: str = "joblib"):
       
        if key in self._cache:
            return self._cache[key]

        with self._load_lock:
            if key in self._cache:
                return self._cache[key]

            logger.info(f"[Singleton] Verifying SHA-256 and loading '{key}' from {path}")
            verify(path)  # Verifies SHA-256 hash for binary .joblib and .keras files

            if loader_type == "keras":
                artifact = load_model(path, safe_mode=True)
            else:
                artifact = joblib.load(path)

            self._cache[key] = artifact
            return artifact

    def get_ml_salary(self):
        return self.get_artifact("ml_salary", ML_SALARY_MODEL_PATH, "joblib")

    def get_ml_tx(self):
        return self.get_artifact("ml_tx", ML_TX_MODEL_PATH, "joblib")

    def get_ann_salary(self):
        return (
            self.get_artifact("ann_salary_model", ANN_SALARY_MODEL_PATH, "keras"),
            self.get_artifact("ann_salary_bundle", ANN_SALARY_BUNDLE_PATH, "joblib"),
        )

    def get_ann_bank(self):
        return (
            self.get_artifact("ann_bank_model", ANN_BANK_MODEL_PATH, "keras"),
            self.get_artifact("ann_bank_bundle", ANN_BANK_BUNDLE_PATH, "joblib"),
        )

    def get_rnn_m2m(self):
        return (
            self.get_artifact("rnn_m2m_model", RNN_M2M_MODEL_PATH, "keras"),
            self.get_artifact("rnn_m2m_bundle", RNN_M2M_BUNDLE_PATH, "joblib"),
        )

    def get_rnn_o2m(self):
        return (
            self.get_artifact("rnn_o2m_model", RNN_O2M_MODEL_PATH, "keras"),
            self.get_artifact("rnn_o2m_bundle", RNN_O2M_BUNDLE_PATH, "joblib"),
        )

    def get_rnn_m2o(self):
        return (
            self.get_artifact("rnn_m2o_model", RNN_M2O_MODEL_PATH, "keras"),
            self.get_artifact("rnn_m2o_bundle", RNN_M2O_BUNDLE_PATH, "joblib"),
        )

    def get_rnn_o2o(self):
        return (
            self.get_artifact("rnn_o2o_model", RNN_O2O_MODEL_PATH, "keras"),
            self.get_artifact("rnn_o2o_bundle", RNN_O2O_BUNDLE_PATH, "joblib"),
        )

    def get_ocr_bundle(self):
        return self.get_artifact("ocr_bundle", OCR_DUAL_BUNDLE_PATH, "joblib")

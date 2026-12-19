import io
import os
import re
import easyocr
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from config.config_path import OCR_DUAL_BUNDLE_PATH
from src.data_integrity import load_verified, record
from src.logger import get_logger

logger = get_logger(__name__)
_READER = None

def _get_ocr_reader():
    global _READER
    if _READER is None:
        _READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _READER

class OCRDualPipeline:
    @staticmethod
    def train(full_df: pd.DataFrame):
        tx_encoder = LabelEncoder()
        bank_encoder = LabelEncoder()

        y_tx = tx_encoder.fit_transform(full_df["Transactions"])
        y_bank = bank_encoder.fit_transform(full_df["Bank_status"])
        X = full_df[["gender", "age", "salary"]]
        mean_age = int(full_df["age"].mean())

        preprocess = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["gender"]),
                ("num", StandardScaler(), ["age", "salary"]),
            ]
        )

        tx_model = Pipeline([
            ("prep", preprocess),
            ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)),
        ])
        bank_model = Pipeline([
            ("prep", preprocess),
            ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)),
        ])

        tx_model.fit(X, y_tx)
        bank_model.fit(X, y_bank)

        os.makedirs(os.path.dirname(OCR_DUAL_BUNDLE_PATH), exist_ok=True)
        joblib.dump(
            {
                "tx_model": tx_model,
                "bank_model": bank_model,
                "tx_encoder": tx_encoder,
                "bank_encoder": bank_encoder,
                "mean_age": mean_age,
            },
            OCR_DUAL_BUNDLE_PATH,
        )
        record(OCR_DUAL_BUNDLE_PATH, stage="ocr_dual_bundle")
        logger.info("[EasyOCR Dual RF Pipeline] Saved & Verified")

    @staticmethod
    def predict_from_bytes(image_bytes: bytes) -> dict:
        # MLSecOps Guardrail: Max 5MB image limit
        if len(image_bytes) > 5 * 1024 * 1024:
            raise ValueError("Image size exceeds 5MB security limit")

        load_verified(OCR_DUAL_BUNDLE_PATH, loader=lambda p: None)
        bundle = joblib.load(OCR_DUAL_BUNDLE_PATH)

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        w, h = img.size
        img_zoomed = img.resize((int(w * 2.5), int(h * 2.5)), Image.Resampling.LANCZOS)

        reader = _get_ocr_reader()
        extracted_text = reader.readtext(np.array(img_zoomed), detail=0)
        full_text = " ".join(extracted_text)

        gender = "Female" if "female" in full_text.lower() else "Male"
        clean_text = full_text.replace(",", "")
        numbers = [int(n) for n in re.findall(r"\b\d+\b", clean_text)]

        age_candidates = [n for n in numbers if 18 <= n <= 75]
        salary_candidates = [n for n in numbers if n >= 10000]

        if not salary_candidates:
            raise ValueError(f"Could not extract salary from screenshot. OCR text: {extracted_text}")

        salary = salary_candidates[0]
        age = age_candidates[0] if age_candidates else bundle["mean_age"]

        input_df = pd.DataFrame({"gender": [gender], "age": [age], "salary": [salary]})
        tx_idx = bundle["tx_model"].predict(input_df)[0]
        tx_label = str(bundle["tx_encoder"].inverse_transform([tx_idx])[0])

        bank_probs = bundle["bank_model"].predict_proba(input_df)[0].copy()
        bank_encoder = bundle["bank_encoder"]
        if "Failed" in bank_encoder.classes_:
            failed_idx = list(bank_encoder.classes_).index("Failed")
            if tx_label == "Yes":
                bank_probs[failed_idx] = 0.0
                bank_label = str(bank_encoder.inverse_transform([np.argmax(bank_probs)])[0])
            else:
                bank_label = "Failed"
        else:
            bank_label = str(bank_encoder.inverse_transform([np.argmax(bank_probs)])[0])

        return {
            "extracted_text": extracted_text,
            "parsed_features": {"gender": gender, "age": age, "salary": salary},
            "transaction_status": tx_label,
            "bank_status": bank_label,
        }

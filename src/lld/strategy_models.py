from abc import ABC, abstractmethod
import io
import re
import numpy as np
import pandas as pd
from PIL import Image
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.data_preprocessing import hash_pii
from src.lld.singleton_registry import ThreadSafeModelRegistry
from src.models.ocr_pipeline import _get_ocr_reader


class PredictionStrategy(ABC):
    @abstractmethod
    def predict(self, payload: dict) -> dict:
        pass


class NullPredictionStrategy(PredictionStrategy):
    """Fallback strategy when model type is invalid or data is missing."""

    def __init__(self, reason: str = "Unsupported model type or empty payload"):
        self.reason = reason

    def predict(self, payload: dict) -> dict:
        return {
            "status": "fallback",
            "model_used": "NullObjectStrategy",
            "prediction": None,
            "message": self.reason,
        }


class MLSalaryStrategy(PredictionStrategy):
    def predict(self, payload: dict) -> dict:
        model = ThreadSafeModelRegistry().get_ml_salary()
        df = pd.DataFrame({
            "clean_name": [payload["clean_name"]],
            "gender": [payload["gender"]],
            "age": [payload["age"]],
        })
        pred = float(model.predict(df)[0])
        return {"status": "success", "model_used": "RandomForestRegressor", "predicted_salary": round(pred, 2)}


class MLTransactionStrategy(PredictionStrategy):
    def predict(self, payload: dict) -> dict:
        model = ThreadSafeModelRegistry().get_ml_tx()
        df = pd.DataFrame({
            "gender": [payload["gender"]],
            "age": [payload["age"]],
            "salary": [payload["salary"]],
        })
        return {"status": "success", "model_used": "RandomForestClassifier", "transaction_status": str(model.predict(df)[0])}


class ANNSalaryStrategy(PredictionStrategy):
    def predict(self, payload: dict) -> dict:
        model, bundle = ThreadSafeModelRegistry().get_ann_salary()
        df = pd.DataFrame({
            "clean_name": [payload["clean_name"]],
            "gender": [payload["gender"]],
            "age": [payload["age"]],
            "pf_hash": [hash_pii(payload["pf_number"])],
        })
        x_pre = bundle["preprocess"].transform(df).toarray()
        pred_scaled = model.predict(x_pre, verbose=0)
        salary = float(bundle["scaler_y"].inverse_transform(pred_scaled)[0][0])
        return {"status": "success", "model_used": "Keras_ANN_Regressor", "predicted_salary": round(salary, 2)}


class ANNBankStrategy(PredictionStrategy):
    def predict(self, payload: dict) -> dict:
        model, bundle = ThreadSafeModelRegistry().get_ann_bank()
        df = pd.DataFrame({"gender": [payload["gender"]], "age": [payload["age"]]})
        x_pre = bundle["preprocess"].transform(df)
        pred_idx = int(np.argmax(model.predict(x_pre, verbose=0), axis=1)[0])
        bank = str(bundle["encoder"].inverse_transform([pred_idx])[0])
        return {"status": "success", "model_used": "Keras_ANN_Classifier", "bank_status": bank}


class RNNManyToManyStrategy(PredictionStrategy):
    def predict(self, payload: dict) -> dict:
        model, b = ThreadSafeModelRegistry().get_rnn_m2m()
        pad = pad_sequences(b["in_tok"].texts_to_sequences([payload["text"]]), maxlen=b["max_len"], padding="post")
        pred_ids = np.argmax(model.predict(pad, verbose=0)[0], axis=-1)
        out = " ".join([b["idx_to_word"].get(i, "") for i in pred_ids if i != 0])
        return {"status": "success", "model_used": "Hybrid_RNN_M2M", "output": out}


class RNNOneToManyStrategy(PredictionStrategy):
    def predict(self, payload: dict) -> dict:
        model, b = ThreadSafeModelRegistry().get_rnn_o2m()
        id_map = {str(k).strip(): v for k, v in b["id_to_idx"].items()}
        tx_str = str(payload["transaction_id"]).strip()

        if tx_str not in id_map:
            sample_ids = list(id_map.keys())[:5]
            return NullPredictionStrategy(
                f"Transaction ID '{tx_str}' not in dataset. Valid examples: {sample_ids}"
            ).predict(payload)

        pred_ids = np.argmax(model.predict(np.array([[id_map[tx_str]]]), verbose=0)[0], axis=-1)
        profile = " | ".join([b["idx_to_word"].get(i, "") for i in pred_ids if i != 0])
        return {"status": "success", "model_used": "RNN_OneToMany", "profile": profile}


class RNNManyToOneStrategy(PredictionStrategy):
    def predict(self, payload: dict) -> dict:
        model, b = ThreadSafeModelRegistry().get_rnn_m2o()
        pad = pad_sequences(b["in_tok"].texts_to_sequences([payload["text"]]), maxlen=b["max_len"], padding="post")
        probs = model.predict(pad, verbose=0)[0]
        cls = int(np.argmax(probs))
        return {
            "status": "success",
            "model_used": "RNN_ManyToOne",
            "transaction_id": str(b["cls_to_id"][cls]),
            "confidence": round(float(probs[cls]), 4),
        }


class RNNOneToOneStrategy(PredictionStrategy):
    def predict(self, payload: dict) -> dict:
        model, b = ThreadSafeModelRegistry().get_rnn_o2o()
        id_map = {str(k).strip(): v for k, v in b["id_to_idx"].items()}
        tx_str = str(payload["transaction_id"]).strip()

        if tx_str not in id_map:
            sample_ids = list(id_map.keys())[:5]
            return NullPredictionStrategy(
                f"Transaction ID '{tx_str}' not in dataset. Valid examples: {sample_ids}"
            ).predict(payload)

        probs = model.predict(np.array([[id_map[tx_str]]]), verbose=0)[0]
        cls = int(np.argmax(probs))
        return {
            "status": "success",
            "model_used": "RNN_OneToOne",
            "transaction_id": tx_str,
            "transaction_status": str(b["encoder"].inverse_transform([cls])[0]),
            "confidence": round(float(probs[cls]), 4),
        }


class OCRScreenshotStrategy(PredictionStrategy):
    def predict(self, payload: dict) -> dict:
        image_bytes = payload["image_bytes"]
        if len(image_bytes) > 5 * 1024 * 1024:
            return NullPredictionStrategy("Image exceeds 5MB security limit").predict(payload)

        bundle = ThreadSafeModelRegistry().get_ocr_bundle()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        w, h = img.size
        img_zoomed = img.resize((int(w * 2.5), int(h * 2.5)), Image.Resampling.LANCZOS)

        extracted_text = _get_ocr_reader().readtext(np.array(img_zoomed), detail=0)
        full_text = " ".join(extracted_text)
        gender = "Female" if "female" in full_text.lower() else "Male"

        numbers = [int(n) for n in re.findall(r"\b\d+\b", full_text.replace(",", ""))]
        age_candidates = [n for n in numbers if 18 <= n <= 75]
        salary_candidates = [n for n in numbers if n >= 10000]

        if not salary_candidates:
            return NullPredictionStrategy("Could not extract valid salary from screenshot").predict(payload)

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
            "status": "success",
            "model_used": "EasyOCR_Dual_RF",
            "parsed_features": {"gender": gender, "age": age, "salary": salary},
            "transaction_status": tx_label,
            "bank_status": bank_label,
        }

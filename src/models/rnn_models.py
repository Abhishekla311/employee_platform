import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.layers import (
    Bidirectional,
    Dense,
    Embedding,
    Flatten,
    GRU,
    Input,
    LSTM,
    RepeatVector,
    SimpleRNN,
    TimeDistributed,
)
from tensorflow.keras.models import Model, Sequential, load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from config.config_path import (
    RNN_M2M_BUNDLE_PATH,
    RNN_M2M_MODEL_PATH,
    RNN_M2O_BUNDLE_PATH,
    RNN_M2O_MODEL_PATH,
    RNN_O2M_BUNDLE_PATH,
    RNN_O2M_MODEL_PATH,
    RNN_O2O_BUNDLE_PATH,
    RNN_O2O_MODEL_PATH,
)
from src.data_integrity import load_verified, record
from src.logger import get_logger

logger = get_logger(__name__)

class RNNModelsSuite:
    @staticmethod
    def train_all_rnn(full_df: pd.DataFrame):
        os.makedirs(os.path.dirname(RNN_M2M_MODEL_PATH), exist_ok=True)
        RNNModelsSuite._train_many_to_many(full_df)
        RNNModelsSuite._train_one_to_many(full_df)
        RNNModelsSuite._train_many_to_one(full_df)
        RNNModelsSuite._train_one_to_one(full_df)

    # 1. Many-to-Many Hybrid RNN (Sentence -> Sentence)
    @staticmethod
    def _train_many_to_many(df: pd.DataFrame):
        in_sents, out_sents = [], []
        for _, row in df.iterrows():
            parts = row["clean_name"].split()
            fn = parts[0] if len(parts) > 0 else "Unknown"
            ln = parts[1] if len(parts) > 1 else "User"
            tx_stat = "Completed" if row["Transactions"].lower() == "yes" else "Incomplete"

            in_sents.append(f"name {fn} {ln} transactions {row['Transactions']} salary {int(row['salary'])}")
            out_sents.append(f"person {fn} {row['gender']} status {tx_stat} bank {row['Bank_status']}")

        in_tok = Tokenizer(filters="", lower=False)
        in_tok.fit_on_texts(in_sents)
        X_seq = in_tok.texts_to_sequences(in_sents)

        out_tok = Tokenizer(filters="", lower=False)
        out_tok.fit_on_texts(out_sents)
        y_seq = out_tok.texts_to_sequences(out_sents)

        max_len = max(len(s) for s in X_seq)
        X_pad = pad_sequences(X_seq, maxlen=max_len, padding="post")
        y_pad = pad_sequences(y_seq, maxlen=max_len, padding="post")

        in_vocab = len(in_tok.word_index) + 1
        out_vocab = len(out_tok.word_index) + 1
        idx_to_word = {idx: w for w, idx in out_tok.word_index.items()}
        idx_to_word[0] = ""

        model = Sequential([
            Embedding(input_dim=in_vocab, output_dim=32, input_length=max_len),
            SimpleRNN(64, activation="tanh", return_sequences=True),
            GRU(32, return_sequences=True),
            Bidirectional(LSTM(16, return_sequences=True)),
            TimeDistributed(Dense(out_vocab, activation="softmax")),
        ])
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(X_pad, y_pad, epochs=50, batch_size=16, verbose=0)

        model.save(RNN_M2M_MODEL_PATH)
        joblib.dump({"in_tok": in_tok, "idx_to_word": idx_to_word, "max_len": max_len}, RNN_M2M_BUNDLE_PATH)
        record(RNN_M2M_MODEL_PATH, stage="rnn_m2m")
        record(RNN_M2M_BUNDLE_PATH, stage="rnn_m2m_bundle")
        logger.info("[RNN Many-to-Many] Saved & Verified")

    # 2. One-to-Many RNN (Transaction_id -> Full Employee Details)
    @staticmethod
    def _train_one_to_many(df: pd.DataFrame):
        unique_ids = df["Transaction_id"].unique()
        id_to_idx = {tx_id: idx + 1 for idx, tx_id in enumerate(unique_ids)}
        X_enc = df["Transaction_id"].map(id_to_idx).values

        target_sents = []
        for _, row in df.iterrows():
            parts = row["clean_name"].split()
            fn = parts[0] if len(parts) > 0 else "Unknown"
            ln = parts[1] if len(parts) > 1 else "User"
            target_sents.append(
                f"{fn} {ln} {row['gender']} Age_{row['age']} Salary_{int(row['salary'])} "
                f"Transactions {row['Transactions']} Status_{row['Transactions']} {row['Bank_status']}"
            )

        out_tok = Tokenizer(filters="", lower=False)
        out_tok.fit_on_texts(target_sents)
        y_seq = out_tok.texts_to_sequences(target_sents)
        out_steps = max(len(s) for s in y_seq)
        y_pad = pad_sequences(y_seq, maxlen=out_steps, padding="post")

        idx_to_word = {idx: w for w, idx in out_tok.word_index.items()}
        idx_to_word[0] = ""

        inputs = Input(shape=(1,))
        x = Embedding(input_dim=len(unique_ids) + 1, output_dim=64)(inputs)
        x = Flatten()(x)
        x = RepeatVector(out_steps)(x)
        x = GRU(128, return_sequences=True)(x)
        x = Bidirectional(LSTM(64, return_sequences=True))(x)
        outputs = TimeDistributed(Dense(len(out_tok.word_index) + 1, activation="softmax"))(x)

        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(X_enc, y_pad, epochs=150, batch_size=16, verbose=0)

        model.save(RNN_O2M_MODEL_PATH)
        joblib.dump({"id_to_idx": id_to_idx, "idx_to_word": idx_to_word, "out_steps": out_steps}, RNN_O2M_BUNDLE_PATH)
        record(RNN_O2M_MODEL_PATH, stage="rnn_o2m")
        record(RNN_O2M_BUNDLE_PATH, stage="rnn_o2m_bundle")
        logger.info("[RNN One-to-Many] Saved & Verified")

    # 3. Many-to-One RNN (Employee Details -> Transaction_id)
    @staticmethod
    def _train_many_to_one(df: pd.DataFrame):
        in_sents = []
        for _, row in df.iterrows():
            parts = row["clean_name"].split()
            fn = parts[0] if len(parts) > 0 else "Unknown"
            ln = parts[1] if len(parts) > 1 else "User"
            in_sents.append(
                f"{fn} {ln} {row['gender']} {row['age']} {int(row['salary'])} {row['Transactions']} {row['Bank_status']}"
            )

        in_tok = Tokenizer(filters="", lower=False, oov_token="<OOV>")
        in_tok.fit_on_texts(in_sents)
        X_seq = in_tok.texts_to_sequences(in_sents)
        max_len = max(len(s) for s in X_seq)
        X_pad = pad_sequences(X_seq, maxlen=max_len, padding="post")

        unique_ids = df["Transaction_id"].unique()
        id_to_cls = {tx_id: i for i, tx_id in enumerate(unique_ids)}
        cls_to_id = {i: tx_id for i, tx_id in enumerate(unique_ids)}
        y_cls = df["Transaction_id"].map(id_to_cls).values

        inputs = Input(shape=(max_len,))
        x = Embedding(input_dim=len(in_tok.word_index) + 1, output_dim=64)(inputs)
        x = GRU(128, return_sequences=True)(x)
        x = Bidirectional(LSTM(64, return_sequences=False))(x)
        outputs = Dense(len(unique_ids), activation="softmax")(x)

        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(X_pad, y_cls, epochs=150, batch_size=16, verbose=0)

        model.save(RNN_M2O_MODEL_PATH)
        joblib.dump({"in_tok": in_tok, "cls_to_id": cls_to_id, "max_len": max_len}, RNN_M2O_BUNDLE_PATH)
        record(RNN_M2O_MODEL_PATH, stage="rnn_m2o")
        record(RNN_M2O_BUNDLE_PATH, stage="rnn_m2o_bundle")
        logger.info("[RNN Many-to-One] Saved & Verified")

    # 4. One-to-One RNN (Transaction_id -> Yes / No / Failed)
    @staticmethod
    def _train_one_to_one(df: pd.DataFrame):
        unique_ids = df["Transaction_id"].unique()
        id_to_idx = {tx_id: idx + 1 for idx, tx_id in enumerate(unique_ids)}
        X_enc = df["Transaction_id"].map(id_to_idx).values

        le = LabelEncoder()
        y_enc = le.fit_transform(df["Transactions"])

        inputs = Input(shape=(1,))
        x = Embedding(input_dim=len(unique_ids) + 1, output_dim=32)(inputs)
        x = GRU(32)(x)
        outputs = Dense(len(le.classes_), activation="softmax")(x)

        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(X_enc, y_enc, epochs=100, batch_size=16, verbose=0)

        model.save(RNN_O2O_MODEL_PATH)
        joblib.dump({"id_to_idx": id_to_idx, "encoder": le}, RNN_O2O_BUNDLE_PATH)
        record(RNN_O2O_MODEL_PATH, stage="rnn_o2o")
        record(RNN_O2O_BUNDLE_PATH, stage="rnn_o2o_bundle")
        logger.info("[RNN One-to-One] Saved & Verified")

    # --- Inference Methods ---
    @staticmethod
    def predict_many_to_many(sentence: str) -> str:
        load_verified(RNN_M2M_MODEL_PATH, loader=lambda p: None)
        load_verified(RNN_M2M_BUNDLE_PATH, loader=lambda p: None)
        model = load_model(RNN_M2M_MODEL_PATH, safe_mode=True)
        b = joblib.load(RNN_M2M_BUNDLE_PATH)

        pad = pad_sequences(b["in_tok"].texts_to_sequences([sentence]), maxlen=b["max_len"], padding="post")
        pred_ids = np.argmax(model.predict(pad, verbose=0)[0], axis=-1)
        return " ".join([b["idx_to_word"].get(i, "") for i in pred_ids if i != 0])

    @staticmethod
    def predict_one_to_many(tx_id: str) -> str:
        load_verified(RNN_O2M_MODEL_PATH, loader=lambda p: None)
        load_verified(RNN_O2M_BUNDLE_PATH, loader=lambda p: None)
        model = load_model(RNN_O2M_MODEL_PATH, safe_mode=True)
        b = joblib.load(RNN_O2M_BUNDLE_PATH)

        tx_str = str(tx_id).strip()
        if tx_str not in b["id_to_idx"]:
            raise ValueError(f"Unknown Transaction_id: {tx_str}")
        pred_ids = np.argmax(model.predict(np.array([[b["id_to_idx"][tx_str]]]), verbose=0)[0], axis=-1)
        return " | ".join([b["idx_to_word"].get(i, "") for i in pred_ids if i != 0])

    @staticmethod
    def predict_many_to_one(details_text: str) -> dict:
        load_verified(RNN_M2O_MODEL_PATH, loader=lambda p: None)
        load_verified(RNN_M2O_BUNDLE_PATH, loader=lambda p: None)
        model = load_model(RNN_M2O_MODEL_PATH, safe_mode=True)
        b = joblib.load(RNN_M2O_BUNDLE_PATH)

        pad = pad_sequences(b["in_tok"].texts_to_sequences([details_text]), maxlen=b["max_len"], padding="post")
        probs = model.predict(pad, verbose=0)[0]
        cls = int(np.argmax(probs))
        return {"transaction_id": b["cls_to_id"][cls], "confidence": round(float(probs[cls]), 4)}

    @staticmethod
    def predict_one_to_one(tx_id: str) -> dict:
        load_verified(RNN_O2O_MODEL_PATH, loader=lambda p: None)
        load_verified(RNN_O2O_BUNDLE_PATH, loader=lambda p: None)
        model = load_model(RNN_O2O_MODEL_PATH, safe_mode=True)
        b = joblib.load(RNN_O2O_BUNDLE_PATH)

        tx_str = str(tx_id).strip()
        if tx_str not in b["id_to_idx"]:
            raise ValueError(f"Unknown Transaction_id: {tx_str}")
        probs = model.predict(np.array([[b["id_to_idx"][tx_str]]]), verbose=0)[0]
        cls = int(np.argmax(probs))
        return {
            "transaction_id": tx_str,
            "status": str(b["encoder"].inverse_transform([cls])[0]),
            "confidence": round(float(probs[cls]), 4),
        }

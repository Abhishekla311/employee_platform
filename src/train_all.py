import os
import pandas as pd
import mlflow
from dotenv import load_dotenv
import dagshub
from config.config_path import PREPROCESS_TEST_DATA_PATH, PREPROCESS_TRAIN_DATA_PATH
from src.data_integrity import load_verified
from src.logger import get_logger
from src.models.ann_models import ANNModelsSuite
from src.models.ml_models import MLModelsSuite
from src.models.ocr_pipeline import OCRDualPipeline

from src.models.rnn_models import RNNModelsSuite

load_dotenv(override=True)
logger = get_logger(__name__)

def _configure_mlflow():
    token = os.getenv("MLFLOW_TRACKING_PASSWORD")
    username = os.getenv("MLFLOW_TRACKING_USERNAME", "abhishekla311")
    if token:
        try:
            token= os.environ["MLFLOW_TRACKING_PASSWORD"]
            os.environ["DAGSHUB_USER_TOKEN"] = token
            os.environ["MLFLOW_TRACKING_USERNAME"] = "abhishekla311"
            
            dagshub.auth.add_app_token(token)
            dagshub.init(repo_owner="abhishekla311",repo_name="employee_platform",mlflow=True)
                        
            mlflow.set_experiment("employee_platform")
            logger.info(f"Connected to remote DagsHub MLflow as {username}")
            return
        except Exception as e:
            logger.warning(f"Remote DagsHub MLflow unavailable ({e}); falling back to local ./mlruns")

   
    mlflow.set_experiment("employee_platform")

def run_all_training():
    _configure_mlflow()

    train_df = load_verified(PREPROCESS_TRAIN_DATA_PATH)
    test_df = load_verified(PREPROCESS_TEST_DATA_PATH)
    full_df = pd.concat([train_df, test_df], ignore_index=True)

    with mlflow.start_run(run_name="Full_MultiModel_Suite"):
        logger.info("=== 1/4 Training ML Models (Random Forest) ===")
        ml_mae = MLModelsSuite.train_salary_rf(train_df, test_df)
        ml_tx_acc = MLModelsSuite.train_transaction_rf(train_df, test_df)

        logger.info("=== 2/4 Training ANN Models (TensorFlow Dense) ===")
        ann_mae = ANNModelsSuite.train_salary_ann(train_df, test_df)
        ann_bank_acc = ANNModelsSuite.train_bank_ann(train_df, test_df)

        logger.info("=== 3/4 Training RNN Sequence Models (4 Topologies) ===")
        RNNModelsSuite.train_all_rnn(full_df)

        logger.info("=== 4/4 Training EasyOCR + Dual RF Pipeline ===")
        OCRDualPipeline.train(full_df)

        mlflow.log_metrics({
            "ml_salary_mae": ml_mae,
            "ml_tx_accuracy": ml_tx_acc,
            "ann_salary_mae": ann_mae,
            "ann_bank_accuracy": ann_bank_acc,
        })
        logger.info("All 9 models trained, verified with SHA-256, and logged successfully!")

if __name__ == "__main__":
    run_all_training()

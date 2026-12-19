from src.lld.strategy_models import (
    ANNBankStrategy,
    ANNSalaryStrategy,
    MLSalaryStrategy,
    MLTransactionStrategy,
    NullPredictionStrategy,
    OCRScreenshotStrategy,
    PredictionStrategy,
    RNNManyToManyStrategy,
    RNNManyToOneStrategy,
    RNNOneToManyStrategy,
    RNNOneToOneStrategy,
)

class ModelFactory:
    _STRATEGIES = {
        "ml_salary": MLSalaryStrategy,
        "ml_tx": MLTransactionStrategy,
        "ann_salary": ANNSalaryStrategy,
        "ann_bank": ANNBankStrategy,
        "rnn_m2m": RNNManyToManyStrategy,
        "rnn_o2m": RNNOneToManyStrategy,
        "rnn_m2o": RNNManyToOneStrategy,
        "rnn_o2o": RNNOneToOneStrategy,
        "ocr_screenshot": OCRScreenshotStrategy,
    }

    @classmethod
    def get_strategy(cls, task_type: str) -> PredictionStrategy:
        strategy_cls = cls._STRATEGIES.get(task_type)
        if strategy_cls is None:
            return NullPredictionStrategy(reason=f"Unknown task_type: '{task_type}'")
        return strategy_cls()

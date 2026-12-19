import re
import time
from src.lld.model_factory import ModelFactory
from src.lld.strategy_models import NullPredictionStrategy
from src.logger import get_logger

logger = get_logger(__name__)

class InferenceMediator:
    """FastAPI, Guardrails, ModelFactory, और Audit Logging के बीच केंद्रीय मध्यस्थ (Mediator)।"""

    @staticmethod
    def _sanitize_payload(payload: dict) -> tuple[bool, dict, str]:
        if not payload:
            return False, {}, "Empty payload received"

        cleaned = {}
        for k, v in payload.items():
            if isinstance(v, str):
               
                if re.search(r"(<script|DROP\s+TABLE|__import__|eval\(|exec\()", v, re.IGNORECASE):
                    return False, {}, f"Security Guardrail blocked suspicious input in field '{k}'"
                cleaned[k] = v.strip()
            else:
                cleaned[k] = v
        return True, cleaned, ""

    def execute_prediction(self, task_type: str, payload: dict) -> dict:
        start_time = time.perf_counter()

        is_safe, safe_payload, error_msg = self._sanitize_payload(payload)
        if not is_safe:
            logger.warning(f"[Mediator Guardrail Alert] Task={task_type} | Reason={error_msg}")
            return NullPredictionStrategy(reason=error_msg).predict(payload)

        # Step 2: Factory से सही मॉडल Strategy लेना
        strategy = ModelFactory.get_strategy(task_type)

        try:
            result = strategy.predict(safe_payload)
        except Exception as e:
            logger.error(f"[Mediator Execution Error] Task={task_type} | Error={e}")
            result = NullPredictionStrategy(reason=f"Prediction execution failed: {str(e)}").predict(safe_payload)

     
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        result["latency_ms"] = latency_ms
        logger.info(f"[Mediator Audit] Task={task_type} | Status={result.get('status')} | Latency={latency_ms}ms")
        return result

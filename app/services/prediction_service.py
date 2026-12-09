from functools import lru_cache
from pathlib import Path
from app.core.config import settings, load_generic
from app.models.quality_model import QualityPredictor
from app.models.anomaly_model import AnomalyPredictor


def _model_path(key: str) -> Path:
    cfg = load_generic()
    return Path(__file__).resolve().parents[2] / cfg["model"][key]["path"]


@lru_cache(maxsize=1)
def get_quality_predictor() -> QualityPredictor:
    p = QualityPredictor()
    path = _model_path("quality")
    if not path.exists():
        raise FileNotFoundError(path)
    p.load(path)
    return p


@lru_cache(maxsize=1)
def get_anomaly_predictor() -> AnomalyPredictor:
    p = AnomalyPredictor()
    path = _model_path("anomaly")
    if not path.exists():
        raise FileNotFoundError(path)
    p.load(path)
    return p
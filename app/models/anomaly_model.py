import joblib
import numpy as np
from pathlib import Path
from sklearn.ensemble import IsolationForest
from app.models.base import BasePredictor


ANOMALY_FEATURE_ORDER = [
    "temperature", "pressure", "mixing_time",
    "batch_size", "defect_rate",
]


class AnomalyPredictor(BasePredictor):
    def __init__(self):
        self.model = IsolationForest(
            n_estimators=100,
            contamination=0.05,   # ~5% of data expected to be anomalous
            random_state=42,
        )
        self.version = "v1"

    def train(self, X, y=None):
        self.model.fit(X)

    def predict(self, features: dict) -> dict:
        row = [features.get(f, 0.0) or 0.0 for f in ANOMALY_FEATURE_ORDER]
        score = float(self.model.decision_function(np.array([row]))[0])
        is_anomaly = bool(self.model.predict(np.array([row]))[0] == -1)

        if score < -0.1:
            severity = "critical"
        elif is_anomaly:
            severity = "warning"
        else:
            severity = "normal"

        return {
            "is_anomaly": is_anomaly,
            "anomaly_score": round(score, 4),
            "severity": severity,
            "model_version": self.version,
        }

    def save(self, path: Path):
        joblib.dump(self.model, path)

    def load(self, path: Path):
        self.model = joblib.load(path)
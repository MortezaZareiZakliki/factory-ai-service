import joblib
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from app.models.base import BasePredictor


FEATURE_ORDER = [
    "temperature", "pressure", "mixing_time",
    "batch_size", "raw_material_quality_index",
]


class QualityPredictor(BasePredictor):
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.version = "v1"

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, features: dict) -> dict:
        row = [features.get(f, 0.0) or 0.0 for f in FEATURE_ORDER]
        value = float(self.model.predict(np.array([row]))[0])
        value = round(max(0.0, min(value, 100.0)), 2)
        if value < 5:
            status = "normal"
        elif value < 15:
            status = "warning"
        else:
            status = "critical"
        return {
            "predicted_defect_rate": value,
            "status": status,
            "model_version": self.version,
        }

    def save(self, path: Path):
        joblib.dump(self.model, path)

    def load(self, path: Path):
        self.model = joblib.load(path)
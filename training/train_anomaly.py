from pathlib import Path
from training.data_generator import generate
from app.models.anomaly_model import AnomalyPredictor, ANOMALY_FEATURE_ORDER

ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "anomaly_model.joblib"

df = generate()

# برای anomaly detection، عمداً چند outlier مصنوعی به داده اضافه می‌کنیم
# تا مدل یاد بگیرد چه چیزی «غیرعادی» است.
import pandas as pd
outliers = pd.DataFrame({
    "temperature": [120.0, 130.0, 50.0],
    "pressure": [3.5, 4.0, 0.5],
    "mixing_time": [90.0, 120.0, 5.0],
    "batch_size": [800.0, 900.0, 200.0],
    "raw_material_quality_index": [30.0, 25.0, 90.0],
    "defect_rate": [45.0, 60.0, 40.0],
})
df = pd.concat([df, outliers], ignore_index=True)

X = df[ANOMALY_FEATURE_ORDER].values

model = AnomalyPredictor()
model.train(X)
model.save(ARTIFACT)
print(f"Saved to {ARTIFACT}")
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from training.data_generator import generate
from app.models.quality_model import QualityPredictor, FEATURE_ORDER

ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "quality_model.joblib"

df = generate()
X = df[FEATURE_ORDER].values
y = df["defect_rate"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = QualityPredictor()
model.train(X_train, y_train)
preds = model.model.predict(X_test)
print(f"MAE: {mean_absolute_error(y_test, preds):.3f}")

model.save(ARTIFACT)
print(f"Saved to {ARTIFACT}")
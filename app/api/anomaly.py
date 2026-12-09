from fastapi import APIRouter, HTTPException
from app.schemas.anomaly import AnomalyFeatures, AnomalyPrediction
from app.services.prediction_service import get_anomaly_predictor

router = APIRouter()


@router.post("/anomaly", response_model=AnomalyPrediction)
def predict_anomaly(features: AnomalyFeatures):
    try:
        predictor = get_anomaly_predictor()
        return predictor.predict(features.model_dump())
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Anomaly model not trained yet. Run training/train_anomaly.py",
        )
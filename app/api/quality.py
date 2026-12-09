from fastapi import APIRouter, HTTPException
from app.schemas.quality import QualityFeatures, QualityPrediction
from app.services.prediction_service import get_quality_predictor

router = APIRouter()


@router.post("/quality", response_model=QualityPrediction)
def predict_quality(features: QualityFeatures):
    try:
        predictor = get_quality_predictor()
        return predictor.predict(features.model_dump())
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Quality model not trained yet. Run training/train_quality.py",
        )
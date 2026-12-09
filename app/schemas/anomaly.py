from pydantic import BaseModel, Field


class AnomalyFeatures(BaseModel):
    temperature: float = Field(..., description="Process temperature (C)")
    pressure: float = Field(..., description="Process pressure (bar)")
    mixing_time: float = Field(..., description="Mixing duration (min)")
    batch_size: float = Field(..., description="Batch size (kg)")
    defect_rate: float = Field(..., description="Observed defect rate (%)")


class AnomalyPrediction(BaseModel):
    is_anomaly: bool
    anomaly_score: float
    severity: str          # normal | warning | critical
    model_version: str
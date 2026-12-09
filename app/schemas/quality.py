from pydantic import BaseModel, Field


class QualityFeatures(BaseModel):
    temperature: float = Field(..., description="Process temperature (C)")
    pressure: float = Field(..., description="Process pressure (bar)")
    mixing_time: float = Field(..., description="Mixing duration (min)")
    batch_size: float = Field(..., description="Batch size (kg)")
    raw_material_quality_index: float | None = None


class QualityPrediction(BaseModel):
    predicted_defect_rate: float
    status: str          # normal | warning | critical
    model_version: str
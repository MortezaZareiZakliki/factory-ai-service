from fastapi import FastAPI
from app.api import health, quality, anomaly
from app.core.config import settings

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Industry-agnostic AI service for production quality & anomaly prediction.",
)

app.include_router(health.router, prefix="/api", tags=["health"])
app.include_router(quality.router, prefix="/api/predict", tags=["quality"])
app.include_router(anomaly.router, prefix="/api/predict", tags=["anomaly"])


@app.get("/")
def root():
    return {"service": settings.app_name, "docs": "/docs"}
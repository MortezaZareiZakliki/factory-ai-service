from pathlib import Path
import yaml
from pydantic_settings import BaseSettings

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "Factory AI Service"
    app_version: str = "1.0.0"
    features_file: Path = BASE_DIR / "configs" / "features.yaml"
    generic_config: Path = BASE_DIR / "configs" / "generic.yaml"
    db_connection: str | None = None

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()


def load_features() -> dict:
    with open(settings.features_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_generic() -> dict:
    with open(settings.generic_config, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
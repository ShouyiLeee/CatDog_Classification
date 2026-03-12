"""Application configuration via environment variables."""
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Model
    MODEL_PATH: str = "models/exported/model.pt"
    MODEL_VERSION: str = "1.0.0"
    CLASS_NAMES: List[str] = ["cat", "dog"]
    IMAGE_SIZE: int = 224
    CONFIDENCE_THRESHOLD: float = 0.5

    # TorchServe (optional integration)
    TORCHSERVE_HOST: str = "localhost"
    TORCHSERVE_PORT: int = 8080
    TORCHSERVE_MANAGEMENT_PORT: int = 8081
    USE_TORCHSERVE: bool = False

    # API
    API_TITLE: str = "CatDog Classification API"
    API_VERSION: str = "v1"
    API_PREFIX: str = "/api/v1"
    DEBUG: bool = False
    ALLOWED_ORIGINS: List[str] = ["*"]

    # Inference
    MAX_BATCH_SIZE: int = 8
    MAX_IMAGE_SIZE_MB: float = 10.0
    DEVICE: str = "auto"  # auto, cpu, cuda

    # Prometheus
    ENABLE_METRICS: bool = True


settings = Settings()

from functools import lru_cache
from os import getenv


class Settings:
    model_path: str = getenv("MODEL_PATH", "/app/models/final_model.joblib")
    emotion_model_path: str = getenv(
        "EMOTION_MODEL_PATH",
        "/app/models/emotion_go28_meta.joblib",
    )
    emotion_use_translator: bool = getenv("EMOTION_USE_TRANSLATOR", "false").lower() == "true"


@lru_cache
def get_settings() -> Settings:
    return Settings()

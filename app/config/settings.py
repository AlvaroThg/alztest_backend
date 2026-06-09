from functools import lru_cache
from os import getenv


class Settings:
    model_path: str = getenv("MODEL_PATH", "/app/models/detect_ai_model.pkl")
    semantic_model_path: str = getenv("SEMANTIC_MODEL_PATH", "/app/models/detect_ai_text_model.pkl")
    encoder_model_name: str = getenv("ENCODER_MODEL_NAME", "all-MiniLM-L6-v2")

    database_url: str = getenv(
        "DATABASE_URL",
        "postgresql+asyncpg://cogniscan:cogniscan@db:5432/cogniscan",
    )
    secret_key: str = getenv(
        "SECRET_KEY",
        "09d25e094faa6ca2556c818166b7a9563b93f7099f6f0f4caa6cf63b88e8d3e7",
    )
    algorithm: str = "HS256"
    access_token_expire_minutes: int = int(getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "480"))
    admin_username: str = getenv("ADMIN_USERNAME", "admin")
    admin_password: str = getenv("ADMIN_PASSWORD", "admin123")

    openai_api_key: str = getenv("OPENAI_API_KEY", "")
    openai_base_url: str = getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    openai_model: str = getenv("OPENAI_MODEL", "openai/whisper-large-v3-turbo")
    translation_model: str = getenv("TRANSLATION_MODEL", "openai/gpt-4o-mini")


@lru_cache
def get_settings() -> Settings:
    return Settings()

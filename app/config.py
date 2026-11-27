"""Configuración de la API, leída de variables de entorno (o del archivo .env).

Cada variable tiene su explicación en .env.example. Las que son secretas
(claves, contraseñas) NO tienen valor por defecto a propósito: si faltan, la
API no arranca y avisa cuál falta, en lugar de arrancar insegura.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Base de datos ---
    database_url: str = "postgresql+asyncpg://alztest:alztest@db:5432/alztest"

    # --- Modelo ---
    model_path: str = "models/alztest_model.json"

    # --- Voz a texto (cualquier proveedor compatible con la API de OpenAI) ---
    # Por defecto: Groq + Whisper large v3 (ver docs/API-KEYS.md).
    speech_to_text_api_key: str = ""
    speech_to_text_base_url: str = "https://api.groq.com/openai/v1"
    speech_to_text_model: str = "whisper-large-v3"
    speech_to_text_language: str = "es"
    speech_to_text_timeout_seconds: float = 60.0

    # --- Traducción (solo si el modelo está entrenado en inglés) ---
    translation_api_key: str = ""
    translation_base_url: str = "https://api.groq.com/openai/v1"
    translation_model: str = "llama-3.1-8b-instant"

    # --- Seguridad del panel de administración ---
    secret_key: str = Field(min_length=32)
    admin_username: str = "admin"
    admin_password: str = Field(min_length=8)
    access_token_expire_minutes: int = 480

    # --- Web ---
    # Orígenes que pueden llamar a la API desde un navegador. El frontend de
    # alztest llama desde su propio servidor, así que normalmente queda vacío.
    allowed_origins: list[str] = []
    max_audio_megabytes: float = 15.0


@lru_cache
def get_settings() -> Settings:
    return Settings()

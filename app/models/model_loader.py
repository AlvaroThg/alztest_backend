from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
from sentence_transformers import SentenceTransformer

from app.config.settings import get_settings


@lru_cache
def load_model() -> dict[str, Any]:
    model_path = Path(get_settings().model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"No se encontro el modelo en {model_path}. "
            f"Coloca el modelo como detect_ai_model.pkl o configura la variable de entorno correspondiente."
        )

    bundle: dict[str, Any] = joblib.load(model_path)
    return bundle


def get_model_status() -> dict[str, str | bool]:
    model_path = Path(get_settings().model_path)

    return {
        "configured_path": str(model_path),
        "exists": model_path.exists(),
        "filename": model_path.name,
    }


@lru_cache
def load_semantic_model() -> dict[str, Any]:
    model_path = Path(get_settings().semantic_model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"No se encontro el modelo semantico en {model_path}. "
            f"Coloca el modelo como detect_ai_text_model.pkl o configura la variable de entorno correspondiente."
        )

    bundle: dict[str, Any] = joblib.load(model_path)
    return bundle


@lru_cache
def load_encoder() -> SentenceTransformer:
    return SentenceTransformer(get_settings().encoder_model_name)


def get_semantic_model_status() -> dict[str, str | bool]:
    model_path = Path(get_settings().semantic_model_path)

    return {
        "configured_path": str(model_path),
        "exists": model_path.exists(),
        "filename": model_path.name,
    }

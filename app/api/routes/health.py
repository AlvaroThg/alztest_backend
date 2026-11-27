"""Ruta para saber si la API está viva (la usan Docker y Dokploy)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.ml.risk_model import load_risk_model

router = APIRouter(tags=["estado"])


@router.get("/health")
async def health(settings: Settings = Depends(get_settings)) -> dict[str, str | bool]:
    try:
        model = load_risk_model(settings.model_path)
        model_version = model.version
    except (FileNotFoundError, ValueError):
        model_version = ""

    return {
        "status": "ok" if model_version else "degraded",
        "model_version": model_version,
        "speech_to_text_configured": bool(settings.speech_to_text_api_key),
    }

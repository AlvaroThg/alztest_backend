from __future__ import annotations

import logging
import re

import httpx

from app.config.settings import get_settings

logger = logging.getLogger(__name__)


def _clean_base64(audio_base64: str) -> str:
    """Remove data URI prefix if present (e.g., 'data:audio/wav;base64,')"""
    if audio_base64.startswith("data:"):
        match = re.search(r"base64,(.+)", audio_base64)
        if match:
            return match.group(1)
    return audio_base64


async def transcribe_audio(audio_base64: str, audio_format: str = "wav") -> str:
    settings = get_settings()

    url = f"{settings.openai_base_url}/audio/transcriptions"
    clean_audio = _clean_base64(audio_base64)
    
    logger.info(f"🎤 Transcribiendo audio...")
    logger.info(f"📡 URL: {url}")
    logger.info(f"🤖 Modelo: {settings.openai_model}")
    logger.info(f"📦 Formato: {audio_format}")
    logger.info(f"🔑 API Key: {'✅ Configurada' if settings.openai_api_key else '❌ NO CONFIGURADA'}")
    logger.info(f"📏 Tamaño base64: {len(clean_audio)} caracteres")

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                url,
                headers={
                    "Authorization": f"Bearer {settings.openai_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.openai_model,
                    "input_audio": {
                        "data": clean_audio,
                        "format": audio_format,
                    },
                },
            )
            response.raise_for_status()
            data = response.json()

        transcripcion = data.get("text", "")
        logger.info(f"✅ Transcripción completada: {transcripcion[:100]}...")
        return transcripcion

    except httpx.HTTPStatusError as e:
        logger.error(f"❌ Error HTTP: {e.response.status_code}")
        logger.error(f"❌ Response body: {e.response.text}")
        logger.error(f"❌ Request URL: {e.request.url}")
        raise
    except httpx.RequestError as e:
        logger.error(f"❌ Error de conexión: {e}")
        raise
    except Exception as e:
        logger.error(f"❌ Error inesperado: {e}")
        raise

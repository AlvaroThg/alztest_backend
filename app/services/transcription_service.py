from __future__ import annotations

import base64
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


def _validate_base64(audio_base64: str) -> tuple[bool, str]:
    """Validate base64 string and return (is_valid, error_message)"""
    if not audio_base64:
        return False, "Base64 string is empty"
    
    try:
        decoded = base64.b64decode(audio_base64, validate=True)
        if len(decoded) < 100:
            return False, f"Audio too small: {len(decoded)} bytes"
        return True, f"Valid base64, {len(decoded)} bytes decoded"
    except Exception as e:
        return False, f"Invalid base64: {str(e)}"


async def transcribe_audio(audio_base64: str, audio_format: str = "wav") -> str:
    settings = get_settings()

    url = f"{settings.openai_base_url}/audio/transcriptions"
    clean_audio = _clean_base64(audio_base64)
    
    is_valid, validation_msg = _validate_base64(clean_audio)
    logger.info(f"🎤 Transcribiendo audio...")
    logger.info(f"📡 URL: {url}")
    logger.info(f"🤖 Modelo: {settings.openai_model}")
    logger.info(f"📦 Formato: {audio_format}")
    logger.info(f"🔑 API Key: {'✅ Configurada' if settings.openai_api_key else '❌ NO CONFIGURADA'}")
    logger.info(f"📏 Tamaño base64: {len(clean_audio)} caracteres")
    logger.info(f"✅ Validación: {validation_msg}")
    
    if not is_valid:
        logger.error(f"❌ Base64 inválido: {validation_msg}")
        raise ValueError(f"Audio inválido: {validation_msg}")

    audio_bytes = base64.b64decode(clean_audio)
    filename = f"audio.{audio_format}"
    mime_map = {"wav": "audio/wav", "mp3": "audio/mpeg", "ogg": "audio/ogg", "webm": "audio/webm", "m4a": "audio/mp4"}
    content_type = mime_map.get(audio_format, f"audio/{audio_format}")

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                url,
                headers={
                    "Authorization": f"Bearer {settings.openai_api_key}",
                },
                files={
                    "file": (filename, audio_bytes, content_type),
                },
                data={
                    "model": settings.openai_model,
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

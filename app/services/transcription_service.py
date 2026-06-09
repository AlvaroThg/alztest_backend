from __future__ import annotations

import base64
import logging

import httpx

from app.config.settings import get_settings

logger = logging.getLogger(__name__)


async def transcribe_audio(audio_base64: str, audio_format: str = "wav") -> str:
    settings = get_settings()

    url = f"{settings.openai_base_url}/audio/transcriptions"
    logger.info(f"🎤 Transcribiendo audio...")
    logger.info(f"📡 URL: {url}")
    logger.info(f"🤖 Modelo: {settings.openai_model}")
    logger.info(f"📦 Formato: {audio_format}")
    logger.info(f"🔑 API Key: {'✅ Configurada' if settings.openai_api_key else '❌ NO CONFIGURADA'}")

    try:
        audio_bytes = base64.b64decode(audio_base64)
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                url,
                headers={
                    "Authorization": f"Bearer {settings.openai_api_key}",
                },
                files={
                    "file": (f"audio.{audio_format}", audio_bytes, f"audio/{audio_format}"),
                },
                data={
                    "model": settings.openai_model,
                    "language": "es",
                    "prompt": (
                        "Transcribe the following Spanish audio into English text. "
                        "IMPORTANT: Preserve all speech disfluencies exactly as they occur: "
                        "stuttering, word repetitions (e.g., 'the the water'), false starts, "
                        "filled pauses (um, uh), silent pauses, and self-corrections. "
                        "Do NOT clean up or normalize the speech. "
                        "Maintain the natural flow and imperfections of the spoken language."
                    ),
                },
            )
            response.raise_for_status()
            data = response.json()

        transcripcion = data.get("text", "")
        logger.info(f"✅ Transcripción completada: {transcripcion[:100]}...")
        return transcripcion

    except httpx.HTTPStatusError as e:
        logger.error(f"❌ Error HTTP: {e.response.status_code} - {e.response.text}")
        raise
    except httpx.RequestError as e:
        logger.error(f"❌ Error de conexión: {e}")
        raise
    except Exception as e:
        logger.error(f"❌ Error inesperado: {e}")
        raise

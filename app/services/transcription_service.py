from __future__ import annotations

import asyncio
import base64
import logging
import re
import tempfile
from pathlib import Path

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


async def _convert_to_wav(audio_base64: str, source_format: str) -> str:
    """Convert audio to wav format using ffmpeg. Returns base64-encoded wav."""
    audio_bytes = base64.b64decode(audio_base64)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = Path(tmpdir) / f"input.{source_format}"
        output_path = Path(tmpdir) / "output.wav"
        
        input_path.write_bytes(audio_bytes)
        
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-i", str(input_path),
            "-ar", "16000", "-ac", "1", str(output_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        
        if proc.returncode != 0:
            logger.error(f"❌ ffmpeg stderr: {stderr.decode()}")
            raise RuntimeError("ffmpeg conversion failed")
        
        wav_bytes = output_path.read_bytes()
        duration_sec = len(wav_bytes) / (16000 * 2 * 1)  # sample_rate * bytes_per_sample * channels
        logger.info(f"📊 Audio convertido: {duration_sec:.1f} segundos, {len(wav_bytes)} bytes")
        
        return base64.b64encode(wav_bytes).decode("utf-8")


async def _translate_to_english(text: str) -> str:
    """Translate text to English using a chat model."""
    settings = get_settings()
    
    if not text.strip():
        return text
    
    url = f"{settings.openai_base_url}/chat/completions"
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            url,
            headers={
                "Authorization": f"Bearer {settings.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.translation_model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a medical transcription translator. Translate the following speech transcript to English.\n"
                            "CRITICAL: Preserve ALL speech disfluencies exactly as they appear: filler words (um, uh, eh, like), "
                            "repetitions, false starts, pauses, self-corrections, and fragmented sentences.\n"
                            "Do NOT clean, normalize, or restructure the text. Translate word-for-word preserving the speaker's "
                            "exact speech pattern. These disfluencies are medically important.\n"
                            "Return ONLY the translation."
                        )
                    },
                    {
                        "role": "user",
                        "content": text
                    }
                ],
                "temperature": 0.3,
            },
        )
        response.raise_for_status()
        data = response.json()
    
    translated = data["choices"][0]["message"]["content"].strip()
    return translated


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

    if audio_format.lower() in ("webm", "ogg", "m4a", "mp4", "aac"):
        logger.info(f"🔄 Convirtiendo {audio_format} a wav...")
        clean_audio = await _convert_to_wav(clean_audio, audio_format)
        audio_format = "wav"
        logger.info(f"✅ Conversión completada. Nuevo tamaño: {len(clean_audio)} caracteres")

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
            
            if response.status_code != 200:
                logger.error(f"❌ Error HTTP: {response.status_code}")
                logger.error(f"❌ Response body: {response.text}")
                logger.error(f"❌ Response headers: {dict(response.headers)}")
                logger.error(f"❌ Request headers: Authorization=Bearer ***")
                logger.error(f"❌ Audio format sent: {audio_format}")
                logger.error(f"❌ Audio size sent: {len(clean_audio)} chars")
            
            response.raise_for_status()
            data = response.json()

        transcripcion = data.get("text", "")
        logger.info("=" * 60)
        logger.info("📝 TRANSCRIPCIÓN CRUDA (español):")
        logger.info(transcripcion)
        logger.info("=" * 60)
        
        logger.info(f"🔄 Traduciendo a inglés...")
        transcripcion_en = await _translate_to_english(transcripcion)
        logger.info("=" * 60)
        logger.info(" TRADUCCIÓN (inglés):")
        logger.info(transcripcion_en)
        logger.info("=" * 60)
        
        return transcripcion_en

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

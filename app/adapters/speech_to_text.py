"""Convierte la grabación de la persona en texto.

El resto del sistema solo conoce la interfaz `SpeechToText`. Cambiar de
proveedor (Groq, OpenAI, Deepgram...) es escribir otra clase con el mismo
método `transcribe`, sin tocar el análisis.

`OpenAICompatibleSpeechToText` funciona con cualquier proveedor que copie la
API de OpenAI (/audio/transcriptions): Groq, OpenAI, Fireworks, etc. Solo
cambian la URL, la clave y el nombre del modelo en el .env.
"""

from __future__ import annotations

import logging
from typing import Protocol

import httpx

from app.services.errors import ExternalServiceError, ServiceNotConfiguredError

logger = logging.getLogger(__name__)

# Los navegadores graban en webm (Chrome, Firefox) o mp4 (Safari).
AUDIO_MIME_TYPES = {
    "webm": "audio/webm",
    "mp4": "audio/mp4",
    "m4a": "audio/mp4",
    "mp3": "audio/mpeg",
    "mpeg": "audio/mpeg",
    "wav": "audio/wav",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
}

# Whisper tiende a "limpiar" el habla y borrar las dudas. Un texto de ejemplo
# con muletillas le indica que las conserve (técnica recomendada en la guía
# de voz a texto de OpenAI). Las muletillas son justamente una de las señales
# que mide alztest.
VERBATIM_PROMPT = (
    "Eh... bueno, mmm, hay un niño, el niño está... ¿cómo se llama? Eh, "
    "la señora lava los platos y, mmm, el agua se cae."
)


class SpeechToText(Protocol):
    """Cualquier servicio que transforme audio en texto."""

    async def transcribe(self, audio: bytes, audio_format: str) -> str: ...


class OpenAICompatibleSpeechToText:
    def __init__(self, api_key: str, base_url: str, model: str, language: str, timeout_seconds: float) -> None:
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/audio/transcriptions"
        self._model = model
        self._language = language
        self._timeout_seconds = timeout_seconds

    async def transcribe(self, audio: bytes, audio_format: str) -> str:
        if not self._api_key:
            raise ServiceNotConfiguredError(
                "El análisis por voz no está disponible en este momento. Podés escribir tu descripción."
            )

        mime_type = AUDIO_MIME_TYPES.get(audio_format, "application/octet-stream")
        try:
            async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                response = await client.post(
                    self._url,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    files={"file": (f"descripcion.{audio_format}", audio, mime_type)},
                    data={
                        "model": self._model,
                        "language": self._language,
                        "prompt": VERBATIM_PROMPT,
                        "response_format": "json",
                        "temperature": "0",
                    },
                )
        except httpx.HTTPError as error:
            logger.warning("No se pudo contactar al servicio de voz a texto: %s", error)
            raise ExternalServiceError("No pudimos escuchar tu audio ahora. Probá de nuevo en un momento.") from error

        if response.status_code != 200:
            # El detalle técnico queda en el log; a la persona le damos un mensaje claro.
            logger.warning("Voz a texto respondió %s: %s", response.status_code, response.text[:500])
            raise ExternalServiceError("No pudimos escuchar tu audio ahora. Probá de nuevo en un momento.")

        return str(response.json().get("text", "")).strip()

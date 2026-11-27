"""Traduce la descripción al idioma del modelo, solo cuando hace falta.

El modelo que viene con alztest está entrenado en español, así que lo normal
es que NO se traduzca nada (`NoTranslation`). La traducción existe para el
caso en que se entrene con DementiaBank, que está en inglés.
"""

from __future__ import annotations

import logging
from typing import Protocol

import httpx

from app.services.errors import ExternalServiceError, ServiceNotConfiguredError

logger = logging.getLogger(__name__)

TRANSLATION_INSTRUCTIONS = (
    "Translate the user's Spanish text to English, word for word. Keep every filler "
    "word (eh, mmm), repetition, false start and unfinished sentence exactly as they "
    "are, because they are measured later. Do not correct, summarize or explain. "
    "Return only the translation."
)


class Translator(Protocol):
    async def translate(self, text: str) -> str: ...


class NoTranslation:
    """El modelo habla el mismo idioma que la persona: el texto pasa igual."""

    async def translate(self, text: str) -> str:
        return text


class OpenAICompatibleTranslator:
    """Traduce con cualquier modelo de chat compatible con la API de OpenAI."""

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model

    async def translate(self, text: str) -> str:
        if not self._api_key:
            raise ServiceNotConfiguredError("Falta configurar TRANSLATION_API_KEY para usar un modelo en inglés.")

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    self._url,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={
                        "model": self._model,
                        "temperature": 0,
                        "messages": [
                            {"role": "system", "content": TRANSLATION_INSTRUCTIONS},
                            {"role": "user", "content": text},
                        ],
                    },
                )
            response.raise_for_status()
        except httpx.HTTPError as error:
            logger.warning("Falló la traducción: %s", error)
            raise ExternalServiceError("No pudimos procesar tu descripción ahora. Probá de nuevo.") from error

        return response.json()["choices"][0]["message"]["content"].strip()

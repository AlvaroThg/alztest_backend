"""Errores que la persona puede entender.

Cada error trae un mensaje en lenguaje simple (se muestra tal cual en la web)
y el código HTTP que corresponde. Las rutas no tienen que adivinar nada.
"""

from __future__ import annotations


class ScreeningError(Exception):
    """Base de todos los errores esperables del análisis."""

    status_code = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidAudioError(ScreeningError):
    status_code = 400


class NotEnoughSpeechError(ScreeningError):
    status_code = 422


class ServiceNotConfiguredError(ScreeningError):
    status_code = 503


class ExternalServiceError(ScreeningError):
    status_code = 502

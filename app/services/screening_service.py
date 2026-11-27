"""El caso de uso principal: analizar una descripción y devolver el semáforo.

    audio ──► voz a texto ──┐
                            ├─► (traducción, si el modelo es en inglés)
    texto ──────────────────┘          │
                                       ▼
                         señales del lenguaje (app/ml/features.py)
                                       │
                                       ▼
                     modelo (app/ml/risk_model.py) ──► probabilidad
                                       │
                                       ▼
                     semáforo (app/domain/risk.py) ──► verde / ámbar / rojo
                                       │
                                       ▼
                         se guarda el resultado (el texto, solo si la persona aceptó;
                                                 el audio, nunca)

Esta clase no sabe nada de HTTP ni de SQL: recibe sus herramientas ya
armadas (inyección de dependencias). Así se puede probar con versiones
falsas de cada una y cambiar una pieza sin tocar las demás.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass

from app.adapters.screening_repository import ScreeningRepository
from app.adapters.speech_to_text import AUDIO_MIME_TYPES, SpeechToText
from app.adapters.translator import Translator
from app.db.models import Screening
from app.domain.risk import RiskLevel, classify_risk
from app.ml.features import (
    FEATURES,
    MINIMUM_WORDS_FOR_ANALYSIS,
    TooLittleSpeechError,
    extract_features,
    split_into_words,
)
from app.ml.risk_model import RiskEstimate, RiskModel
from app.services.errors import InvalidAudioError, NotEnoughSpeechError

# Si las señales de un grupo suman más que esto a favor del riesgo, el grupo
# se muestra como "a observar". Es una regla de presentación, no del modelo.
GROUP_WATCH_LIMIT = 0.3

SIGNAL_GROUPS = {
    "vocabulary": (
        "Variedad de palabras",
        "Qué tan variado es el vocabulario que usaste para contar la escena.",
    ),
    "fluency": (
        "Fluidez",
        "Si las frases salieron de corrido o con muchas dudas, repeticiones y palabras que no salen.",
    ),
    "content": (
        "Detalles de la imagen",
        "Cuántos elementos de la escena nombraste y con qué precisión.",
    ),
}


@dataclass(frozen=True)
class Person:
    age: int
    sex: str  # "female" o "male"
    allow_text_storage: bool = False  # aceptó que se guarde el texto de su descripción


@dataclass(frozen=True)
class SignalGroupResult:
    key: str
    label: str
    description: str
    needs_attention: bool


@dataclass(frozen=True)
class ScreeningResult:
    screening_id: str  # para encontrar la prueba en el panel (por ejemplo, al pedir el informe)
    risk_level: RiskLevel
    probability: float
    signal_groups: tuple[SignalGroupResult, ...]
    features: dict[str, float]
    word_count: int
    model_version: str
    model_is_demo: bool


class ScreeningService:
    def __init__(
        self,
        model: RiskModel,
        speech_to_text: SpeechToText,
        translator: Translator,
        repository: ScreeningRepository,
        max_audio_bytes: int,
    ) -> None:
        self._model = model
        self._speech_to_text = speech_to_text
        self._translator = translator
        self._repository = repository
        self._max_audio_bytes = max_audio_bytes

    async def screen_audio(self, audio_base64: str, audio_format: str, person: Person) -> ScreeningResult:
        audio = self._decode_audio(audio_base64, audio_format)
        transcript = await self._speech_to_text.transcribe(audio, audio_format)
        return await self._screen_transcript(transcript, person, input_mode="audio")

    async def screen_text(self, text: str, person: Person) -> ScreeningResult:
        return await self._screen_transcript(text, person, input_mode="text")

    async def _screen_transcript(self, transcript: str, person: Person, input_mode: str) -> ScreeningResult:
        text_for_model = await self._translator.translate(transcript)

        try:
            features = extract_features(text_for_model, self._model.language)
        except TooLittleSpeechError as error:
            raise NotEnoughSpeechError(
                f"Necesitamos un poco más para analizar: al menos {MINIMUM_WORDS_FOR_ANALYSIS} palabras. "
                "Contá todo lo que veas en la imagen, sin apuro."
            ) from error

        estimate = self._model.estimate(features)
        risk_level = classify_risk(estimate.probability, self._model.thresholds)

        saved = await self._repository.save(
            Screening(
                age=person.age,
                sex=person.sex,
                input_mode=input_mode,
                risk_level=risk_level.value,
                probability=estimate.probability,
                features=features,
                model_version=self._model.version,
                out_of_range_signals=list(estimate.out_of_range),
                out_of_range_count=len(estimate.out_of_range),
                text_storage_consent=person.allow_text_storage,
                # Se guarda lo que dijo la persona (en su idioma), no la traducción.
                transcript=transcript if person.allow_text_storage else None,
            )
        )

        return ScreeningResult(
            screening_id=str(saved.id),
            risk_level=risk_level,
            probability=estimate.probability,
            signal_groups=summarize_signal_groups(estimate),
            features=features,
            word_count=len(split_into_words(text_for_model)),
            model_version=self._model.version,
            model_is_demo=bool(self._model.metadata.get("dataset", {}).get("synthetic", False)),
        )

    def _decode_audio(self, audio_base64: str, audio_format: str) -> bytes:
        if audio_format not in AUDIO_MIME_TYPES:
            supported = ", ".join(sorted(AUDIO_MIME_TYPES))
            raise InvalidAudioError(f"No reconocemos el formato «{audio_format}». Usá uno de estos: {supported}.")

        # Algunos navegadores mandan "data:audio/webm;base64,...."; nos quedamos con los datos.
        if audio_base64.startswith("data:"):
            audio_base64 = audio_base64.split(",", 1)[-1]

        try:
            audio = base64.b64decode(audio_base64, validate=True)
        except (binascii.Error, ValueError) as error:
            raise InvalidAudioError("El audio llegó dañado. Probá grabarlo de nuevo.") from error

        if len(audio) < 1_000:
            raise InvalidAudioError("La grabación quedó vacía. Revisá que el micrófono esté activado.")
        if len(audio) > self._max_audio_bytes:
            raise InvalidAudioError("La grabación es demasiado larga. Con 90 segundos alcanza.")
        return audio


def summarize_signal_groups(estimate: RiskEstimate) -> tuple[SignalGroupResult, ...]:
    """Agrupa las señales en 3 ideas simples para mostrarle a la persona."""
    group_of = {feature.name: feature.group for feature in FEATURES}
    push_towards_risk = {group: 0.0 for group in SIGNAL_GROUPS}
    for item in estimate.contributions:
        push_towards_risk[group_of[item.name]] += item.contribution

    return tuple(
        SignalGroupResult(
            key=group,
            label=label,
            description=description,
            needs_attention=push_towards_risk[group] > GROUP_WATCH_LIMIT,
        )
        for group, (label, description) in SIGNAL_GROUPS.items()
    )

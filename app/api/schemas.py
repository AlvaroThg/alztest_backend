"""Qué recibe y qué devuelve la API (el "contrato" con el frontend).

Pydantic valida cada pedido antes de que llegue al código: si la edad no es
un número o falta un campo, la API responde 422 sola, con el detalle.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

Sex = Literal["female", "male"]
RiskLevelName = Literal["green", "amber", "red"]
LabelGroup = Literal["control", "deterioro", "simulado"]


class PersonFields(BaseModel):
    age: int = Field(ge=18, le=110, description="Edad en años.")
    sex: Sex
    allow_text_storage: bool = Field(
        default=False,
        description="True si la persona aceptó que se guarde el texto de su descripción (nunca el audio).",
    )


class AudioScreeningRequest(PersonFields):
    audio_base64: str = Field(min_length=1, description="Audio codificado en base64.")
    audio_format: str = Field(default="webm", description="webm, mp4, m4a, mp3, wav, ogg o flac.")


class TextScreeningRequest(PersonFields):
    text: str = Field(min_length=1, max_length=5_000, description="Descripción escrita, en español.")


class SignalGroupResponse(BaseModel):
    key: str
    label: str
    description: str
    needs_attention: bool


class ScreeningResponse(BaseModel):
    screening_id: str = Field(description="Identificador de la prueba guardada.")
    risk_level: RiskLevelName
    probability: float = Field(description="Qué tan marcadas están las señales, de 0 a 1. No es un diagnóstico.")
    signal_groups: list[SignalGroupResponse]
    features: dict[str, float]
    word_count: int
    model_version: str
    model_is_demo: bool = Field(description="True si el modelo se entrenó con datos sintéticos.")


class ErrorResponse(BaseModel):
    detail: str


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class DailyCountResponse(BaseModel):
    day: date
    count: int


class SummaryResponse(BaseModel):
    total: int
    by_risk_level: dict[str, int]
    by_input_mode: dict[str, int]
    last_30_days: list[DailyCountResponse]
    with_out_of_range: int = Field(description="Pruebas con alguna señal fuera del rango que el modelo conoce.")
    with_transcript: int = Field(description="Pruebas con el texto guardado (con consentimiento).")
    labeled: int = Field(description="Pruebas con texto y etiqueta: listas para entrenar.")


class ScreeningRow(BaseModel):
    id: str
    created_at: datetime
    age: int
    sex: str
    input_mode: str
    risk_level: str
    probability: float
    model_version: str
    out_of_range_count: int
    has_transcript: bool
    label_group: LabelGroup | None
    participant_ref: str | None


class ScreeningDetail(ScreeningRow):
    transcript: str | None
    features: dict[str, float]
    out_of_range_signals: list[str]


class LabelRequest(BaseModel):
    label_group: LabelGroup | None = Field(description="null para quitar la etiqueta.")
    participant_ref: str | None = Field(
        default=None,
        max_length=100,
        description="Apodo de quien hizo la prueba (ej.: «alvaro»). Evita que sus pruebas queden en entrenamiento y en prueba a la vez.",
    )


class ScreeningPage(BaseModel):
    total: int
    skip: int
    limit: int
    items: list[ScreeningRow]


class FeatureWeightResponse(BaseModel):
    name: str
    label: str
    weight: float


class ModelInfoResponse(BaseModel):
    version: str
    language: str
    algorithm: str | None
    trained_at: str | None
    thresholds: dict[str, float]
    metrics: dict
    dataset: dict
    warning: str | None
    features: list[FeatureWeightResponse]

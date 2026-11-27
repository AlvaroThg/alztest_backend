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


class PersonFields(BaseModel):
    age: int = Field(ge=18, le=110, description="Edad en años.")
    sex: Sex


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


class ScreeningRow(BaseModel):
    id: str
    created_at: datetime
    age: int
    sex: str
    input_mode: str
    risk_level: str
    probability: float
    model_version: str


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

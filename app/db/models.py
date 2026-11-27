"""Tablas de la base de datos.

Qué se guarda y qué no:
* Siempre: edad, sexo, color del semáforo, las señales numéricas, la
  versión del modelo y qué señales salieron del rango conocido por el modelo.
* El TEXTO de la descripción, solo si la persona marcó la casilla
  «Acepto que se guarde el texto» (text_storage_consent). Sirve para
  reentrenar el modelo con habla real.
* Nunca: el audio. Se usa para pasarlo a texto y se descarta.

Las columnas `label_group` y `participant_ref` las completa el equipo desde el
panel, para poder usar la prueba como dato de entrenamiento.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text, Uuid, false, func, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Screening(Base):
    """Una prueba completada."""

    __tablename__ = "screenings"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    age: Mapped[int] = mapped_column(Integer)
    sex: Mapped[str] = mapped_column(String(10))
    input_mode: Mapped[str] = mapped_column(String(10))  # "audio" o "text"
    risk_level: Mapped[str] = mapped_column(String(10), index=True)  # "green", "amber" o "red"
    probability: Mapped[float] = mapped_column(Float)
    features: Mapped[dict[str, float]] = mapped_column(JSON)
    model_version: Mapped[str] = mapped_column(String(50))

    # --- Agregadas en la versión 2 (la migración las suma a tablas existentes) ---

    # Señales con valores que el modelo nunca vio al entrenar (ver app/ml/risk_model.py).
    out_of_range_signals: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    # La cantidad, aparte, para poder contarla con SQL simple en cualquier base.
    out_of_range_count: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))

    text_storage_consent: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    transcript: Mapped[str | None] = mapped_column(Text, nullable=True)  # solo con consentimiento

    # Etiqueta para entrenar: "control", "deterioro" o "simulado" (app/ml/dataset_contract.py).
    label_group: Mapped[str | None] = mapped_column(String(20), nullable=True)
    # Quién hizo la prueba, con un apodo (ej.: "alvaro"), para que las pruebas de una
    # misma persona no queden repartidas entre entrenamiento y prueba final.
    participant_ref: Mapped[str | None] = mapped_column(String(100), nullable=True)


class AdminUser(Base):
    """Persona del equipo con acceso al panel."""

    __tablename__ = "admin_users"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    username: Mapped[str] = mapped_column(String(255), unique=True)
    hashed_password: Mapped[str] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

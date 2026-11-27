"""Tablas de la base de datos.

Qué se guarda y qué no:
* Se guarda: edad, sexo, color del semáforo, las señales numéricas y la
  versión del modelo. Alcanza para las estadísticas del panel.
* NO se guarda: el audio ni el texto de la descripción. Son datos personales
  y alztest no los necesita después de calcular el resultado.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Uuid, func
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


class AdminUser(Base):
    """Persona del equipo con acceso al panel."""

    __tablename__ = "admin_users"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    username: Mapped[str] = mapped_column(String(255), unique=True)
    hashed_password: Mapped[str] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

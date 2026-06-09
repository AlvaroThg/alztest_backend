from __future__ import annotations

from sqlalchemy import Boolean, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDMixin


class Prediction(Base, UUIDMixin):
    __tablename__ = "predictions"

    edad: Mapped[int]
    genero_fem: Mapped[int]
    ttr: Mapped[float]
    mlu: Mapped[float]
    pausas: Mapped[int]
    densidad_semantica: Mapped[float]
    prediction: Mapped[int]
    result: Mapped[str]
    probability: Mapped[float]


class AdminUser(Base, UUIDMixin):
    __tablename__ = "admin_users"

    username: Mapped[str] = mapped_column(String(255), unique=True)
    hashed_password: Mapped[str]
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

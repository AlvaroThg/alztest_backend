"""Guarda y consulta pruebas en la base de datos.

Toda consulta SQL del sistema vive aquí. Si mañana se cambia de base de
datos, solo cambia este archivo.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Screening


@dataclass(frozen=True)
class DailyCount:
    day: date
    count: int


@dataclass(frozen=True)
class ScreeningSummary:
    total: int
    by_risk_level: dict[str, int]
    by_input_mode: dict[str, int]
    last_30_days: list[DailyCount]
    with_out_of_range: int  # pruebas con al menos una señal fuera del rango conocido
    with_transcript: int  # pruebas con texto guardado (con consentimiento)
    labeled: int  # pruebas con texto y etiqueta: listas para entrenar


class ScreeningRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save(self, screening: Screening) -> Screening:
        self._session.add(screening)
        await self._session.commit()
        return screening

    async def get(self, screening_id: uuid.UUID) -> Screening | None:
        return await self._session.get(Screening, screening_id)

    async def set_label(
        self, screening: Screening, label_group: str | None, participant_ref: str | None
    ) -> Screening:
        screening.label_group = label_group
        screening.participant_ref = participant_ref
        await self._session.commit()
        return screening

    async def delete(self, screening: Screening) -> None:
        await self._session.delete(screening)
        await self._session.commit()

    async def list_recent(self, skip: int, limit: int) -> tuple[list[Screening], int]:
        """Devuelve una página de pruebas (las más nuevas primero) y el total."""
        total = await self._session.scalar(select(func.count(Screening.id))) or 0
        result = await self._session.scalars(
            select(Screening).order_by(Screening.created_at.desc()).offset(skip).limit(limit)
        )
        return list(result), total

    async def list_training_ready(self) -> list[Screening]:
        """Pruebas con texto guardado y etiqueta: las que sirven para entrenar."""
        result = await self._session.scalars(
            select(Screening)
            .where(Screening.transcript.is_not(None), Screening.label_group.is_not(None))
            .order_by(Screening.created_at)
        )
        return list(result)

    async def summarize(self) -> ScreeningSummary:
        return ScreeningSummary(
            total=await self._count(),
            by_risk_level=await self._count_by(Screening.risk_level),
            by_input_mode=await self._count_by(Screening.input_mode),
            last_30_days=await self._count_per_day(days=30),
            with_out_of_range=await self._count(Screening.out_of_range_count > 0),
            with_transcript=await self._count(Screening.transcript.is_not(None)),
            labeled=await self._count(Screening.transcript.is_not(None), Screening.label_group.is_not(None)),
        )

    async def _count(self, *conditions) -> int:
        return await self._session.scalar(select(func.count(Screening.id)).where(*conditions)) or 0

    async def _count_by(self, column) -> dict[str, int]:
        rows = await self._session.execute(select(column, func.count(Screening.id)).group_by(column))
        return {str(value): count for value, count in rows.all()}

    async def _count_per_day(self, days: int) -> list[DailyCount]:
        since = datetime.now(timezone.utc) - timedelta(days=days)
        day_column = func.date(Screening.created_at)
        rows = await self._session.execute(
            select(day_column, func.count(Screening.id))
            .where(Screening.created_at >= since)
            .group_by(day_column)
            .order_by(day_column)
        )
        return [DailyCount(day=to_date(day), count=count) for day, count in rows.all()]


def to_date(value: date | str) -> date:
    """Postgres devuelve una fecha; SQLite (en los tests) devuelve texto."""
    return value if isinstance(value, date) else date.fromisoformat(value)

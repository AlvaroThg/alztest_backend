"""Guarda y consulta pruebas en la base de datos.

Toda consulta SQL del sistema vive aquí. Si mañana se cambia de base de
datos, solo cambia este archivo.
"""

from __future__ import annotations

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


class ScreeningRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save(self, screening: Screening) -> Screening:
        self._session.add(screening)
        await self._session.commit()
        return screening

    async def list_recent(self, skip: int, limit: int) -> tuple[list[Screening], int]:
        """Devuelve una página de pruebas (las más nuevas primero) y el total."""
        total = await self._session.scalar(select(func.count(Screening.id))) or 0
        result = await self._session.scalars(
            select(Screening).order_by(Screening.created_at.desc()).offset(skip).limit(limit)
        )
        return list(result), total

    async def summarize(self) -> ScreeningSummary:
        total = await self._session.scalar(select(func.count(Screening.id))) or 0
        return ScreeningSummary(
            total=total,
            by_risk_level=await self._count_by(Screening.risk_level),
            by_input_mode=await self._count_by(Screening.input_mode),
            last_30_days=await self._count_per_day(days=30),
        )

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

"""Conexión a la base de datos y creación de tablas al arrancar."""

from __future__ import annotations

from collections.abc import AsyncIterator

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.auth.security import hash_password
from app.db.models import AdminUser, Base


class Database:
    """Agrupa el motor de conexión y la fábrica de sesiones."""

    def __init__(self, database_url: str) -> None:
        self.engine: AsyncEngine = create_async_engine(database_url, pool_pre_ping=True)
        self.session_factory = async_sessionmaker(self.engine, expire_on_commit=False)

    async def create_tables(self) -> None:
        """Crea las tablas que falten. (Para cambios de columnas, usar migraciones)."""
        async with self.engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

    async def ensure_admin(self, username: str, password: str) -> None:
        """Crea el usuario del panel, o actualiza su contraseña con la del .env."""
        async with self.session_factory() as session:
            admin = await session.scalar(select(AdminUser).where(AdminUser.username == username))
            if admin is None:
                session.add(AdminUser(username=username, hashed_password=hash_password(password)))
            else:
                admin.hashed_password = hash_password(password)
            await session.commit()

    async def session(self) -> AsyncIterator[AsyncSession]:
        """Una sesión por pedido HTTP; se cierra sola al terminar."""
        async with self.session_factory() as session:
            yield session

    async def close(self) -> None:
        await self.engine.dispose()

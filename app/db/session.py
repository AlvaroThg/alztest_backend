"""Conexión a la base de datos, creación de tablas y migraciones simples al arrancar."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

from sqlalchemy import Connection, inspect, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.auth.security import hash_password
from app.db.models import AdminUser, Base

logger = logging.getLogger("alztest")


class Database:
    """Agrupa el motor de conexión y la fábrica de sesiones."""

    def __init__(self, database_url: str) -> None:
        self.engine: AsyncEngine = create_async_engine(database_url, pool_pre_ping=True)
        self.session_factory = async_sessionmaker(self.engine, expire_on_commit=False)

    async def create_tables(self) -> None:
        """Crea las tablas que falten y les agrega las columnas nuevas."""
        async with self.engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
            added = await connection.run_sync(add_missing_columns)
        for column in added:
            logger.info("Migración: se agregó la columna %s.", column)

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


def add_missing_columns(connection: Connection) -> list[str]:
    """Agrega a cada tabla las columnas que el código tiene y la base todavía no.

    `create_all` crea tablas nuevas, pero no toca las que ya existen. Esta
    función cubre el caso más común al evolucionar el sistema: sumar una
    columna. Solo AGREGA (nunca borra ni cambia tipos), así que es segura de
    correr en cada arranque. Para cambios destructivos (renombrar, cambiar un
    tipo, borrar) conviene adoptar Alembic.
    """
    inspector = inspect(connection)
    dialect = connection.dialect
    quote = dialect.identifier_preparer.quote
    added: list[str] = []

    for table in Base.metadata.sorted_tables:
        existing_columns = {column["name"] for column in inspector.get_columns(table.name)}
        for column in table.columns:
            if column.name in existing_columns:
                continue
            if not column.nullable and column.server_default is None:
                raise RuntimeError(
                    f"La columna {table.name}.{column.name} es obligatoria y no tiene valor por defecto: "
                    "no se puede agregar a una tabla con filas. Dale un server_default o hacela opcional."
                )

            statement = f"ALTER TABLE {quote(table.name)} ADD COLUMN {quote(column.name)} {column.type.compile(dialect=dialect)}"
            if column.server_default is not None:
                default = column.server_default.arg
                default_sql = default if isinstance(default, str) else default.compile(dialect=dialect)
                statement += f" DEFAULT {default_sql}"
            if not column.nullable:
                statement += " NOT NULL"

            connection.execute(text(statement))
            added.append(f"{table.name}.{column.name}")
    return added

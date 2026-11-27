"""La base de producción ya tiene la tabla de la versión 1: hay que sumarle columnas sin perder filas."""

import asyncio

from sqlalchemy import inspect, text

from app.db.session import Database

VERSION_1_TABLE = """
CREATE TABLE screenings (
    id CHAR(32) PRIMARY KEY,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    age INTEGER NOT NULL,
    sex VARCHAR(10) NOT NULL,
    input_mode VARCHAR(10) NOT NULL,
    risk_level VARCHAR(10) NOT NULL,
    probability FLOAT NOT NULL,
    features JSON NOT NULL,
    model_version VARCHAR(50) NOT NULL
)
"""


def test_missing_columns_are_added_and_old_rows_survive(tmp_path):
    async def scenario() -> tuple[set[str], tuple]:
        database = Database(f"sqlite+aiosqlite:///{tmp_path / 'v1.db'}")
        async with database.engine.begin() as connection:
            await connection.execute(text(VERSION_1_TABLE))
            await connection.execute(
                text(
                    "INSERT INTO screenings (id, age, sex, input_mode, risk_level, probability, features, model_version) "
                    "VALUES ('0123456789abcdef0123456789abcdef', 21, 'male', 'audio', 'green', 0.0, '{}', 'es-synthetic-1.0.0')"
                )
            )

        await database.create_tables()
        await database.create_tables()  # correrla dos veces no debe fallar

        async with database.engine.connect() as connection:
            columns = await connection.run_sync(
                lambda sync: {column["name"] for column in inspect(sync).get_columns("screenings")}
            )
            old_row = (
                await connection.execute(
                    text("SELECT age, out_of_range_count, text_storage_consent, transcript FROM screenings")
                )
            ).one()
        await database.close()
        return columns, tuple(old_row)

    columns, old_row = asyncio.run(scenario())
    assert {"transcript", "text_storage_consent", "out_of_range_count", "label_group", "participant_ref"} <= columns
    assert old_row == (21, 0, 0, None)

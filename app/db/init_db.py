from __future__ import annotations

from sqlalchemy import select

from app.auth.jwt import get_password_hash
from app.config.settings import get_settings
from app.db.base import Base
from app.db.models import AdminUser
from app.db.session import async_session_factory, engine


async def create_tables() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def seed_default_admin() -> None:
    settings = get_settings()
    async with async_session_factory() as session:
        result = await session.execute(
            select(AdminUser).where(AdminUser.username == settings.admin_username)
        )
        existing = result.scalar_one_or_none()
        if existing:
            existing.hashed_password = get_password_hash(settings.admin_password)
            await session.commit()
        else:
            admin = AdminUser(
                username=settings.admin_username,
                hashed_password=get_password_hash(settings.admin_password),
                is_active=True,
            )
            session.add(admin)
            await session.commit()


async def init_db() -> None:
    await create_tables()
    await seed_default_admin()

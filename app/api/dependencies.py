"""Arma las piezas que necesita cada ruta (inyección de dependencias de FastAPI).

Las rutas piden lo que necesitan ("dame el servicio de análisis") y este
archivo decide cómo se construye. En los tests se reemplazan estas funciones
por versiones falsas sin tocar las rutas.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.screening_repository import ScreeningRepository
from app.adapters.speech_to_text import OpenAICompatibleSpeechToText, SpeechToText
from app.adapters.translator import NoTranslation, OpenAICompatibleTranslator, Translator
from app.auth.security import read_access_token
from app.config import Settings, get_settings
from app.db.models import AdminUser
from app.db.session import Database
from app.ml.risk_model import RiskModel, load_risk_model
from app.services.screening_service import ScreeningService

bearer_token = HTTPBearer(auto_error=False)


def get_database(request: Request) -> Database:
    return request.app.state.database


async def get_session(database: Database = Depends(get_database)) -> AsyncIterator[AsyncSession]:
    async for session in database.session():
        yield session


def get_risk_model(settings: Settings = Depends(get_settings)) -> RiskModel:
    return load_risk_model(settings.model_path)


def get_speech_to_text(settings: Settings = Depends(get_settings)) -> SpeechToText:
    return OpenAICompatibleSpeechToText(
        api_key=settings.speech_to_text_api_key,
        base_url=settings.speech_to_text_base_url,
        model=settings.speech_to_text_model,
        language=settings.speech_to_text_language,
        timeout_seconds=settings.speech_to_text_timeout_seconds,
    )


def get_translator(
    model: RiskModel = Depends(get_risk_model), settings: Settings = Depends(get_settings)
) -> Translator:
    """Solo se traduce si el modelo no habla el mismo idioma que la persona."""
    if model.language == settings.speech_to_text_language:
        return NoTranslation()
    return OpenAICompatibleTranslator(
        api_key=settings.translation_api_key,
        base_url=settings.translation_base_url,
        model=settings.translation_model,
    )


def get_screening_service(
    model: RiskModel = Depends(get_risk_model),
    speech_to_text: SpeechToText = Depends(get_speech_to_text),
    translator: Translator = Depends(get_translator),
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> ScreeningService:
    return ScreeningService(
        model=model,
        speech_to_text=speech_to_text,
        translator=translator,
        repository=ScreeningRepository(session),
        max_audio_bytes=int(settings.max_audio_megabytes * 1024 * 1024),
    )


def get_screening_repository(session: AsyncSession = Depends(get_session)) -> ScreeningRepository:
    return ScreeningRepository(session)


async def require_admin(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_token),
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> AdminUser:
    """Deja pasar solo a quien trae un token válido de un usuario activo."""
    not_allowed = HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Iniciá sesión para ver el panel.")
    if credentials is None:
        raise not_allowed

    username = read_access_token(credentials.credentials, settings.secret_key)
    if username is None:
        raise not_allowed

    admin = await session.scalar(select(AdminUser).where(AdminUser.username == username))
    if admin is None or not admin.is_active:
        raise not_allowed
    return admin

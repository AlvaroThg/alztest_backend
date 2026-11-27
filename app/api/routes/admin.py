"""Rutas del panel de administración (requieren iniciar sesión)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.screening_repository import ScreeningRepository
from app.api.dependencies import get_risk_model, get_screening_repository, get_session, require_admin
from app.api.schemas import (
    DailyCountResponse,
    FeatureWeightResponse,
    LoginRequest,
    ModelInfoResponse,
    ScreeningPage,
    ScreeningRow,
    SummaryResponse,
    TokenResponse,
)
from app.auth.security import create_access_token, password_matches
from app.config import Settings, get_settings
from app.db.models import AdminUser
from app.ml.features import FEATURES
from app.ml.risk_model import RiskModel

auth_router = APIRouter(prefix="/auth", tags=["acceso"])
admin_router = APIRouter(prefix="/admin", tags=["panel"], dependencies=[Depends(require_admin)])


@auth_router.post("/login", response_model=TokenResponse)
async def login(
    credentials: LoginRequest,
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    admin = await session.scalar(select(AdminUser).where(AdminUser.username == credentials.username))
    if admin is None or not admin.is_active or not password_matches(credentials.password, admin.hashed_password):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Usuario o contraseña incorrectos.")
    token = create_access_token(admin.username, settings.secret_key, settings.access_token_expire_minutes)
    return TokenResponse(access_token=token)


@admin_router.get("/summary", response_model=SummaryResponse)
async def summary(repository: ScreeningRepository = Depends(get_screening_repository)) -> SummaryResponse:
    result = await repository.summarize()
    return SummaryResponse(
        total=result.total,
        by_risk_level=result.by_risk_level,
        by_input_mode=result.by_input_mode,
        last_30_days=[DailyCountResponse(day=item.day, count=item.count) for item in result.last_30_days],
    )


@admin_router.get("/screenings", response_model=ScreeningPage)
async def list_screenings(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    repository: ScreeningRepository = Depends(get_screening_repository),
) -> ScreeningPage:
    screenings, total = await repository.list_recent(skip, limit)
    return ScreeningPage(
        total=total,
        skip=skip,
        limit=limit,
        items=[
            ScreeningRow(
                id=str(item.id),
                created_at=item.created_at,
                age=item.age,
                sex=item.sex,
                input_mode=item.input_mode,
                risk_level=item.risk_level,
                probability=round(item.probability, 4),
                model_version=item.model_version,
            )
            for item in screenings
        ],
    )


@admin_router.get("/model", response_model=ModelInfoResponse)
async def model_info(model: RiskModel = Depends(get_risk_model)) -> ModelInfoResponse:
    labels = {feature.name: feature.label for feature in FEATURES}
    return ModelInfoResponse(
        version=model.version,
        language=model.language,
        algorithm=model.metadata.get("algorithm"),
        trained_at=model.metadata.get("trained_at"),
        thresholds={"amber_from": model.thresholds.amber_from, "red_from": model.thresholds.red_from},
        metrics=model.metadata.get("metrics", {}),
        dataset=model.metadata.get("dataset", {}),
        warning=model.metadata.get("warning"),
        features=[
            FeatureWeightResponse(name=item.name, label=labels[item.name], weight=item.weight)
            for item in model.feature_weights
        ],
    )

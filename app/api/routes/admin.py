"""Rutas del panel de administración (requieren iniciar sesión)."""

from __future__ import annotations

import csv
import io
import uuid
from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.screening_repository import ScreeningRepository
from app.api.dependencies import get_risk_model, get_screening_repository, get_session, require_admin
from app.api.schemas import (
    DailyCountResponse,
    FeatureWeightResponse,
    LabelRequest,
    LoginRequest,
    ModelInfoResponse,
    ScreeningDetail,
    ScreeningPage,
    ScreeningRow,
    SummaryResponse,
    TokenResponse,
)
from app.auth.security import create_access_token, password_matches
from app.config import Settings, get_settings
from app.db.models import AdminUser, Screening
from app.ml.dataset_contract import COLUMNS, label_for_group
from app.ml.features import FEATURES
from app.ml.risk_model import RiskModel

auth_router = APIRouter(prefix="/auth", tags=["acceso"])
admin_router = APIRouter(prefix="/admin", tags=["panel"], dependencies=[Depends(require_admin)])

LIVE_SOURCE = "alztest-live"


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
        with_out_of_range=result.with_out_of_range,
        with_transcript=result.with_transcript,
        labeled=result.labeled,
    )


@admin_router.get("/screenings", response_model=ScreeningPage)
async def list_screenings(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    repository: ScreeningRepository = Depends(get_screening_repository),
) -> ScreeningPage:
    screenings, total = await repository.list_recent(skip, limit)
    return ScreeningPage(total=total, skip=skip, limit=limit, items=[to_row(item) for item in screenings])


@admin_router.get("/screenings/{screening_id}", response_model=ScreeningDetail)
async def get_screening(
    screening_id: str, repository: ScreeningRepository = Depends(get_screening_repository)
) -> ScreeningDetail:
    return to_detail(await find_screening(screening_id, repository))


@admin_router.put("/screenings/{screening_id}/label", response_model=ScreeningDetail)
async def label_screening(
    screening_id: str,
    request: LabelRequest,
    repository: ScreeningRepository = Depends(get_screening_repository),
) -> ScreeningDetail:
    """Marca la prueba como control, deterioro o simulado, para usarla al entrenar."""
    screening = await find_screening(screening_id, repository)
    participant_ref = (request.participant_ref or "").strip() or None
    updated = await repository.set_label(screening, request.label_group, participant_ref)
    return to_detail(updated)


@admin_router.delete("/screenings/{screening_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_screening(
    screening_id: str, repository: ScreeningRepository = Depends(get_screening_repository)
) -> Response:
    """Borra una prueba (por ejemplo, una de prueba técnica que no debe contar)."""
    await repository.delete(await find_screening(screening_id, repository))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@admin_router.get("/export/dataset.csv")
async def export_dataset(repository: ScreeningRepository = Depends(get_screening_repository)) -> Response:
    """Las pruebas con texto y etiqueta, en el formato de app/ml/dataset_contract.py.

    Se entrena con: python -m training.train_model --dataset data/alztest_synthetic_es_v2.csv
    --dataset data/alztest_live.csv
    """
    screenings = await repository.list_training_ready()
    sessions_seen: dict[str, int] = defaultdict(int)

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(COLUMNS))
    writer.writeheader()
    for item in screenings:
        participant_id = item.participant_ref or f"live-{item.id}"
        sessions_seen[participant_id] += 1
        writer.writerow(
            {
                "sample_id": str(item.id),
                "participant_id": participant_id,
                "session": sessions_seen[participant_id],
                "age": item.age,
                "sex": item.sex,
                "group": item.label_group,
                "label": label_for_group(item.label_group),
                "language": "es",
                "transcript": item.transcript,
                "source": LIVE_SOURCE,
                "channel": "asr" if item.input_mode == "audio" else "typed",
            }
        )
    return Response(
        content=buffer.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="alztest_live.csv"'},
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


async def find_screening(screening_id: str, repository: ScreeningRepository) -> Screening:
    try:
        parsed_id = uuid.UUID(screening_id)
    except ValueError:
        parsed_id = None
    screening = await repository.get(parsed_id) if parsed_id else None
    if screening is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="No existe esa prueba.")
    return screening


def to_row(item: Screening) -> ScreeningRow:
    return ScreeningRow(
        id=str(item.id),
        created_at=item.created_at,
        age=item.age,
        sex=item.sex,
        input_mode=item.input_mode,
        risk_level=item.risk_level,
        probability=round(item.probability, 4),
        model_version=item.model_version,
        out_of_range_count=item.out_of_range_count or 0,
        has_transcript=item.transcript is not None,
        label_group=item.label_group,
        participant_ref=item.participant_ref,
    )


def to_detail(item: Screening) -> ScreeningDetail:
    return ScreeningDetail(
        **to_row(item).model_dump(),
        transcript=item.transcript,
        features={name: round(value, 4) for name, value in (item.features or {}).items()},
        out_of_range_signals=list(item.out_of_range_signals or []),
    )

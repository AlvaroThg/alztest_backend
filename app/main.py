from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.admin import router as admin_router
from app.auth.dependencies import get_current_admin
from app.auth.jwt import create_access_token, verify_password
from app.auth.schemas import AdminLogin, Token
from app.db.init_db import init_db
from app.db.models import AdminUser
from app.db.session import get_db
from app.models.model_loader import get_model_status
from app.schemas.prediction import (
    PatientInput,
    PipelineRequest,
    PipelineResponse,
    PredictionResponse,
    TranscribeRequest,
    TranscribeResponse,
)
from app.services.diagnosis_service import predict_diagnosis
from app.services.pipeline_service import run_full_pipeline
from app.services.transcription_service import transcribe_audio


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_db()
    yield


app = FastAPI(title="DetectAI API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/model/status")
async def model_status() -> dict[str, str | bool]:
    return get_model_status()


@app.post("/predict", response_model=PredictionResponse)
async def predict(patient: PatientInput) -> PredictionResponse:
    return await predict_diagnosis(patient)


@app.post("/auth/login", response_model=Token)
async def login(payload: AdminLogin, db: AsyncSession = Depends(get_db)) -> Token:
    result = await db.execute(
        select(AdminUser).where(AdminUser.username == payload.username)
    )
    user = result.scalar_one_or_none()

    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    access_token = create_access_token(data={"sub": user.username})
    return Token(access_token=access_token)


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(payload: TranscribeRequest) -> TranscribeResponse:
    text_en = await transcribe_audio(payload.audio_base64, payload.audio_format)
    return TranscribeResponse(text_en=text_en)


@app.post("/pipeline", response_model=PipelineResponse)
async def pipeline(payload: PipelineRequest) -> PipelineResponse:
    return await run_full_pipeline(
        audio_base64=payload.audio_base64,
        audio_format=payload.audio_format,
        edad=payload.edad,
        genero_fem=payload.genero_fem,
    )


@app.get("/auth/me")
async def auth_me(admin: AdminUser = Depends(get_current_admin)):
    return {
        "id": str(admin.id),
        "username": admin.username,
        "is_active": admin.is_active,
        "created_at": str(admin.created_at),
    }


app.include_router(admin_router)

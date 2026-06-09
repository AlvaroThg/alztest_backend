from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager

_root = logging.getLogger()
_root.setLevel(logging.INFO)
if not _root.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    _root.addHandler(_h)

import httpx
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.admin import router as admin_router
from app.auth.dependencies import get_current_admin
from app.auth.jwt import create_access_token, verify_password
from app.auth.schemas import AdminLogin, Token
from app.db.init_db import init_db
from app.db.models import AdminUser
from app.db.session import get_db
from app.models.model_loader import get_model_status, get_text_model_status
from app.schemas.prediction import (
    DetectAITextRequest,
    DetectAITextResponse,
    PatientInput,
    PipelineRequest,
    PipelineResponse,
    PipelineTextRequest,
    PredictionResponse,
    TranscribeRequest,
    TranscribeResponse,
)
from app.services.ai_text_detection_service import detect_ai_text as detect_ai_text_service
from app.services.diagnosis_service import predict_diagnosis
from app.services.pipeline_service import run_full_pipeline, run_text_pipeline
from app.services.transcription_service import transcribe_audio

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_db()
    yield


app = FastAPI(title="DetectAI API", version="0.1.0", lifespan=lifespan)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, str | bool]:
    model_status = get_model_status()
    model_loaded = False
    
    if model_status["exists"]:
        try:
            from app.models.model_loader import load_model
            bundle = load_model()
            model_loaded = bundle is not None and "modelo" in bundle
        except Exception:
            model_loaded = False
    
    text_model_status = get_text_model_status()
    text_model_loaded = False
    
    if text_model_status["exists"]:
        try:
            from app.models.model_loader import load_text_model
            bundle = load_text_model()
            text_model_loaded = bundle is not None and "modelo_texto" in bundle
        except Exception:
            text_model_loaded = False
    
    return {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "model_exists": model_status["exists"],
        "model_file": model_status["filename"],
        "text_model_loaded": text_model_loaded,
        "text_model_exists": text_model_status["exists"],
        "text_model_file": text_model_status["filename"],
    }


@app.get("/model/status")
async def model_status() -> dict[str, str | bool | float | dict | None]:
    status = get_model_status()
    
    if status["exists"]:
        try:
            from app.models.model_loader import load_model
            bundle = load_model()
            status["loaded"] = True
            status["model_name"] = bundle.get("nombre_modelo", "unknown")
            status["cv_auc"] = bundle.get("cv_auc")
            status["features"] = bundle.get("features", [])
        except Exception as e:
            status["loaded"] = False
            status["error"] = str(e)
    else:
        status["loaded"] = False
    
    text_status = get_text_model_status()
    text_info: dict[str, str | bool | float | None] = {}
    
    if text_status["exists"]:
        try:
            from app.models.model_loader import load_text_model
            bundle = load_text_model()
            text_info["loaded"] = True
            text_info["model_name"] = bundle.get("nombre_modelo", "unknown")
            text_info["cv_auc"] = bundle.get("cv_auc")
        except Exception as e:
            text_info["loaded"] = False
            text_info["error"] = str(e)
    else:
        text_info["loaded"] = False
    
    text_info["configured_path"] = text_status["configured_path"]
    text_info["exists"] = text_status["exists"]
    text_info["filename"] = text_status["filename"]
    status["text_model"] = text_info
    
    return status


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
    try:
        text_en = await transcribe_audio(payload.audio_base64, payload.audio_format)
        return TranscribeResponse(text_en=text_en)
    except httpx.HTTPStatusError as e:
        logger.error(f"Error de transcripción: {e.response.status_code} - {e.response.text}")
        raise HTTPException(
            status_code=400,
            detail=f"Error al transcribir audio: {e.response.text}",
        )
    except Exception as e:
        logger.error(f"Error inesperado en transcripción: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error interno al transcribir: {str(e)}",
        )


@app.post("/pipeline", response_model=PipelineResponse)
async def pipeline(payload: PipelineRequest) -> PipelineResponse:
    try:
        return await run_full_pipeline(
            audio_base64=payload.audio_base64,
            audio_format=payload.audio_format,
            edad=payload.edad,
            genero_fem=payload.genero_fem,
        )
    except httpx.HTTPStatusError as e:
        logger.error(f"Error de transcripción en pipeline: {e.response.status_code} - {e.response.text}")
        raise HTTPException(
            status_code=400,
            detail=f"Error al transcribir audio: {e.response.text}",
        )
    except Exception as e:
        logger.error(f"Error inesperado en pipeline: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error interno: {str(e)}",
        )


@app.post("/pipeline/text", response_model=PipelineResponse)
async def pipeline_text(payload: PipelineTextRequest) -> PipelineResponse:
    try:
        return await run_text_pipeline(
            text_es=payload.text_es,
            edad=payload.edad,
            genero_fem=payload.genero_fem,
        )
    except Exception as e:
        logger.error(f"Error en pipeline de texto: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error interno: {str(e)}",
        )


@app.post("/detect-ai-text", response_model=DetectAITextResponse)
async def detect_ai_text(payload: DetectAITextRequest) -> DetectAITextResponse:
    try:
        return await detect_ai_text_service(payload.text)
    except Exception as e:
        logger.error(f"Error en deteccion de texto IA: {e}")
        raise HTTPException(status_code=500, detail=f"Error interno: {str(e)}")


@app.get("/auth/me")
async def auth_me(admin: AdminUser = Depends(get_current_admin)):
    return {
        "id": str(admin.id),
        "username": admin.username,
        "is_active": admin.is_active,
        "created_at": str(admin.created_at),
    }


app.include_router(admin_router)

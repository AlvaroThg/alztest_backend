"""Punto de entrada de la API de alztest.

Acá solo se arma la aplicación: configuración, base de datos, rutas y
manejo de errores. La lógica vive en app/services, app/ml y app/domain.

Mapa de carpetas:
    app/api/        rutas HTTP y contratos (lo único que sabe de HTTP)
    app/services/   casos de uso (qué pasa cuando alguien hace la prueba)
    app/domain/     reglas puras del negocio (el semáforo)
    app/ml/         señales del lenguaje y modelo
    app/adapters/   conexiones con el exterior (voz a texto, traducción, base de datos)
    app/db/         tablas y conexión
    app/auth/       contraseñas y tokens
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes.admin import admin_router, auth_router
from app.api.routes.health import router as health_router
from app.api.routes.screenings import router as screenings_router
from app.config import get_settings
from app.db.session import Database
from app.ml.risk_model import load_risk_model
from app.services.errors import ScreeningError

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
logger = logging.getLogger("alztest")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    # Cargar el modelo al arrancar: si está roto, mejor enterarse ahora.
    model = load_risk_model(settings.model_path)
    logger.info("Modelo %s cargado (idioma: %s).", model.version, model.language)
    if not settings.speech_to_text_api_key:
        logger.warning("SPEECH_TO_TEXT_API_KEY está vacía: solo funcionará la prueba escrita.")

    database = Database(settings.database_url)
    await database.create_tables()
    await database.ensure_admin(settings.admin_username, settings.admin_password)
    app.state.database = database

    yield

    await database.close()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="alztest API",
        version="2.0.0",
        description="Cribado temprano por el lenguaje. No es un diagnóstico.",
        lifespan=lifespan,
    )

    if settings.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.allowed_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type"],
        )

    @app.exception_handler(ScreeningError)
    async def explain_screening_error(_request: Request, error: ScreeningError) -> JSONResponse:
        return JSONResponse(status_code=error.status_code, content={"detail": error.message})

    app.include_router(health_router)
    app.include_router(screenings_router)
    app.include_router(auth_router)
    app.include_router(admin_router)
    return app


app = create_app()

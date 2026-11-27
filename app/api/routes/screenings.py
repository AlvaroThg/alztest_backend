"""Rutas públicas: hacer la prueba por voz o por texto."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.dependencies import get_screening_service
from app.api.schemas import (
    AudioScreeningRequest,
    ErrorResponse,
    ScreeningResponse,
    SignalGroupResponse,
    TextScreeningRequest,
)
from app.services.screening_service import Person, ScreeningResult, ScreeningService

router = APIRouter(prefix="/screenings", tags=["prueba"])

ERROR_RESPONSES = {code: {"model": ErrorResponse} for code in (400, 422, 502, 503)}


@router.post("/audio", response_model=ScreeningResponse, responses=ERROR_RESPONSES)
async def screen_audio(
    request: AudioScreeningRequest,
    service: ScreeningService = Depends(get_screening_service),
) -> ScreeningResponse:
    result = await service.screen_audio(
        audio_base64=request.audio_base64,
        audio_format=request.audio_format.lower(),
        person=Person(request.age, request.sex, request.allow_text_storage),
    )
    return to_response(result)


@router.post("/text", response_model=ScreeningResponse, responses=ERROR_RESPONSES)
async def screen_text(
    request: TextScreeningRequest,
    service: ScreeningService = Depends(get_screening_service),
) -> ScreeningResponse:
    result = await service.screen_text(request.text, Person(request.age, request.sex, request.allow_text_storage))
    return to_response(result)


def to_response(result: ScreeningResult) -> ScreeningResponse:
    return ScreeningResponse(
        screening_id=result.screening_id,
        risk_level=result.risk_level.value,
        probability=round(result.probability, 4),
        signal_groups=[
            SignalGroupResponse(
                key=group.key,
                label=group.label,
                description=group.description,
                needs_attention=group.needs_attention,
            )
            for group in result.signal_groups
        ],
        features={name: round(value, 4) for name, value in result.features.items()},
        word_count=result.word_count,
        model_version=result.model_version,
        model_is_demo=result.model_is_demo,
    )

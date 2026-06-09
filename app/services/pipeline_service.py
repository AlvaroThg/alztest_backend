from __future__ import annotations

import logging

from app.schemas.prediction import (
    ExtractedFeatures,
    PatientInput,
    PipelineResponse,
)
from app.services.ai_text_detection_service import detect_ai_text
from app.services.diagnosis_service import predict_diagnosis
from app.services.feature_extractor import (
    extract_densidad_semantica,
    extract_mlu,
    extract_pausas,
    extract_ttr,
)
from app.services.transcription_service import transcribe_audio

logger = logging.getLogger(__name__)


async def run_full_pipeline(
    audio_base64: str,
    audio_format: str,
    edad: int,
    genero_fem: int,
) -> PipelineResponse:
    text_en = await transcribe_audio(audio_base64, audio_format)

    ttr = extract_ttr(text_en)
    mlu = extract_mlu(text_en)
    pausas = extract_pausas(text_en)
    densidad_semantica = extract_densidad_semantica(text_en)

    patient = PatientInput(
        edad=edad,
        genero_fem=genero_fem,
        ttr=ttr,
        mlu=mlu,
        pausas=pausas,
        densidad_semantica=densidad_semantica,
    )

    prediction_result = await predict_diagnosis(patient)

    try:
        ai_text_result = await detect_ai_text(text_en)
        ai_text_probability = ai_text_result.probability
        ai_text_is_generated = ai_text_result.is_ai_generated
        ai_text_label = ai_text_result.label
    except Exception:
        logger.exception("AI text detection failed")
        ai_text_probability = None
        ai_text_is_generated = None
        ai_text_label = None

    return PipelineResponse(
        text_en=text_en,
        features=ExtractedFeatures(
            ttr=ttr,
            mlu=mlu,
            pausas=pausas,
            densidad_semantica=densidad_semantica,
        ),
        prediction=prediction_result.prediction,
        result=prediction_result.result,
        probability=prediction_result.probability,
        ai_text_probability=ai_text_probability,
        ai_text_is_generated=ai_text_is_generated,
        ai_text_label=ai_text_label,
    )


async def run_text_pipeline(
    text_es: str,
    edad: int,
    genero_fem: int,
) -> PipelineResponse:
    logger.info(f"Procesando texto directo: {text_es[:50]}...")
    
    ttr = extract_ttr(text_es)
    mlu = extract_mlu(text_es)
    pausas = extract_pausas(text_es)
    densidad_semantica = extract_densidad_semantica(text_es)

    patient = PatientInput(
        edad=edad,
        genero_fem=genero_fem,
        ttr=ttr,
        mlu=mlu,
        pausas=pausas,
        densidad_semantica=densidad_semantica,
    )

    prediction_result = await predict_diagnosis(patient)

    try:
        ai_text_result = await detect_ai_text(text_es)
        ai_text_probability = ai_text_result.probability
        ai_text_is_generated = ai_text_result.is_ai_generated
        ai_text_label = ai_text_result.label
    except Exception:
        logger.exception("AI text detection failed")
        ai_text_probability = None
        ai_text_is_generated = None
        ai_text_label = None

    return PipelineResponse(
        text_en=text_es,
        features=ExtractedFeatures(
            ttr=ttr,
            mlu=mlu,
            pausas=pausas,
            densidad_semantica=densidad_semantica,
        ),
        prediction=prediction_result.prediction,
        result=prediction_result.result,
        probability=prediction_result.probability,
        ai_text_probability=ai_text_probability,
        ai_text_is_generated=ai_text_is_generated,
        ai_text_label=ai_text_label,
    )

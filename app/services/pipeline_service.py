from __future__ import annotations

from app.schemas.prediction import (
    ExtractedFeatures,
    PatientInput,
    PipelineResponse,
)
from app.services.diagnosis_service import predict_diagnosis
from app.services.feature_extractor import (
    extract_densidad_semantica,
    extract_mlu,
    extract_pausas,
    extract_ttr,
)
from app.services.transcription_service import transcribe_audio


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
    )

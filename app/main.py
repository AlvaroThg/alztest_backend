from fastapi import FastAPI

from app.models.model_loader import get_emotion_model_status, get_model_status
from app.schemas.prediction import (
    EmotionInput,
    EmotionPredictionResponse,
    PatientInput,
    PredictionResponse,
)
from app.services.diagnosis_service import predict_diagnosis
from app.services.emotion_service import predict_emotion

app = FastAPI(title="CogniScan API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/model/status")
def model_status() -> dict[str, str | bool]:
    return get_model_status()


@app.get("/model/status/emotion")
def emotion_model_status() -> dict[str, str | bool]:
    return get_emotion_model_status()


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientInput) -> PredictionResponse:
    return predict_diagnosis(patient)


@app.post("/predict/emotion", response_model=EmotionPredictionResponse)
def predict_text_emotion(payload: EmotionInput) -> EmotionPredictionResponse:
    return predict_emotion(payload)

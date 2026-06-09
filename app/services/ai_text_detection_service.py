from __future__ import annotations

from app.models.model_loader import load_encoder, load_text_model
from app.schemas.prediction import DetectAITextResponse


async def detect_ai_text(text: str) -> DetectAITextResponse:
    bundle = load_text_model()
    model = bundle["modelo_texto"]
    model_name = bundle["nombre_modelo"]
    cv_auc = bundle["cv_auc"]

    encoder = load_encoder()
    embeddings = encoder.encode([text])
    proba = model.predict_proba(embeddings)[0]
    probability = float(proba[1])
    prediction = 1 if probability >= 0.5 else 0
    label = "Texto generado por IA" if prediction == 1 else "Texto humano"

    return DetectAITextResponse(
        is_ai_generated=bool(prediction),
        probability=probability,
        label=label,
        model_name=str(model_name),
        cv_auc=float(cv_auc),
    )

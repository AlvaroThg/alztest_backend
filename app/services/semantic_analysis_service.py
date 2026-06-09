from __future__ import annotations

from app.models.model_loader import load_encoder, load_semantic_model
from app.schemas.prediction import SemanticResponse


async def analyze_semantic(text: str) -> SemanticResponse:
    bundle = load_semantic_model()
    model = bundle["modelo_texto"]
    model_name = bundle["nombre_modelo"]
    cv_auc = bundle["cv_auc"]

    encoder = load_encoder()
    embeddings = encoder.encode([text])
    proba = model.predict_proba(embeddings)[0]
    probability = float(proba[1])
    prediction = 1 if probability >= 0.5 else 0
    label = "Riesgo de Deterioro (Analisis Semantico)" if prediction == 1 else "Sin Riesgo (Analisis Semantico)"

    return SemanticResponse(
        semantic_risk=bool(prediction),
        probability=probability,
        semantic_label=label,
        model_name=str(model_name),
        cv_auc=float(cv_auc),
    )

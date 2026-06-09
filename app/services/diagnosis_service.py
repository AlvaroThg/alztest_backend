from __future__ import annotations

import pandas as pd

from app.models.model_loader import load_model
from app.schemas.prediction import PatientInput, PredictionResponse


async def predict_diagnosis(patient: PatientInput) -> PredictionResponse:
    bundle = load_model()
    model = bundle["modelo"]
    scaler = bundle["scaler"]
    features = bundle["features"]

    patient_frame = pd.DataFrame([patient.model_dump()])
    patient_frame = patient_frame[features]

    scaled = scaler.transform(patient_frame.values)
    prediction = int(model.predict(scaled)[0])
    probability = float(model.predict_proba(scaled)[0][1])
    result = "Riesgo de Deterioro Cognitivo" if prediction == 1 else "Saludable"

    try:
        from app.db.models import Prediction as PredictionModel
        from app.db.session import async_session_factory

        async with async_session_factory() as session:
            db_record = PredictionModel(
                **patient.model_dump(),
                prediction=prediction,
                result=result,
                probability=probability,
            )
            session.add(db_record)
            await session.commit()
    except Exception:
        pass

    return PredictionResponse(
        prediction=prediction,
        result=result,
        probability=probability,
    )

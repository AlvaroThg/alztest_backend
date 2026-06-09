import pandas as pd

from app.models.model_loader import load_model
from app.schemas.prediction import PatientInput, PredictionResponse


def predict_diagnosis(patient: PatientInput) -> PredictionResponse:
    model = load_model()
    patient_frame = pd.DataFrame([patient.model_dump()])

    prediction = int(model.predict(patient_frame)[0])
    probability = float(model.predict_proba(patient_frame)[0][1])
    result = "Positivo (Alzheimer)" if prediction == 1 else "Negativo (Sano)"

    return PredictionResponse(
        prediction=prediction,
        result=result,
        probability=probability,
    )

from __future__ import annotations

from app.schemas.prediction import PatientInput
from app.services.diagnosis_service import predict_diagnosis


nuevo_paciente_data = {
    "edad": 72,
    "genero_fem": 1,
    "ttr": 0.45,
    "mlu": 4.2,
    "pausas": 8,
    "densidad_semantica": 0.35,
}


async def main() -> None:
    patient = PatientInput(**nuevo_paciente_data)
    prediction = await predict_diagnosis(patient)

    print(f"Resultado del Diagnostico: {prediction.result}")
    print(f"Probabilidad de Dementia: {prediction.probability:.2%}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())

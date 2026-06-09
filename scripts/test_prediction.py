from app.schemas.prediction import PatientInput
from app.services.diagnosis_service import predict_diagnosis


nuevo_paciente_data = {
    "Age": 75,
    "Gender": 1,
    "Ethnicity": 0,
    "EducationLevel": 2,
    "BMI": 25.5,
    "Smoking": 0,
    "AlcoholConsumption": 5.0,
    "PhysicalActivity": 7.2,
    "DietQuality": 6.0,
    "SleepQuality": 8.0,
    "FamilyHistoryAlzheimers": 1,
    "CardiovascularDisease": 0,
    "Diabetes": 0,
    "Depression": 0,
    "HeadInjury": 0,
    "Hypertension": 1,
    "SystolicBP": 130,
    "DiastolicBP": 85,
    "CholesterolTotal": 200.0,
    "CholesterolLDL": 110.0,
    "CholesterolHDL": 50.0,
    "CholesterolTriglycerides": 150.0,
    "MMSE": 22.0,
    "FunctionalAssessment": 4.5,
    "MemoryComplaints": 1,
    "BehavioralProblems": 0,
    "ADL": 6.0,
    "Confusion": 0,
    "Disorientation": 0,
    "PersonalityChanges": 0,
    "DifficultyCompletingTasks": 1,
    "Forgetfulness": 1,
}


def main() -> None:
    patient = PatientInput(**nuevo_paciente_data)
    prediction = predict_diagnosis(patient)

    print(f"Resultado del Diagnostico: {prediction.result}")
    print(f"Probabilidad de Alzheimer: {prediction.probability:.2%}")


if __name__ == "__main__":
    main()

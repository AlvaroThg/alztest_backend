from pydantic import BaseModel, Field


class PatientInput(BaseModel):
    Age: int
    Gender: int
    Ethnicity: int
    EducationLevel: int
    BMI: float
    Smoking: int
    AlcoholConsumption: float
    PhysicalActivity: float
    DietQuality: float
    SleepQuality: float
    FamilyHistoryAlzheimers: int
    CardiovascularDisease: int
    Diabetes: int
    Depression: int
    HeadInjury: int
    Hypertension: int
    SystolicBP: int
    DiastolicBP: int
    CholesterolTotal: float
    CholesterolLDL: float
    CholesterolHDL: float
    CholesterolTriglycerides: float
    MMSE: float
    FunctionalAssessment: float
    MemoryComplaints: int
    BehavioralProblems: int
    ADL: float
    Confusion: int
    Disorientation: int
    PersonalityChanges: int
    DifficultyCompletingTasks: int
    Forgetfulness: int


class PredictionResponse(BaseModel):
    prediction: int = Field(description="1 si el diagnostico es positivo, 0 si es negativo")
    result: str
    probability: float = Field(description="Probabilidad de Alzheimer entre 0 y 1")


class EmotionInput(BaseModel):
    text: str = Field(min_length=1, description="Texto en español para clasificar")


class EmotionPredictionResponse(BaseModel):
    texto: str
    emocion_predicha: str
    probabilidades: list[tuple[str, float]]
    traduccion_en: str | None = None
    emociones_detectadas: list[tuple[str, float]] | None = None
    top_5: list[tuple[str, float]] | None = None

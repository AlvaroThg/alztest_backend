from __future__ import annotations

from pydantic import BaseModel, Field


class PatientInput(BaseModel):
    edad: int = Field(ge=0, le=120)
    genero_fem: int = Field(ge=0, le=1, description="0=masculino, 1=femenino")
    ttr: float = Field(ge=0, le=1, description="Type-Token Ratio")
    mlu: float = Field(ge=0, description="Mean Length of Utterance")
    pausas: int = Field(ge=0)
    densidad_semantica: float = Field(ge=0, le=1)


class PredictionResponse(BaseModel):
    prediction: int = Field(description="1=Dementia, 0=Control")
    result: str
    probability: float = Field(description="Probability of dementia between 0 and 1")


class TranscribeRequest(BaseModel):
    audio_base64: str = Field(min_length=1, description="Base64 encoded audio file")
    audio_format: str = Field(default="wav", description="Audio format: wav, mp3, m4a, etc.")


class TranscribeResponse(BaseModel):
    text_en: str = Field(description="English transcription of the audio")
    original_language: str = Field(default="es", description="Original language of the audio")


class PipelineRequest(BaseModel):
    audio_base64: str = Field(min_length=1, description="Base64 encoded audio in Spanish")
    audio_format: str = Field(default="wav", description="Audio format")
    edad: int = Field(ge=0, le=120)
    genero_fem: int = Field(ge=0, le=1)


class PipelineTextRequest(BaseModel):
    text_es: str = Field(min_length=1, description="Text in Spanish to analyze")
    edad: int = Field(ge=0, le=120)
    genero_fem: int = Field(ge=0, le=1)


class ExtractedFeatures(BaseModel):
    ttr: float
    mlu: float
    pausas: int
    densidad_semantica: float


class PipelineResponse(BaseModel):
    text_en: str = Field(description="English transcription")
    features: ExtractedFeatures
    prediction: int
    result: str
    probability: float
    ai_text_probability: float | None = Field(default=None, description="Probability of text being AI-generated (0-1)")
    ai_text_is_generated: bool | None = Field(default=None, description="True if text is likely AI-generated")
    ai_text_label: str | None = Field(default=None, description="Human-readable label for AI detection")


class DetectAITextRequest(BaseModel):
    text: str = Field(min_length=1, description="Text to analyze for AI-generated content")


class DetectAITextResponse(BaseModel):
    is_ai_generated: bool = Field(description="True if text is likely AI-generated")
    probability: float = Field(description="Probability of being AI-generated text (0-1)")
    label: str = Field(description="Human-readable label: 'Texto generado por IA' or 'Texto humano'")
    model_name: str = Field(description="Name of the model used")
    cv_auc: float = Field(description="Cross-validation AUC of the model")

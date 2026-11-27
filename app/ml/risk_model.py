"""Carga el modelo entrenado y calcula el resultado de una persona.

El modelo es una regresión logística guardada como JSON (no como .pkl). Se
puede abrir con cualquier editor y ver cada número. Calcular el resultado es
una cuenta que se puede hacer con lápiz y papel:

    1. Para cada señal:  valor_estandarizado = (valor - promedio) / desvío
    2. puntaje = intercepto + suma(peso_de_la_señal * valor_estandarizado)
    3. probabilidad = 1 / (1 + e^(-puntaje))

Por qué JSON y no pickle:
* Abrir un .pkl ejecuta código: un archivo modificado puede tomar el servidor.
* Un .pkl solo funciona con la misma versión de scikit-learn que lo creó.
* El JSON se entiende, se revisa en un pull request y no necesita
  scikit-learn en el servidor.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.domain.risk import RiskThresholds
from app.ml.features import FEATURE_NAMES

SUPPORTED_FORMAT_VERSION = 1


@dataclass(frozen=True)
class FeatureWeight:
    """Lo que el modelo aprendió sobre una señal."""

    name: str
    mean: float
    standard_deviation: float
    weight: float

    def standardize(self, value: float) -> float:
        """Cuántos desvíos está el valor por encima (+) o por debajo (-) del promedio."""
        return (value - self.mean) / self.standard_deviation


@dataclass(frozen=True)
class SignalContribution:
    """Cuánto empujó una señal el resultado hacia arriba (+) o hacia abajo (-)."""

    name: str
    value: float
    contribution: float


@dataclass(frozen=True)
class RiskEstimate:
    """El resultado del modelo para una descripción."""

    probability: float
    contributions: tuple[SignalContribution, ...]


@dataclass(frozen=True)
class RiskModel:
    """Una regresión logística lista para usar."""

    version: str
    language: str
    intercept: float
    feature_weights: tuple[FeatureWeight, ...]
    thresholds: RiskThresholds
    metadata: dict[str, Any]

    def estimate(self, features: dict[str, float]) -> RiskEstimate:
        """Calcula la probabilidad y cuánto aportó cada señal."""
        contributions = []
        for feature in self.feature_weights:
            value = features[feature.name]
            contribution = feature.weight * feature.standardize(value)
            contributions.append(SignalContribution(feature.name, value, contribution))

        score = self.intercept + sum(item.contribution for item in contributions)
        return RiskEstimate(probability=sigmoid(score), contributions=tuple(contributions))


def sigmoid(score: float) -> float:
    """Convierte un puntaje cualquiera en una probabilidad entre 0 y 1."""
    return 1.0 / (1.0 + math.exp(-score))


def parse_model(document: dict[str, Any]) -> RiskModel:
    """Valida el JSON del modelo y lo convierte en un RiskModel."""
    format_version = document.get("format_version")
    if format_version != SUPPORTED_FORMAT_VERSION:
        raise ValueError(
            f"El archivo del modelo usa format_version={format_version!r}; "
            f"esta API entiende la versión {SUPPORTED_FORMAT_VERSION}."
        )

    feature_weights = tuple(
        FeatureWeight(
            name=item["name"],
            mean=float(item["mean"]),
            standard_deviation=float(item["standard_deviation"]),
            weight=float(item["weight"]),
        )
        for item in document["features"]
    )

    model_feature_names = tuple(feature.name for feature in feature_weights)
    if model_feature_names != FEATURE_NAMES:
        raise ValueError(
            "Las señales del modelo no coinciden con las que calcula app/ml/features.py. "
            f"Modelo: {model_feature_names}. Código: {FEATURE_NAMES}. "
            "Volvé a entrenar con training/train_model.py."
        )

    return RiskModel(
        version=document["model_version"],
        language=document["language"],
        intercept=float(document["intercept"]),
        feature_weights=feature_weights,
        thresholds=RiskThresholds(
            amber_from=float(document["thresholds"]["amber_from"]),
            red_from=float(document["thresholds"]["red_from"]),
        ),
        metadata={
            key: document[key]
            for key in ("trained_at", "algorithm", "dataset", "metrics", "warning")
            if key in document
        },
    )


@lru_cache(maxsize=4)
def load_risk_model(model_path: str) -> RiskModel:
    """Lee el modelo desde disco una sola vez y lo deja en memoria."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en {path}. Entrenalo con "
            "`python -m training.train_model` o revisá la variable MODEL_PATH."
        )
    document = json.loads(path.read_text(encoding="utf-8"))
    return parse_model(document)

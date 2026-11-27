"""Carga el modelo entrenado y calcula el resultado de una persona.

El modelo es una regresión logística guardada como JSON (no como .pkl). Se
puede abrir con cualquier editor y ver cada número. Calcular el resultado es
una cuenta que se puede hacer con lápiz y papel:

    1. Para cada señal:  valor_acotado = el valor, pero dentro del rango que
                         el modelo vio al entrenar (ver "Guarda" más abajo)
    2. valor_estandarizado = (valor_acotado - promedio) / desvío
    3. puntaje = intercepto + suma(peso_de_la_señal * valor_estandarizado)
    4. probabilidad = 1 / (1 + e^(-puntaje))

Guarda contra valores nunca vistos
----------------------------------
Una regresión logística extrapola sin límite: si una señal llega con un
valor muy lejos de lo que el modelo vio al entrenar, esa sola señal puede
decidir todo el resultado. (Pasó con la versión 1: frases de 20 palabras,
cuando el entrenamiento nunca superó 10,5, daban probabilidad ~0).

Por eso cada señal guarda el rango que tuvo en el entrenamiento (percentiles
0,5 y 99,5). Si un valor cae afuera:
* se usa el borde del rango (el modelo no opina sobre lo que no conoce), y
* se anota en `out_of_range`, para que el panel muestre cuántas pruebas
  traen valores que el modelo no conoce. La persona ve su resultado normal.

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

# Versión 2: cada señal trae su rango de entrenamiento ("training_range").
SUPPORTED_FORMAT_VERSION = 2


@dataclass(frozen=True)
class FeatureWeight:
    """Lo que el modelo aprendió sobre una señal."""

    name: str
    mean: float
    standard_deviation: float
    weight: float
    low: float  # valor más bajo que el modelo conoce (percentil 0,5 del entrenamiento)
    high: float  # valor más alto que el modelo conoce (percentil 99,5 del entrenamiento)

    def is_known(self, value: float) -> bool:
        """True si el valor está dentro del rango que el modelo vio al entrenar."""
        return self.low <= value <= self.high

    def keep_in_range(self, value: float) -> float:
        """Lleva el valor al borde del rango si se pasa."""
        return min(self.high, max(self.low, value))

    def standardize(self, value: float) -> float:
        """Cuántos desvíos está el valor por encima (+) o por debajo (-) del promedio."""
        return (value - self.mean) / self.standard_deviation


@dataclass(frozen=True)
class SignalContribution:
    """Cuánto empujó una señal el resultado hacia arriba (+) o hacia abajo (-)."""

    name: str
    value: float  # el valor medido, tal cual (sin acotar)
    contribution: float


@dataclass(frozen=True)
class RiskEstimate:
    """El resultado del modelo para una descripción."""

    probability: float
    contributions: tuple[SignalContribution, ...]
    out_of_range: tuple[str, ...]  # señales con valores que el modelo nunca vio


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
        """Calcula la probabilidad, cuánto aportó cada señal y cuáles salieron del rango."""
        contributions = []
        out_of_range = []
        for feature in self.feature_weights:
            value = features[feature.name]
            if not feature.is_known(value):
                out_of_range.append(feature.name)
            contribution = feature.weight * feature.standardize(feature.keep_in_range(value))
            contributions.append(SignalContribution(feature.name, value, contribution))

        score = self.intercept + sum(item.contribution for item in contributions)
        return RiskEstimate(
            probability=sigmoid(score),
            contributions=tuple(contributions),
            out_of_range=tuple(out_of_range),
        )


def sigmoid(score: float) -> float:
    """Convierte un puntaje cualquiera en una probabilidad entre 0 y 1."""
    return 1.0 / (1.0 + math.exp(-score))


def parse_model(document: dict[str, Any]) -> RiskModel:
    """Valida el JSON del modelo y lo convierte en un RiskModel."""
    format_version = document.get("format_version")
    if format_version != SUPPORTED_FORMAT_VERSION:
        raise ValueError(
            f"El archivo del modelo usa format_version={format_version!r}; "
            f"esta API entiende la versión {SUPPORTED_FORMAT_VERSION}. "
            "Volvé a entrenar con training/train_model.py."
        )

    feature_weights = tuple(
        FeatureWeight(
            name=item["name"],
            mean=float(item["mean"]),
            standard_deviation=float(item["standard_deviation"]),
            weight=float(item["weight"]),
            low=float(item["training_range"]["low"]),
            high=float(item["training_range"]["high"]),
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

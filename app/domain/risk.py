"""Reglas del semáforo de alztest.

Este módulo no sabe nada de HTTP, bases de datos ni modelos de IA: solo
traduce una probabilidad a un color. Por eso se puede probar y leer solo.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RiskLevel(str, Enum):
    """Los tres colores del semáforo."""

    GREEN = "green"  # Sin señales de alerta.
    AMBER = "amber"  # Señales a observar.
    RED = "red"  # Vale la pena consultar.


@dataclass(frozen=True)
class RiskThresholds:
    """Dónde empieza cada color.

    Los dos cortes salen del entrenamiento (training/train_model.py), no se
    eligen a ojo:

    * amber_from: corte elegido para detectar al menos 9 de cada 10 personas
      con deterioro. Debajo de este valor el semáforo es verde.
    * red_from: corte elegido para que, de cada 10 personas sin deterioro, a
      lo sumo 1 reciba rojo. Desde este valor el semáforo es rojo.
    """

    amber_from: float
    red_from: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.amber_from <= self.red_from <= 1.0:
            raise ValueError(
                "Los cortes del semáforo deben cumplir 0 <= amber_from <= red_from <= 1. "
                f"Se recibió amber_from={self.amber_from}, red_from={self.red_from}."
            )


def classify_risk(probability: float, thresholds: RiskThresholds) -> RiskLevel:
    """Convierte la probabilidad del modelo en un color del semáforo."""
    if probability >= thresholds.red_from:
        return RiskLevel.RED
    if probability >= thresholds.amber_from:
        return RiskLevel.AMBER
    return RiskLevel.GREEN

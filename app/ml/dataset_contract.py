"""El "contrato" de los datasets de alztest: qué columnas tiene un CSV para entrenar.

Toda fuente de datos se convierte a este formato antes de entrenar:

* el generador sintético ........ training/generate_synthetic_dataset.py
* DementiaBank .................. training/convert_dementiabank.py
* pruebas reales de alztest ..... exportación del panel (/admin/export/dataset.csv)

Así, sumar una fuente nueva es agregar un CSV, sin tocar el entrenamiento.
El entrenamiento informa las métricas por fuente (`source`), para ver si el
modelo funciona igual con datos sintéticos que con datos reales.
"""

from __future__ import annotations

COLUMNS: tuple[str, ...] = (
    "sample_id",  # identificador único de la descripción
    "participant_id",  # a qué persona pertenece (para separar entrenamiento y prueba por persona)
    "session",  # número de sesión de esa persona (1, 2, ...)
    "age",
    "sex",  # "female" o "male"
    "group",  # ver GROUPS
    "label",  # 1 = con deterioro, 0 = sin deterioro
    "language",  # "es" o "en"
    "transcript",  # el texto de la descripción
    "source",  # de dónde sale: "synthetic-v2", "dementiabank-pitt", "alztest-live", ...
    "channel",  # cómo se pasó a texto: ver CHANNELS
)

# Cómo se convirtió el habla en texto. Importa porque cada canal "ensucia"
# el texto distinto (por ejemplo, Whisper borra parte de las muletillas).
CHANNELS: dict[str, str] = {
    "asr": "Voz a texto automático (Whisper), como en la prueba por voz",
    "typed": "Escrito por la propia persona, como en la prueba escrita",
    "manual": "Transcripción humana (por ejemplo, formato CHAT de DementiaBank)",
    "synthetic": "Texto generado por training/generate_synthetic_dataset.py",
}

# Grupo -> etiqueta. "simulado" son pruebas donde alguien del equipo imita
# el habla con deterioro: se guardan y se exportan, pero el entrenamiento
# las deja afuera salvo que se pida explícitamente (--include-simulated).
GROUPS: dict[str, int] = {
    "control": 0,
    "deterioro": 1,
    "simulado": 1,
}

SIMULATED_GROUP = "simulado"


def label_for_group(group: str) -> int:
    """Devuelve la etiqueta (0 o 1) de un grupo, o falla si el grupo no existe."""
    if group not in GROUPS:
        raise ValueError(f"Grupo «{group}» desconocido. Opciones: {', '.join(GROUPS)}.")
    return GROUPS[group]

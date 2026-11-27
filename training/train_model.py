"""Entrena el modelo de alztest y lo guarda como JSON legible.

Pasos (cada uno es una función de este archivo):

1. load_datasets ........ Lee uno o varios CSV con el formato de
                          app/ml/dataset_contract.py y calcula las señales con
                          el MISMO código que usa la API (app/ml/features.py).
2. split_by_person ...... Separa 80% para entrenar y 20% para la prueba final.
                          Se separa por PERSONA, no por grabación: si la misma
                          persona apareciera en los dos lados, el modelo
                          "reconocería" su forma de hablar y los resultados
                          serían mejores que en la vida real (fuga de datos).
3. choose_model ......... Compara una regresión logística con un bosque
                          aleatorio usando validación cruzada por persona.
                          Elegimos la logística: es explicable señal por
                          señal y, con pocos datos, rinde igual o mejor.
4. choose_thresholds .... Elige los cortes del semáforo con predicciones que
                          el modelo hizo sobre datos que no vio.
5. evaluate ............. Mide una sola vez, al final, con el 20% reservado:
                          en total y por cada fuente de datos.
6. export_model ......... Guarda pesos, promedios, desvíos, rangos y cortes en
                          JSON, y escribe la ficha del modelo (MODEL_CARD.md).

Uso:
    pip install -r training/requirements.txt
    python -m training.train_model
    python -m training.train_model --dataset data/alztest_synthetic_es_v2.csv --dataset data/alztest_live.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.dataset_contract import CHANNELS, SIMULATED_GROUP
from app.ml.features import FEATURE_NAMES, TooLittleSpeechError, extract_features
from training.model_card import write_model_card

RANDOM_SEED = 42
CROSS_VALIDATION_FOLDS = 5
# Queremos que el verde deje pasar a pocas personas con deterioro...
TARGET_SENSITIVITY_FOR_AMBER = 0.90
# ...y que el rojo casi nunca le toque a alguien sin deterioro.
TARGET_SPECIFICITY_FOR_RED = 0.90
# Rango "conocido" de cada señal: del percentil 0,5 al 99,5 del entrenamiento.
# Fuera de ese rango, la API usa el borde y marca la prueba (ver app/ml/risk_model.py).
TRAINING_RANGE_PERCENTILES = (0.5, 99.5)

REQUIRED_COLUMNS = {"participant_id", "transcript", "label"}


@dataclass
class Dataset:
    features: pd.DataFrame
    labels: np.ndarray
    groups: np.ndarray  # a qué persona pertenece cada fila ("fuente:persona")
    sources: np.ndarray  # de qué fuente viene cada fila
    channels: np.ndarray
    skipped_too_short: int
    skipped_simulated: int
    files: list[str]


# ---------------------------------------------------------------------------
# 1. Cargar datos
# ---------------------------------------------------------------------------


def read_contract_csv(csv_path: Path) -> pd.DataFrame:
    """Lee un CSV del contrato y completa `source` y `channel` si faltan (datasets viejos)."""
    table = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(table.columns)
    if missing:
        raise ValueError(f"A {csv_path.name} le faltan las columnas: {sorted(missing)}")
    if "source" not in table.columns:
        table["source"] = csv_path.stem
    if "channel" not in table.columns:
        table["channel"] = "synthetic" if "synthetic" in csv_path.stem else "manual"
    unknown_channels = set(table.channel) - set(CHANNELS)
    if unknown_channels:
        raise ValueError(f"{csv_path.name} tiene canales desconocidos: {sorted(unknown_channels)}")
    if "group" not in table.columns:
        table["group"] = np.where(table.label == 1, "deterioro", "control")
    return table


def load_datasets(csv_paths: list[Path], language: str, include_simulated: bool = False) -> Dataset:
    """Junta todos los CSV, calcula las señales y descarta lo que la API también rechazaría."""
    table = pd.concat([read_contract_csv(path) for path in csv_paths], ignore_index=True)

    skipped_simulated = 0
    if not include_simulated:
        simulated = table.group == SIMULATED_GROUP
        skipped_simulated = int(simulated.sum())
        table = table[~simulated]

    feature_rows, labels, groups, sources, channels = [], [], [], [], []
    skipped_too_short = 0
    for row in table.itertuples(index=False):
        try:
            feature_rows.append(extract_features(str(row.transcript), language))
        except TooLittleSpeechError:
            # La API rechaza estos textos, así que el modelo tampoco aprende de ellos.
            skipped_too_short += 1
            continue
        labels.append(int(row.label))
        # El id de persona se combina con la fuente: "P001" de DementiaBank y
        # "P001" del generador son personas distintas.
        groups.append(f"{row.source}:{row.participant_id}")
        sources.append(str(row.source))
        channels.append(str(row.channel))

    return Dataset(
        features=pd.DataFrame(feature_rows, columns=list(FEATURE_NAMES)),
        labels=np.array(labels),
        groups=np.array(groups),
        sources=np.array(sources),
        channels=np.array(channels),
        skipped_too_short=skipped_too_short,
        skipped_simulated=skipped_simulated,
        files=[path.name for path in csv_paths],
    )


# ---------------------------------------------------------------------------
# 2. Separar por persona
# ---------------------------------------------------------------------------


def split_by_person(dataset: Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (índices de entrenamiento, índices de prueba), sin compartir personas."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    train_index, test_index = next(splitter.split(dataset.features, dataset.labels, dataset.groups))
    shared_people = set(dataset.groups[train_index]) & set(dataset.groups[test_index])
    assert not shared_people, "Una persona quedó en entrenamiento y en prueba."
    return train_index, test_index


def person_folds() -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=CROSS_VALIDATION_FOLDS, shuffle=True, random_state=RANDOM_SEED)


# ---------------------------------------------------------------------------
# 3. Elegir el modelo
# ---------------------------------------------------------------------------


def build_logistic_regression() -> Pipeline:
    """Estandariza cada señal y aplica una regresión logística."""
    return Pipeline(
        [
            ("standardize", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000)),
        ]
    )


def choose_model(features: pd.DataFrame, labels: np.ndarray, groups: np.ndarray) -> tuple[Pipeline, dict]:
    """Ajusta la regularización de la logística y la compara con un bosque aleatorio."""
    search = GridSearchCV(
        build_logistic_regression(),
        param_grid={"classifier__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
        scoring="roc_auc",
        cv=person_folds(),
    )
    search.fit(features, labels, groups=groups)

    random_forest = RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=5, random_state=RANDOM_SEED
    )
    forest_scores = cross_val_score(
        random_forest, features, labels, groups=groups, scoring="roc_auc", cv=person_folds()
    )

    comparison = {
        "logistic_regression_cv_auc": round(float(search.best_score_), 4),
        "logistic_regression_best_C": search.best_params_["classifier__C"],
        "random_forest_cv_auc": round(float(forest_scores.mean()), 4),
    }
    return search.best_estimator_, comparison


# ---------------------------------------------------------------------------
# 4. Elegir los cortes del semáforo
# ---------------------------------------------------------------------------


def choose_thresholds(model: Pipeline, features: pd.DataFrame, labels: np.ndarray, groups: np.ndarray) -> dict:
    """Usa predicciones "fuera de la muestra" para que los cortes sean honestos."""
    out_of_fold = cross_val_predict(
        model, features, labels, groups=groups, cv=person_folds(), method="predict_proba"
    )[:, 1]
    false_positive_rate, true_positive_rate, cutoffs = roc_curve(labels, out_of_fold)

    # Corte más alto que todavía detecta al 90% de las personas con deterioro.
    reaches_sensitivity = true_positive_rate >= TARGET_SENSITIVITY_FOR_AMBER
    amber_from = float(cutoffs[reaches_sensitivity][0])

    # Corte más bajo que mantiene los falsos rojos en 10% o menos.
    keeps_specificity = (1 - false_positive_rate) >= TARGET_SPECIFICITY_FOR_RED
    red_from = float(cutoffs[keeps_specificity][-1])

    # Si los cortes se cruzan, no hay zona ámbar: se usa un único corte.
    red_from = max(red_from, amber_from)
    return {"amber_from": round(min(amber_from, 1.0), 4), "red_from": round(min(red_from, 1.0), 4)}


# ---------------------------------------------------------------------------
# 5. Evaluar una sola vez con datos nunca vistos
# ---------------------------------------------------------------------------


def evaluate(probabilities: np.ndarray, labels: np.ndarray, thresholds: dict) -> dict:
    """Métricas de un conjunto de predicciones (en total o de una sola fuente)."""
    positives, negatives = labels == 1, labels == 0

    def share(mask: np.ndarray) -> float | None:
        return round(float(mask.mean()), 4) if mask.size else None

    def traffic_light(group_probabilities: np.ndarray) -> dict:
        return {
            "green": share(group_probabilities < thresholds["amber_from"]),
            "amber": share(
                (group_probabilities >= thresholds["amber_from"]) & (group_probabilities < thresholds["red_from"])
            ),
            "red": share(group_probabilities >= thresholds["red_from"]),
        }

    both_classes = positives.any() and negatives.any()
    return {
        "test_rows": int(len(labels)),
        "test_auc": round(float(roc_auc_score(labels, probabilities)), 4) if both_classes else None,
        "test_brier_score": round(float(brier_score_loss(labels, probabilities)), 4),
        "sensitivity_at_amber": share(probabilities[positives] >= thresholds["amber_from"]),
        "specificity_at_red": share(probabilities[negatives] < thresholds["red_from"]),
        "traffic_light_without_decline": traffic_light(probabilities[negatives]),
        "traffic_light_with_decline": traffic_light(probabilities[positives]),
    }


def evaluate_by_source(
    probabilities: np.ndarray, labels: np.ndarray, sources: np.ndarray, thresholds: dict
) -> dict[str, dict]:
    """Las mismas métricas, separadas por fuente: ¿el modelo rinde igual con datos reales?"""
    return {
        source: evaluate(probabilities[sources == source], labels[sources == source], thresholds)
        for source in sorted(set(sources))
    }


# ---------------------------------------------------------------------------
# 6. Exportar
# ---------------------------------------------------------------------------


def training_ranges(features: pd.DataFrame) -> dict[str, tuple[float, float]]:
    low_percentile, high_percentile = TRAINING_RANGE_PERCENTILES
    return {
        name: (
            float(np.percentile(features[name], low_percentile)),
            float(np.percentile(features[name], high_percentile)),
        )
        for name in FEATURE_NAMES
    }


def describe_dataset(dataset: Dataset) -> dict:
    synthetic_share = float((dataset.channels == "synthetic").mean())
    return {
        "files": dataset.files,
        "rows_used": int(len(dataset.labels)),
        "rows_skipped_too_short": dataset.skipped_too_short,
        "rows_skipped_simulated": dataset.skipped_simulated,
        "people": int(len(set(dataset.groups))),
        "share_with_decline": round(float(dataset.labels.mean()), 4),
        "rows_by_source": {source: int((dataset.sources == source).sum()) for source in sorted(set(dataset.sources))},
        "rows_by_channel": {
            channel: int((dataset.channels == channel).sum()) for channel in sorted(set(dataset.channels))
        },
        "synthetic_share": round(synthetic_share, 4),
        # El producto muestra la etiqueta de "demo" si la mayoría de los datos es sintética.
        "synthetic": synthetic_share >= 0.5,
    }


def export_model(
    model: Pipeline,
    thresholds: dict,
    metrics: dict,
    dataset_description: dict,
    ranges: dict[str, tuple[float, float]],
    language: str,
    version: str,
    output_path: Path,
) -> dict:
    """Guarda el modelo como JSON que app/ml/risk_model.py sabe leer (format_version 2)."""
    scaler: StandardScaler = model.named_steps["standardize"]
    classifier: LogisticRegression = model.named_steps["classifier"]

    document = {
        "format_version": 2,
        "model_version": version,
        "language": language,
        "algorithm": f"Regresión logística (C={classifier.C}) sobre señales estandarizadas",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset_description,
        "intercept": round(float(classifier.intercept_[0]), 6),
        "features": [
            {
                "name": name,
                "mean": round(float(mean), 6),
                "standard_deviation": round(float(deviation), 6),
                "weight": round(float(weight), 6),
                "training_range": {"low": round(ranges[name][0], 6), "high": round(ranges[name][1], 6)},
            }
            for name, mean, deviation, weight in zip(
                FEATURE_NAMES, scaler.mean_, scaler.scale_, classifier.coef_[0]
            )
        ],
        "thresholds": thresholds,
        "metrics": metrics,
    }
    if dataset_description["synthetic"]:
        document["warning"] = (
            "Entrenado mayormente con datos SINTÉTICOS. Sirve para demostrar el producto, "
            "no para orientar decisiones de salud."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset",
        type=Path,
        action="append",
        help="CSV con el formato de app/ml/dataset_contract.py. Se puede repetir para juntar varios.",
    )
    parser.add_argument("--language", choices=["es", "en"], default="es")
    parser.add_argument("--version", default="es-synthetic-2.0.0")
    parser.add_argument("--output", type=Path, default=Path("models/alztest_model.json"))
    parser.add_argument("--model-card", type=Path, default=Path("models/MODEL_CARD.md"))
    parser.add_argument(
        "--include-simulated",
        action="store_true",
        help="Incluir pruebas del grupo «simulado» (alguien imitando el habla con deterioro).",
    )
    arguments = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    dataset_paths = arguments.dataset or [Path("data/alztest_synthetic_es_v2.csv")]

    dataset = load_datasets(dataset_paths, arguments.language, arguments.include_simulated)
    train_index, test_index = split_by_person(dataset)
    train_features, test_features = dataset.features.iloc[train_index], dataset.features.iloc[test_index]
    train_labels, test_labels = dataset.labels[train_index], dataset.labels[test_index]
    train_groups = dataset.groups[train_index]

    model, comparison = choose_model(train_features, train_labels, train_groups)
    thresholds = choose_thresholds(model, train_features, train_labels, train_groups)
    model.fit(train_features, train_labels)

    test_probabilities = model.predict_proba(test_features)[:, 1]
    metrics = {
        **comparison,
        **evaluate(test_probabilities, test_labels, thresholds),
        "by_source": evaluate_by_source(test_probabilities, test_labels, dataset.sources[test_index], thresholds),
    }

    document = export_model(
        model,
        thresholds,
        metrics,
        describe_dataset(dataset),
        training_ranges(train_features),
        arguments.language,
        arguments.version,
        output_path=arguments.output,
    )
    write_model_card(document, arguments.model_card)

    print(json.dumps({"thresholds": thresholds, "metrics": metrics}, indent=2, ensure_ascii=False))
    print(f"\nModelo guardado en {arguments.output} · ficha en {arguments.model_card}")


if __name__ == "__main__":
    main()

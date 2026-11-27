"""Entrena el modelo de alztest y lo guarda como JSON legible.

Pasos (cada uno es una función de este archivo):

1. load_dataset ......... Lee el CSV y calcula las señales del lenguaje con el
                          MISMO código que usa la API (app/ml/features.py).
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
5. evaluate_on_test ..... Mide una sola vez, al final, con el 20% reservado.
6. export_model ......... Guarda pesos, promedios, desvíos y cortes en JSON.

Uso:
    pip install -r training/requirements.txt
    python -m training.train_model
    python -m training.train_model --dataset data/dementiabank.csv --language en
"""

from __future__ import annotations

import argparse
import json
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

from app.ml.features import FEATURE_NAMES, TooLittleSpeechError, extract_features

RANDOM_SEED = 42
CROSS_VALIDATION_FOLDS = 5
# Queremos que el verde deje pasar a pocas personas con deterioro...
TARGET_SENSITIVITY_FOR_AMBER = 0.90
# ...y que el rojo casi nunca le toque a alguien sin deterioro.
TARGET_SPECIFICITY_FOR_RED = 0.90


@dataclass
class Dataset:
    features: pd.DataFrame
    labels: np.ndarray
    groups: np.ndarray  # a qué persona pertenece cada fila
    skipped_rows: int
    name: str


# ---------------------------------------------------------------------------
# 1. Cargar datos
# ---------------------------------------------------------------------------


def load_dataset(csv_path: Path, language: str) -> Dataset:
    """Lee el CSV (participant_id, transcript, label) y calcula las señales."""
    table = pd.read_csv(csv_path)
    required_columns = {"participant_id", "transcript", "label"}
    missing = required_columns - set(table.columns)
    if missing:
        raise ValueError(f"Al CSV le faltan las columnas: {sorted(missing)}")

    feature_rows, labels, groups = [], [], []
    skipped_rows = 0
    for row in table.itertuples(index=False):
        try:
            feature_rows.append(extract_features(str(row.transcript), language))
        except TooLittleSpeechError:
            # La API rechaza estos textos, así que el modelo tampoco aprende de ellos.
            skipped_rows += 1
            continue
        labels.append(int(row.label))
        groups.append(str(row.participant_id))

    features = pd.DataFrame(feature_rows, columns=list(FEATURE_NAMES))
    return Dataset(features, np.array(labels), np.array(groups), skipped_rows, csv_path.name)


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


def evaluate_on_test(model: Pipeline, features: pd.DataFrame, labels: np.ndarray, thresholds: dict) -> dict:
    probabilities = model.predict_proba(features)[:, 1]
    positives, negatives = labels == 1, labels == 0

    def share(mask: np.ndarray) -> float:
        return round(float(mask.mean()), 4)

    return {
        "test_rows": int(len(labels)),
        "test_auc": round(float(roc_auc_score(labels, probabilities)), 4),
        "test_brier_score": round(float(brier_score_loss(labels, probabilities)), 4),
        "sensitivity_at_amber": share(probabilities[positives] >= thresholds["amber_from"]),
        "specificity_at_red": share(probabilities[negatives] < thresholds["red_from"]),
        "traffic_light_without_decline": {
            "green": share(probabilities[negatives] < thresholds["amber_from"]),
            "amber": share(
                (probabilities[negatives] >= thresholds["amber_from"])
                & (probabilities[negatives] < thresholds["red_from"])
            ),
            "red": share(probabilities[negatives] >= thresholds["red_from"]),
        },
        "traffic_light_with_decline": {
            "green": share(probabilities[positives] < thresholds["amber_from"]),
            "amber": share(
                (probabilities[positives] >= thresholds["amber_from"])
                & (probabilities[positives] < thresholds["red_from"])
            ),
            "red": share(probabilities[positives] >= thresholds["red_from"]),
        },
    }


# ---------------------------------------------------------------------------
# 6. Exportar
# ---------------------------------------------------------------------------


def export_model(
    model: Pipeline,
    thresholds: dict,
    metrics: dict,
    dataset: Dataset,
    language: str,
    version: str,
    is_synthetic: bool,
    output_path: Path,
) -> dict:
    """Guarda el modelo como JSON que app/ml/risk_model.py sabe leer."""
    scaler: StandardScaler = model.named_steps["standardize"]
    classifier: LogisticRegression = model.named_steps["classifier"]

    document = {
        "format_version": 1,
        "model_version": version,
        "language": language,
        "algorithm": f"Regresión logística (C={classifier.C}) sobre señales estandarizadas",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "file": dataset.name,
            "rows_used": int(len(dataset.labels)),
            "rows_skipped_too_short": dataset.skipped_rows,
            "people": int(len(set(dataset.groups))),
            "share_with_decline": round(float(dataset.labels.mean()), 4),
            "synthetic": is_synthetic,
        },
        "intercept": round(float(classifier.intercept_[0]), 6),
        "features": [
            {
                "name": name,
                "mean": round(float(mean), 6),
                "standard_deviation": round(float(deviation), 6),
                "weight": round(float(weight), 6),
            }
            for name, mean, deviation, weight in zip(
                FEATURE_NAMES, scaler.mean_, scaler.scale_, classifier.coef_[0]
            )
        ],
        "thresholds": thresholds,
        "metrics": metrics,
    }
    if is_synthetic:
        document["warning"] = (
            "Entrenado con datos SINTÉTICOS. Sirve para demostrar el producto, "
            "no para orientar decisiones de salud."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path("data/alztest_synthetic_es_v1.csv"))
    parser.add_argument("--language", choices=["es", "en"], default="es")
    parser.add_argument("--version", default="es-synthetic-1.0.0")
    parser.add_argument("--output", type=Path, default=Path("models/alztest_model.json"))
    parser.add_argument("--real-data", action="store_true", help="Marcar que el dataset NO es sintético.")
    arguments = parser.parse_args()

    dataset = load_dataset(arguments.dataset, arguments.language)
    train_index, test_index = split_by_person(dataset)
    train_features, test_features = dataset.features.iloc[train_index], dataset.features.iloc[test_index]
    train_labels, test_labels = dataset.labels[train_index], dataset.labels[test_index]
    train_groups = dataset.groups[train_index]

    model, comparison = choose_model(train_features, train_labels, train_groups)
    thresholds = choose_thresholds(model, train_features, train_labels, train_groups)
    model.fit(train_features, train_labels)
    test_metrics = evaluate_on_test(model, test_features, test_labels, thresholds)

    metrics = {**comparison, **test_metrics}
    export_model(
        model,
        thresholds,
        metrics,
        dataset,
        arguments.language,
        arguments.version,
        is_synthetic=not arguments.real_data,
        output_path=arguments.output,
    )

    print(json.dumps({"thresholds": thresholds, "metrics": metrics}, indent=2, ensure_ascii=False))
    print(f"\nModelo guardado en {arguments.output}")


if __name__ == "__main__":
    main()

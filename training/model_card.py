"""Escribe models/MODEL_CARD.md a partir del JSON del modelo.

La ficha se genera sola en cada entrenamiento, para que nunca diga algo
distinto de lo que tiene el modelo. Formato basado en "Model Cards for Model
Reporting" (Mitchell et al., 2019).

Uso manual (el entrenamiento ya la escribe):
    python -m training.model_card --model models/alztest_model.json --output models/MODEL_CARD.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.ml.features import FEATURES

LABELS = {feature.name: feature.label for feature in FEATURES}
REALISM_TARGETS = Path(__file__).with_name("realism_targets.json")


def literature_directions() -> dict[str, int]:
    """Hacia dónde dice la literatura que se mueve cada señal con deterioro (+1 sube, -1 baja)."""
    targets = json.loads(REALISM_TARGETS.read_text(encoding="utf-8"))["features"]
    return {
        name: int(target.get("direction") or (1 if target.get("target_d", 0) > 0 else -1))
        for name, target in targets.items()
    }


def percent(value: float | None) -> str:
    return "—" if value is None else f"{round(100 * value)}%"


def number(value: float | None, decimals: int = 3) -> str:
    return "—" if value is None else f"{value:.{decimals}f}".replace(".", ",")


def metrics_table(metrics: dict) -> list[str]:
    without, with_decline = metrics["traffic_light_without_decline"], metrics["traffic_light_with_decline"]
    return [
        "| Métrica | Valor |",
        "|---|---|",
        f"| AUC | {number(metrics['test_auc'])} |",
        f"| Puntaje de Brier (menor es mejor) | {number(metrics['test_brier_score'])} |",
        f"| Sensibilidad con el corte ámbar | {percent(metrics['sensitivity_at_amber'])} |",
        f"| Especificidad con el corte rojo | {percent(metrics['specificity_at_red'])} |",
        "",
        "| | Verde | Ámbar | Rojo |",
        "|---|---|---|---|",
        f"| Sin deterioro | {percent(without['green'])} | {percent(without['amber'])} | {percent(without['red'])} |",
        f"| Con deterioro | {percent(with_decline['green'])} | {percent(with_decline['amber'])} | {percent(with_decline['red'])} |",
    ]


def build_model_card(document: dict) -> str:
    dataset, metrics, thresholds = document["dataset"], document["metrics"], document["thresholds"]
    features = sorted(document["features"], key=lambda item: abs(item["weight"]), reverse=True)

    lines = [
        f"# Ficha del modelo: `alztest_model.json` (versión `{document['model_version']}`)",
        "",
        "> Archivo generado por `training/train_model.py`. No editar a mano: se reescribe en cada entrenamiento.",
        "",
        "Formato basado en *Model Cards for Model Reporting* (Mitchell et al., 2019).",
        "",
    ]
    if document.get("warning"):
        lines += [
            f"> **Aviso:** {document['warning']} El {percent(dataset['synthetic_share'])} de las descripciones "
            "son sintéticas (ver `data/DATASHEET.md`). Antes de usarlo para orientar a personas hay que "
            "reentrenarlo con datos clínicos y validarlo con profesionales.",
            "",
        ]
    lines += [
        "## Qué hace",
        "Recibe la descripción de la lámina «Cookie Theft» y devuelve qué tan marcadas están las señales de "
        "lenguaje asociadas a deterioro cognitivo, de 0 a 1, y un color de semáforo. **No diagnostica.**",
        "",
        "## Cómo funciona",
        f"1. `app/ml/features.py` mide {len(document['features'])} señales del texto. Ninguna depende de la "
        "puntuación: los puntos los pone quien transcribe (Whisper, la persona o un transcriptor), no quien habla.",
        "2. Cada valor se acota al rango que el modelo vio al entrenar (ver *Guarda* abajo).",
        "3. Cada señal se estandariza: (valor − promedio) / desvío.",
        "4. Una **regresión logística** suma las señales con un peso cada una y convierte el total en probabilidad.",
        "",
        "Todo está en el JSON: promedios, desvíos, pesos, rangos y cortes. Se puede verificar a mano.",
        "",
        "### Guarda contra valores nunca vistos",
        "Cada señal guarda su rango de entrenamiento (percentiles 0,5 a 99,5). Si una prueba trae un valor "
        "fuera de ese rango, se usa el borde del rango y la prueba queda marcada en el panel. La persona ve su "
        "resultado normal. Si muchas pruebas reales salen marcadas, el modelo está viendo habla distinta de la "
        "que aprendió y conviene reentrenar.",
        "",
        "### Qué NO usa y por qué",
        "- **Edad y sexo.** En DementiaBank el grupo con deterioro es mayor: un modelo con edad aprendería "
        "«más edad = más riesgo» y diría poco del lenguaje.",
        "- **Largo de las frases.** Lo usaba la versión 1. Dependía de la puntuación del transcriptor y, con "
        "habla real, una sola señal decidía todo el resultado.",
        "",
        "## Datos",
        "| | |",
        "|---|---|",
        f"| Archivos | {', '.join(f'`{name}`' for name in dataset['files'])} |",
        f"| Descripciones usadas | {dataset['rows_used']} ({dataset['people']} personas) |",
        f"| Con deterioro | {percent(dataset['share_with_decline'])} |",
        f"| Por fuente | {', '.join(f'{k}: {v}' for k, v in dataset['rows_by_source'].items())} |",
        f"| Por canal | {', '.join(f'{k}: {v}' for k, v in dataset['rows_by_channel'].items())} |",
        f"| Descartadas por cortas | {dataset['rows_skipped_too_short']} |",
        f"| Descartadas por ser simulaciones | {dataset['rows_skipped_simulated']} |",
        "",
        "## Cómo se entrenó",
        "1. 80% de las **personas** para entrenar y 20% para la prueba final. Se separa por persona, no por "
        "grabación, para que nadie quede en los dos lados (fuga de datos).",
        f"2. Validación cruzada de 5 grupos, también por persona, para elegir la regularización "
        f"(C = {number(metrics['logistic_regression_best_C'], 2)}). La logística rindió AUC "
        f"{number(metrics['logistic_regression_cv_auc'])} y un bosque aleatorio "
        f"{number(metrics['random_forest_cv_auc'])}.",
        "3. Los cortes del semáforo se eligieron con predicciones sobre datos no vistos:",
        f"   - **ámbar desde {number(thresholds['amber_from'])}:** detecta al menos 9 de cada 10 personas con deterioro;",
        f"   - **rojo desde {number(thresholds['red_from'])}:** como mucho 1 de cada 10 personas sin deterioro recibe rojo.",
        "4. La prueba final se mide una sola vez, al final.",
        "",
        f"## Resultados en la prueba final ({metrics['test_rows']} descripciones nunca vistas)",
        *metrics_table(metrics),
        "",
    ]
    by_source = metrics.get("by_source", {})
    if len(by_source) > 1:
        lines += ["### Por fuente", ""]
        for source, source_metrics in by_source.items():
            lines += [f"**{source}** ({source_metrics['test_rows']} descripciones)", "", *metrics_table(source_metrics), ""]
    lines += [
        "Como referencia, con datos reales de DementiaBank y señales del lenguaje parecidas, la literatura "
        "informa una precisión de alrededor de 75% a 82% (Luz et al., 2020; Fraser et al., 2016). Los datos "
        "sintéticos de la versión 2 se calibraron para que las diferencias entre grupos tengan el tamaño "
        "publicado (ver `data/REALISMO-synthetic-v2.md`), pero siguen siendo sintéticos.",
        "",
        "## Pesos aprendidos (signo = hacia dónde empuja)",
        "| Señal | Peso | Lectura | Rango conocido |",
        "|---|---|---|---|",
    ]
    expected_directions = literature_directions()
    for item in features:
        label = LABELS.get(item["name"], item["name"])
        direction = "más" if item["weight"] > 0 else "menos"
        reading = f"{direction.capitalize()} «{label.lower()}» → más señales"
        if expected_directions.get(item["name"], 0) * item["weight"] < 0:
            reading += (
                " ⚠️ opuesto a la literatura: se superpone con otra señal y el modelo lo usa como ajuste, "
                "no como indicador por sí solo"
            )
        low, high = item["training_range"]["low"], item["training_range"]["high"]
        weight = f"{item['weight']:+.2f}".replace(".", ",")
        lines.append(f"| {label} | {weight} | {reading} | {number(low)} a {number(high)} |")
    lines += [
        "",
        "Dirección esperada según la literatura: `training/realism_targets.json`.",
        "",
        "## Para reentrenar",
        "```bash",
        "# Con el dataset sintético (por defecto)",
        "python -m training.train_model",
        "",
        "# Sumando las pruebas reales etiquetadas desde el panel (/admin → Exportar dataset)",
        "python -m training.train_model --dataset data/alztest_synthetic_es_v2.csv --dataset data/alztest_live.csv",
        "",
        "# Con DementiaBank (en inglés: la API traduce antes de medir; configurar TRANSLATION_API_KEY)",
        "python -m training.convert_dementiabank --input ruta/Pitt/Cookie --output data/dementiabank.csv",
        "python -m training.train_model --dataset data/dementiabank.csv --language en --version en-pitt-1.0.0",
        "```",
        "",
    ]
    return "\n".join(lines)


def write_model_card(document: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(build_model_card(document), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=Path("models/alztest_model.json"))
    parser.add_argument("--output", type=Path, default=Path("models/MODEL_CARD.md"))
    arguments = parser.parse_args()
    write_model_card(json.loads(arguments.model.read_text(encoding="utf-8")), arguments.output)
    print(f"Ficha guardada en {arguments.output}")


if __name__ == "__main__":
    main()

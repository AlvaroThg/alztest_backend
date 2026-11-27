"""Compara un dataset con lo publicado sobre DementiaBank y dice si es realista.

Mide, para cada señal del lenguaje, qué tanto se diferencian las personas
con y sin deterioro (tamaño de efecto d) y lo compara con los objetivos de
training/realism_targets.json, donde cada número tiene su fuente.

Sirve para dos cosas:
* Calibrar el generador sintético: si el informe falla, el generador
  exagera o se queda corto en alguna diferencia.
* El día que haya datos reales (DementiaBank o pruebas de alztest), correr
  el mismo informe sobre ellos y ver con números cuánto se parecen.

Uso:
    python -m training.check_realism --dataset data/alztest_synthetic_es_v2.csv
    python -m training.check_realism --dataset data/alztest_synthetic_es_v2.csv --report docs/REALISMO.md

Sale con código 1 si algún objetivo no se cumple (útil en pruebas automáticas).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.ml.dataset_contract import SIMULATED_GROUP
from app.ml.features import FEATURES, TooLittleSpeechError, detail_is_mentioned, extract_features, split_into_words
from app.ml.lexicon import get_lexicon

DEFAULT_TARGETS = Path(__file__).with_name("realism_targets.json")


@dataclass(frozen=True)
class CheckResult:
    name: str
    measured: str
    expected: str
    passed: bool
    source: str


def cohens_d(decline: np.ndarray, control: np.ndarray) -> float:
    """(promedio con deterioro - promedio control) / desvío conjunto."""
    pooled_variance = (
        (len(decline) - 1) * decline.var(ddof=1) + (len(control) - 1) * control.var(ddof=1)
    ) / (len(decline) + len(control) - 2)
    if pooled_variance == 0:
        return 0.0
    return float((decline.mean() - control.mean()) / math.sqrt(pooled_variance))


def measure_dataset(table: pd.DataFrame, language: str) -> pd.DataFrame:
    """Calcula señales, palabras sin muletillas y elementos nombrados de cada fila."""
    lexicon = get_lexicon(language)
    rows = []
    for row in table.itertuples(index=False):
        try:
            features = extract_features(str(row.transcript), language)
        except TooLittleSpeechError:
            continue
        words = split_into_words(str(row.transcript))
        spoken_words = [word for word in words if word not in lexicon.fillers]
        mentioned = {
            f"detail_{detail.name}": int(detail_is_mentioned(detail, spoken_words)) for detail in lexicon.picture_details
        }
        rows.append({**features, **mentioned, "word_count": len(spoken_words), "label": int(row.label)})
    return pd.DataFrame(rows)


def check_word_count(measured: pd.DataFrame, target: dict) -> list[CheckResult]:
    results = []
    for group_name, label in (("control", 0), ("deterioro", 1)):
        counts = measured.loc[measured.label == label, "word_count"]
        expected = target[group_name]
        mean_ok = abs(counts.mean() - expected["mean"]) <= target["tolerance_mean"]
        sd_ok = abs(counts.std() - expected["sd"]) <= target["tolerance_sd"]
        results.append(
            CheckResult(
                name=f"Palabras por descripción ({group_name})",
                measured=f"{counts.mean():.1f} (DE {counts.std():.1f})",
                expected=f"{expected['mean']} ± {target['tolerance_mean']} (DE {expected['sd']} ± {target['tolerance_sd']})",
                passed=bool(mean_ok and sd_ok),
                source=target["source"],
            )
        )
    return results


def check_features(measured: pd.DataFrame, targets: dict) -> list[CheckResult]:
    band = targets["direction_only_band"]
    labels = {feature.name: feature.label for feature in FEATURES}
    decline, control = measured[measured.label == 1], measured[measured.label == 0]
    results = []
    for name, target in targets["features"].items():
        d = cohens_d(decline[name].to_numpy(), control[name].to_numpy())
        if target["evidence"] == "published_effect":
            passed = abs(d - target["target_d"]) <= target["tolerance"]
            expected = f"d = {target['target_d']:+.2f} ± {target['tolerance']}"
        else:
            direction = target["direction"]
            # Una medida puede quitar el tope con "max_abs_d": null (ver el archivo de objetivos).
            max_abs_d = target.get("max_abs_d", band["max_abs_d"])
            passed = d * direction > 0 and abs(d) >= band["min_abs_d"] and (max_abs_d is None or abs(d) <= max_abs_d)
            sign = "+" if direction > 0 else "−"
            upper = f"{sign}{max_abs_d}" if max_abs_d is not None else "sin tope"
            expected = f"d {sign}{band['min_abs_d']} a {upper} (solo dirección publicada)"
        results.append(
            CheckResult(
                name=labels.get(name, name),
                measured=f"d = {d:+.2f}",
                expected=expected,
                passed=bool(passed),
                source=target["source"],
            )
        )
    return results


def check_per_detail(measured: pd.DataFrame, target: dict) -> CheckResult:
    """Promedio de la correlación entre nombrar cada elemento y tener deterioro."""
    correlations = []
    for column in [name for name in measured.columns if name.startswith("detail_")]:
        if measured[column].std() > 0:
            correlations.append(float(np.corrcoef(measured[column], measured.label)[0, 1]))
    mean_r = float(np.mean(correlations)) if correlations else 0.0
    low, high = sorted(target["target_range_r"])
    return CheckResult(
        name="Nombrar cada elemento de la imagen (r promedio)",
        measured=f"r = {mean_r:+.3f}",
        expected=f"r entre {low:+.2f} y {high:+.2f}",
        passed=low <= mean_r <= high,
        source=target["source"],
    )


def run_checks(dataset_path: Path, targets_path: Path = DEFAULT_TARGETS) -> tuple[list[CheckResult], dict]:
    targets = json.loads(targets_path.read_text(encoding="utf-8"))
    table = pd.read_csv(dataset_path)
    if "group" in table.columns:
        table = table[table.group != SIMULATED_GROUP]
    language = str(table.language.iloc[0]) if "language" in table.columns else "es"
    measured = measure_dataset(table, language)

    results = check_word_count(measured, targets["word_count"])
    results += check_features(measured, targets)
    results.append(check_per_detail(measured, targets["per_detail"]))
    summary = {
        "dataset": dataset_path.name,
        "rows_measured": int(len(measured)),
        "rows_skipped_too_short": int(len(table) - len(measured)),
        "passed": sum(result.passed for result in results),
        "total": len(results),
    }
    return results, summary


def to_markdown(results: list[CheckResult], summary: dict, targets_path: Path) -> str:
    lines = [
        f"# Informe de realismo: `{summary['dataset']}`",
        "",
        "Generado por `python -m training.check_realism`. Compara el dataset con lo publicado sobre "
        "DementiaBank (Cookie Theft). Los objetivos y sus fuentes están en "
        f"`training/{targets_path.name}`.",
        "",
        f"**Resultado: {summary['passed']} de {summary['total']} objetivos cumplidos** "
        f"({summary['rows_measured']} descripciones medidas, {summary['rows_skipped_too_short']} descartadas por cortas).",
        "",
        "| Medida | En este dataset | Objetivo | ¿Cumple? |",
        "|---|---|---|---|",
    ]
    for result in results:
        lines.append(f"| {result.name} | {result.measured} | {result.expected} | {'✅' if result.passed else '❌'} |")
    lines += [
        "",
        "`d` = (promedio con deterioro − promedio control) ÷ desvío conjunto. Positivo: más alto con deterioro.",
        "",
        "## Fuentes por medida",
        "",
    ]
    lines += [f"- **{result.name}:** {result.source}" for result in results]
    lines += [
        "",
        "## Límites",
        "",
        "- Los objetivos vienen de DementiaBank (inglés, transcripción humana). Que valgan para el español "
        "hablado y transcripto por Whisper es un supuesto.",
        "- Varias medidas publicadas no son idénticas a las nuestras (por ejemplo, Honoré vs. MATTR). "
        "El archivo de objetivos dice cuál se usó como aproximación.",
        "- Cumplir estos objetivos hace al dataset más creíble, pero no lo vuelve evidencia clínica.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--report", type=Path, help="Si se indica, guarda el informe en Markdown.")
    arguments = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows no muestra «−» ni «±» sin esto

    results, summary = run_checks(arguments.dataset, arguments.targets)
    for result in results:
        mark = "OK " if result.passed else "MAL"
        print(f"[{mark}] {result.name:<48} {result.measured:<20} objetivo {result.expected}")
    print(f"\n{summary['passed']} de {summary['total']} objetivos cumplidos.")

    if arguments.report:
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(to_markdown(results, summary, arguments.targets), encoding="utf-8")
        print(f"Informe guardado en {arguments.report}")

    sys.exit(0 if summary["passed"] == summary["total"] else 1)


if __name__ == "__main__":
    main()

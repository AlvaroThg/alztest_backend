"""Convierte transcripciones de DementiaBank (formato CHAT, .cha) al CSV de alztest.

Para usarlo hace falta acceso a DementiaBank (https://talkbank.org/dementia/),
que se pide gratis como miembro académico. Este script no descarga nada.

El paso importante es la limpieza: las transcripciones CHAT tienen marcas
especiales ([/], &-uh, (.), xxx...) que una transcripción automática nunca
produce. Si el modelo aprendiera con esas marcas y después recibiera texto
limpio, mediría cosas distintas (ese era el error del modelo anterior con
las pausas). Por eso las marcas se traducen a lo que diría un transcriptor:

    "&-uh"  -> "uh"           (la muletilla se conserva como palabra)
    "&uh"   -> "uh"
    "[/]"   -> se borra        (la palabra repetida ya está escrita antes)
    "(.)"   -> se borra        (las pausas no se ven en un texto)
    "xxx"   -> se borra        (habla ininteligible)
    "(be)cause" -> "because"

La salida sigue el contrato de app/ml/dataset_contract.py (canal "manual",
fuente "dementiabank-pitt"), así que se puede entrenar con ella sola o junto
con otros datasets, y pasarle training/check_realism.py.

Uso:
    python -m training.convert_dementiabank --input carpeta/Pitt/Cookie --output data/dementiabank.csv
    python -m training.train_model --dataset data/dementiabank.csv --language en --version en-pitt-1.0.0
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from app.ml.dataset_contract import COLUMNS

DECLINE_GROUPS = {"probablead", "possiblead", "mci", "vascular", "memory", "dementia"}
CONTROL_GROUPS = {"control"}

CHAT_CLEANING_RULES: tuple[tuple[str, str], ...] = (
    (r"\x15[^\x15]*\x15", " "),  # marcas de tiempo del audio
    (r"&-(\w+)", r"\1"),  # muletilla: &-uh -> uh
    (r"&=\w+", " "),  # gestos y sonidos: &=laughs
    (r"&(\w+)", r"\1"),  # fragmentos de palabra: &th -> th
    (r"\[[^\]]*\]", " "),  # anotaciones: [/], [//], [: word], [*]
    (r"\(\.+\)", " "),  # pausas: (.), (..), (...)
    (r"\((\w+)\)", r"\1"),  # letras omitidas: (be)cause -> because
    (r"\b(?:xxx|yyy|www)\b", " "),  # habla ininteligible
    (r"[<>+^/\"]", " "),  # signos sueltos del formato
    (r"\s+", " "),
)


def clean_chat_utterance(raw_line: str) -> str:
    """Convierte una línea *PAR: de CHAT en texto como el de una transcripción."""
    text = raw_line
    for pattern, replacement in CHAT_CLEANING_RULES:
        text = re.sub(pattern, replacement, text)
    text = text.strip()
    if text and text[-1] not in ".?!":
        text += "."
    return text


def read_participant_info(lines: list[str]) -> tuple[str, str, str]:
    """Lee edad, sexo y grupo de la línea @ID del participante (PAR)."""
    for line in lines:
        if line.startswith("@ID:") and "|PAR|" in line:
            fields = line.split("|")
            age = fields[3].split(";")[0] if len(fields) > 3 else ""
            sex = fields[4] if len(fields) > 4 else ""
            group = fields[5] if len(fields) > 5 else ""
            return age, sex, group
    return "", "", ""


def read_participant_speech(lines: list[str]) -> str:
    """Junta todo lo que dijo el participante (líneas *PAR: y su continuación)."""
    utterances: list[str] = []
    current: list[str] = []
    for line in lines:
        if line.startswith("*PAR:"):
            if current:
                utterances.append(" ".join(current))
            current = [line[len("*PAR:") :]]
        elif line.startswith("\t") and current:
            current.append(line.strip())  # la frase sigue en la línea siguiente
        else:
            if current:
                utterances.append(" ".join(current))
            current = []
    if current:
        utterances.append(" ".join(current))
    return " ".join(clean_chat_utterance(utterance) for utterance in utterances if utterance.strip())


def label_for_group(group: str) -> int | None:
    normalized = group.strip().lower()
    if normalized in DECLINE_GROUPS:
        return 1
    if normalized in CONTROL_GROUPS:
        return 0
    return None  # grupo desconocido: se descarta


def convert_folder(input_folder: Path) -> list[dict[str, object]]:
    rows = []
    for chat_file in sorted(input_folder.rglob("*.cha")):
        lines = chat_file.read_text(encoding="utf-8", errors="replace").splitlines()
        age, sex, group = read_participant_info(lines)
        label = label_for_group(group)
        if label is None:
            continue
        # En Pitt los archivos se llaman "001-0.cha": persona 001, sesión 0.
        participant_id, _, session = chat_file.stem.partition("-")
        rows.append(
            {
                "sample_id": chat_file.stem,
                "participant_id": participant_id,
                "session": session or "0",
                "age": age,
                "sex": sex,
                "group": "deterioro" if label == 1 else "control",
                "label": label,
                "language": "en",
                "transcript": read_participant_speech(lines),
                "source": "dementiabank-pitt",
                "channel": "manual",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Carpeta con archivos .cha")
    parser.add_argument("--output", type=Path, default=Path("data/dementiabank.csv"))
    arguments = parser.parse_args()

    rows = convert_folder(arguments.input)
    if not rows:
        raise SystemExit(f"No se encontraron archivos .cha con grupo conocido en {arguments.input}")

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Listo: {len(rows)} transcripciones en {arguments.output}")


if __name__ == "__main__":
    main()

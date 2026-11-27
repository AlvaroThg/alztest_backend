"""Genera un dataset sintético de descripciones de la lámina "Cookie Theft".

Para qué sirve
--------------
DementiaBank (TalkBank) es la fuente clínica de referencia, pero pedir acceso
lleva tiempo y sus datos están en inglés. Este script crea un dataset de
reemplazo, en español, para poder entrenar y probar todo el sistema de punta
a punta mientras tanto.

Lo que este dataset NO es
-------------------------
No son personas reales ni diagnósticos reales. Las descripciones se arman
con plantillas y con reglas que imitan lo que la investigación publicada
encontró en el habla de personas con deterioro cognitivo. Un modelo
entrenado con estos datos sirve para demostrar el producto, no para tomar
decisiones de salud. Ver data/DATASHEET.md.

Qué patrones imita (y de dónde salen)
-------------------------------------
* Nombran menos elementos de la imagen (Croisile et al., 1996; Giles et al., 1996).
* Usan más palabras vacías y pronombres sin referente: "la cosa esa",
  "ella", "ahí" (Nicholas et al., 1985; Fraser et al., 2016).
* Más muletillas, repeticiones y frases del tipo "¿cómo se llama?"
  (Fraser et al., 2016; Boschi et al., 2017).
* Frases más cortas y fragmentadas, y menos variedad de palabras
  (Ahmed et al., 2013; Fraser et al., 2016).
* Vuelven a contar algo que ya dijeron (perseveración).

Para que el problema no sea artificialmente fácil, cada persona tiene un
"estilo" propio que no depende del grupo: hay personas sanas que dudan
mucho o hablan poco, y personas con deterioro leve que describen bien.

Uso
---
    python -m training.generate_synthetic_dataset
    python -m training.generate_synthetic_dataset --participants 300 --seed 7
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_OUTPUT = Path("data/alztest_synthetic_es_v1.csv")

# Hechos de la escena. Cada hecho tiene varias formas de decirse para que
# las descripciones no sean todas iguales.
SCENE_FACTS: dict[str, tuple[str, ...]] = {
    "boy_takes_cookies": (
        "El niño está sacando galletas del frasco",
        "Un chico agarra galletitas de un tarro",
        "El nene mete la mano en el frasco de las galletas",
        "El muchacho está robando galletas",
    ),
    "boy_on_stool": (
        "El niño está parado arriba de un banquito",
        "El chico se subió a un taburete para llegar",
        "El nene está trepado en un banco",
    ),
    "stool_falls": (
        "El banquito se está por caer",
        "El taburete se está cayendo",
        "El banco se inclina y el chico se va a caer",
    ),
    "cupboard": (
        "Las galletas están guardadas en el armario de arriba",
        "El frasco está en la alacena",
        "El armario está abierto",
    ),
    "girl_asks": (
        "La niña le pide una galleta",
        "La nena estira la mano para que le den una",
        "La chica le hace señas para que no haga ruido",
        "La hermanita espera abajo con la mano levantada",
    ),
    "woman_dishes": (
        "La mujer está lavando los platos",
        "La madre seca un plato",
        "La señora está secando la vajilla",
    ),
    "cloth": (
        "Tiene un trapo en la mano",
        "Está secando con un repasador",
    ),
    "sink_overflows": (
        "El agua se rebalsa del fregadero",
        "La pileta está desbordando y cae agua al piso",
        "Dejó la canilla abierta y el agua se derrama",
    ),
    "woman_distracted": (
        "La señora no se da cuenta de nada",
        "La mamá está distraída mirando para afuera",
        "La mujer está como en otro mundo",
    ),
    "window": (
        "Atrás hay una ventana con cortinas",
        "Por la ventana se ve el jardín",
        "Las cortinas de la ventana están abiertas",
    ),
    "kitchen": (
        "Es una cocina",
        "Todo pasa en la cocina de una casa",
    ),
    "dishes_on_counter": (
        "Sobre la mesada quedan dos tazas y un plato",
        "Hay platos limpios al lado de la pileta",
    ),
    "outside": (
        "Afuera se ve el pasto y unos árboles",
        "Parece que es de día porque entra mucha luz",
    ),
    "floor_wet": (
        "El piso se está mojando",
        "La señora está pisando el agua y no se da cuenta",
    ),
}

CONNECTORS = ("", "", "Y", "Además", "También", "Mientras tanto", "Y después", "Bueno")

# Cómo se vuelve vaga una frase: el nombre preciso se cambia por algo genérico.
VAGUE_REPLACEMENTS: dict[str, tuple[str, ...]] = {
    "el niño": ("él", "el chico ese", "ese"),
    "el chico": ("él", "ese"),
    "el nene": ("él",),
    "la niña": ("ella", "la otra"),
    "la nena": ("ella",),
    "la mujer": ("ella", "la señora esa"),
    "la señora": ("ella",),
    "la madre": ("ella",),
    "galletas": ("cosas", "eso"),
    "galletitas": ("cosas",),
    "el frasco": ("la cosa esa", "eso"),
    "un tarro": ("una cosa",),
    "el banquito": ("la cosa", "eso"),
    "un banquito": ("una cosa",),
    "un taburete": ("algo",),
    "un banco": ("algo",),
    "el fregadero": ("ahí",),
    "la pileta": ("eso",),
    "los platos": ("las cosas",),
    "un plato": ("algo",),
    "la ventana": ("ahí",),
    "el armario": ("arriba",),
    "la alacena": ("ahí arriba",),
}

FILLERS = ("eh", "eh", "mmm", "ehh", "em")
WORD_FINDING_PHRASES = ("¿cómo se llama?", "no me sale la palabra", "no me acuerdo cómo se dice", "¿cómo se dice?")
OFF_TOPIC_COMMENTS = (
    "No sé qué más",
    "Es una casa linda",
    "Mi mamá también hacía galletas",
    "Qué más puedo decir",
    "No veo bien",
    "Es un dibujo viejo",
)


@dataclass(frozen=True)
class SpeakerStyle:
    """Rasgos de una persona que no dependen de su grupo."""

    talkativeness: float  # 0 = muy escueta, 1 = muy detallista
    hesitancy: float  # 0 = muy segura, 1 = duda mucho al hablar


@dataclass(frozen=True)
class Participant:
    participant_id: str
    group: str  # "control" o "deterioro"
    severity: float  # 0 = sin deterioro ... 1 = deterioro marcado
    age: int
    sex: str
    style: SpeakerStyle


def create_participant(index: int, group: str, rng: random.Random) -> Participant:
    """Crea una persona sintética con edad, sexo, grado de deterioro y estilo."""
    if group == "control":
        severity = rng.betavariate(1.5, 9)  # casi siempre cerca de 0
        age = round(rng.gauss(62, 10))
    else:
        severity = rng.betavariate(3, 3)  # desde muy leve hasta marcado
        age = round(rng.gauss(71, 8))

    return Participant(
        participant_id=f"P{index:04d}",
        group=group,
        severity=severity,
        age=min(90, max(40, age)),
        sex=rng.choice(("female", "female", "female", "male", "male")),
        style=SpeakerStyle(talkativeness=rng.random(), hesitancy=rng.betavariate(2, 5)),
    )


def make_sentence_vague(sentence: str, chance: float, rng: random.Random) -> str:
    """Con probabilidad `chance`, cambia cada nombre preciso por uno vago."""
    for precise, vague_options in VAGUE_REPLACEMENTS.items():
        pattern = re.compile(rf"\b{re.escape(precise)}\b", flags=re.IGNORECASE)
        if pattern.search(sentence) and rng.random() < chance:
            sentence = pattern.sub(rng.choice(vague_options), sentence, count=1)
    return sentence


def add_hesitations(words: list[str], filler_rate: float, repetition_rate: float, rng: random.Random) -> list[str]:
    """Agrega muletillas y repeticiones entre las palabras."""
    result: list[str] = []
    for word in words:
        if rng.random() < filler_rate:
            result.append(rng.choice(FILLERS) + ",")
        result.append(word)
        if rng.random() < repetition_rate:
            result.append(word)
    return result


def fragment_sentence(words: list[str], rng: random.Random) -> list[list[str]]:
    """Parte una frase en pedazos cortos de 1 a 3 palabras ("El niño. Arriba. Se cae.")."""
    fragments = []
    position = 0
    while position < len(words):
        size = rng.randint(1, 3)
        fragments.append(words[position : position + size])
        position += size
    return fragments


def describe_picture(participant: Participant, rng: random.Random) -> str:
    """Escribe una descripción de la lámina como la diría esta persona."""
    severity = min(1.0, max(0.0, participant.severity + rng.gauss(0, 0.08)))
    style = participant.style

    # 1. Qué hechos de la escena cuenta.
    mention_chance = 0.55 + 0.4 * style.talkativeness - 0.45 * severity + rng.gauss(0, 0.08)
    mention_chance = min(0.97, max(0.12, mention_chance))
    told_facts = [fact for fact in SCENE_FACTS if rng.random() < mention_chance]
    if not told_facts:
        told_facts = [rng.choice(list(SCENE_FACTS))]
    rng.shuffle(told_facts)

    # 2. Cómo lo cuenta.
    vague_chance = 0.05 + 0.6 * severity
    filler_rate = 0.01 + 0.08 * style.hesitancy + 0.10 * severity
    repetition_rate = 0.003 + 0.04 * severity
    fragment_chance = 0.03 + 0.5 * severity
    repeat_fact_chance = 0.03 + 0.35 * severity
    word_finding_chance = 0.04 + 0.12 * style.hesitancy + 0.5 * severity
    off_topic_chance = 0.04 + 0.4 * severity

    sentences: list[str] = []
    for fact in told_facts:
        repetitions = 2 if rng.random() < repeat_fact_chance else 1
        for _ in range(repetitions):
            sentence = rng.choice(SCENE_FACTS[fact])
            sentence = make_sentence_vague(sentence, vague_chance, rng)
            connector = rng.choice(CONNECTORS)
            if connector:
                sentence = f"{connector} {sentence[0].lower()}{sentence[1:]}"

            words = add_hesitations(sentence.split(), filler_rate, repetition_rate, rng)
            if rng.random() < fragment_chance:
                sentences.extend(" ".join(part) for part in fragment_sentence(words, rng))
            else:
                sentences.append(" ".join(words))

        if rng.random() < word_finding_chance:
            sentences.append(rng.choice(WORD_FINDING_PHRASES))

    while rng.random() < off_topic_chance:
        sentences.append(rng.choice(OFF_TOPIC_COMMENTS))
        off_topic_chance *= 0.5

    return finish_text(sentences)


def finish_text(sentences: list[str]) -> str:
    """Une las frases con mayúscula inicial y punto final, como una transcripción."""
    finished = []
    for sentence in sentences:
        sentence = sentence.strip().rstrip(",")
        if not sentence:
            continue
        sentence = sentence[0].upper() + sentence[1:]
        if sentence[-1] not in ".?!":
            sentence += "."
        finished.append(sentence)
    return " ".join(finished)


def generate_rows(participant_count: int, decline_share: float, seed: int) -> list[dict[str, object]]:
    """Crea todas las filas del dataset (una por descripción)."""
    rng = random.Random(seed)
    rows: list[dict[str, object]] = []

    for index in range(1, participant_count + 1):
        group = "deterioro" if rng.random() < decline_share else "control"
        participant = create_participant(index, group, rng)

        # Como en DementiaBank, algunas personas tienen más de una sesión.
        session_count = rng.choice((1, 1, 2, 2, 3))
        for session in range(1, session_count + 1):
            rows.append(
                {
                    "sample_id": f"{participant.participant_id}-S{session}",
                    "participant_id": participant.participant_id,
                    "session": session,
                    "age": min(90, participant.age + session - 1),
                    "sex": participant.sex,
                    "group": participant.group,
                    "label": 1 if participant.group == "deterioro" else 0,
                    "language": "es",
                    "transcript": describe_picture(participant, rng),
                    "source": "synthetic-v1",
                }
            )
    return rows


def write_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--participants", type=int, default=320, help="Cantidad de personas sintéticas.")
    parser.add_argument("--decline-share", type=float, default=0.45, help="Proporción con deterioro (0 a 1).")
    parser.add_argument("--seed", type=int, default=2026, help="Semilla, para poder repetir exactamente el dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()

    rows = generate_rows(arguments.participants, arguments.decline_share, arguments.seed)
    write_csv(rows, arguments.output)

    decline_rows = sum(1 for row in rows if row["label"] == 1)
    print(f"Listo: {len(rows)} descripciones de {arguments.participants} personas en {arguments.output}")
    print(f"  con deterioro: {decline_rows}  ·  control: {len(rows) - decline_rows}")


if __name__ == "__main__":
    main()

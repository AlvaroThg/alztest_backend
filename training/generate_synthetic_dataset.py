"""Genera un dataset sintético de descripciones de la lámina "Cookie Theft" (versión 2).

Para qué sirve
--------------
DementiaBank (TalkBank) es la fuente clínica de referencia, pero pedir acceso
lleva tiempo y sus datos están en inglés. Este script crea un dataset de
reemplazo, en español, para entrenar y probar el sistema de punta a punta.

Lo que este dataset NO es
-------------------------
No son personas reales ni diagnósticos reales. Un modelo entrenado con estos
datos sirve para demostrar el producto, no para tomar decisiones de salud.
Ver data/DATASHEET.md.

Qué cambió respecto de la versión 1 (y por qué)
-----------------------------------------------
La v1 armaba frases de 2 a 10 palabras. El habla real transcripta por
Whisper tiene frases mucho más largas, y el modelo daba resultados extremos
con habla real. Además, varias diferencias entre grupos no se parecían a lo
publicado. La v2 se calibra contra objetivos con fuente
(training/realism_targets.json) y se verifica con training/check_realism.py:

* Largo de cada descripción: distribución publicada para DementiaBank
  (Fraser et al., 2016: control 114,4 ± 59,5 palabras; AD 104,3 ± 59,0).
* Tamaño de las diferencias entre grupos: moderado, como en Fraser et al.
  (2016, Tabla 2), con mucha variación entre personas del mismo grupo.
* El habla con deterioro "rellena" con contenido vacío: pronombres, frases
  sin información, volver a contar lo mismo (Nicholas et al., 1985; revisión
  de Mueller et al., 2018).
* Edad y sexo de cada grupo como en DementiaBank (Fraser et al., 2016, Tabla 1).
* El texto sale con el estilo de Whisper: frases largas unidas con comas.
  Como las señales ya no dependen de la puntuación, esto es solo estética.

Uso
---
    python -m training.generate_synthetic_dataset
    python -m training.check_realism --dataset data/alztest_synthetic_es_v2.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from app.ml.dataset_contract import COLUMNS

DEFAULT_OUTPUT = Path("data/alztest_synthetic_es_v2.csv")
SOURCE_NAME = "synthetic-v2"


# ---------------------------------------------------------------------------
# Parámetros de calibración
# ---------------------------------------------------------------------------
# Se ajustaron corriendo training/check_realism.py hasta cumplir los objetivos.
# "Con deterioro" se mide como `severity`, de 0 (nada) a 1 (marcado).


@dataclass(frozen=True)
class GeneratorParameters:
    # Largo (palabras sin muletillas). Fraser et al. (2016), p. 410.
    control_mean_words: float = 114.4
    control_sd_words: float = 59.5
    decline_mean_words: float = 104.3
    decline_sd_words: float = 59.0
    session_length_noise: float = 0.25  # variación del largo entre sesiones de la misma persona
    minimum_words: int = 22
    length_overshoot: int = 6  # el último pedazo agregado se pasa del objetivo, en promedio, unas 6 palabras

    # Qué elementos de la escena se nombran (logit de la probabilidad).
    mention_base: float = 0.35
    mention_per_log_length: float = 1.1  # descripciones más largas nombran más cosas
    mention_style: float = 0.9  # personas más o menos detallistas, en cualquier grupo
    mention_severity: float = 1.9

    # Qué parte del relleno es "vacío" (sin información) en lugar de detalles.
    empty_base: float = 0.12
    empty_style: float = 0.10
    empty_severity: float = 0.65

    # Cambiar el nombre por un pronombre ("él", "ella") después de nombrar a alguien.
    pronoun_base: float = 0.25
    pronoun_style: float = 0.20
    pronoun_severity: float = 0.25

    # Cambiar un nombre preciso por uno vago ("la cosa esa").
    vague_base: float = 0.03
    vague_severity: float = 0.12

    # Muletillas: probabilidad por palabra.
    filler_base: float = 0.015
    filler_style: float = 0.05
    filler_severity: float = 0.025
    # SUPUESTO: parte de las muletillas que Whisper conserva aun pidiéndole
    # que no limpie el habla. No encontramos un valor publicado.
    asr_filler_keep: float = 0.7

    # Repetir la misma palabra dos veces seguidas: probabilidad por palabra.
    repetition_base: float = 0.004
    repetition_style: float = 0.008
    repetition_severity: float = 0.004

    # Frases como "¿cómo se llama?": probabilidad por cada hecho contado.
    word_finding_base: float = 0.02
    word_finding_style: float = 0.04
    word_finding_severity: float = 0.15

    # Volver a contar un hecho ya contado: probabilidad por cada relleno.
    retell_base: float = 0.08
    retell_severity: float = 0.25


PARAMETERS = GeneratorParameters()


# ---------------------------------------------------------------------------
# Material para escribir
# ---------------------------------------------------------------------------

# Hechos de la escena. Cada uno tiene varias formas de decirse, con el estilo
# de una persona hablando (y de cómo lo escribe Whisper).
SCENE_FACTS: dict[str, tuple[str, ...]] = {
    "boy_takes_cookies": (
        "el niño está sacando galletas del frasco",
        "el chico está agarrando galletitas de un tarro que está arriba",
        "el nene mete la mano en el frasco de las galletas",
        "el muchachito está robando galletas a escondidas",
    ),
    "boy_on_stool": (
        "el niño está parado arriba de un banquito",
        "el chico se subió a un taburete para llegar más alto",
        "el nene está trepado en un banco de madera",
    ),
    "stool_falls": (
        "el banquito se está por caer",
        "el taburete se está inclinando y se va a caer",
        "el banco se está volcando y el chico se va a golpear",
    ),
    "cupboard": (
        "las galletas están guardadas en el armario de arriba",
        "el frasco está en la alacena que tiene la puerta abierta",
        "el armario de arriba quedó abierto",
    ),
    "girl_asks": (
        "la niña le pide una galleta con la mano levantada",
        "la nena estira la mano para que le den una",
        "la chica le hace señas para que no haga ruido",
        "la hermanita espera abajo y se ríe",
    ),
    "woman_dishes": (
        "la mujer está lavando los platos",
        "la madre está secando un plato",
        "la señora está secando la vajilla",
    ),
    "cloth": (
        "tiene un trapo en la mano",
        "está secando con un repasador",
    ),
    "sink_overflows": (
        "el agua se está rebalsando del fregadero",
        "la pileta está desbordando y cae agua al piso",
        "dejó la canilla abierta y el agua se derrama por todos lados",
    ),
    "woman_distracted": (
        "la señora no se da cuenta de nada",
        "la mamá está distraída mirando para afuera",
        "la mujer está como en otro mundo",
    ),
    "window": (
        "atrás hay una ventana con cortinas",
        "por la ventana se ve el jardín",
        "las cortinas de la ventana están corridas",
    ),
    "kitchen": (
        "es una cocina",
        "todo esto pasa en la cocina de una casa",
    ),
    "dishes_on_counter": (
        "sobre la mesada quedan dos tazas y un plato",
        "hay platos limpios al lado de la pileta",
    ),
}

# Relleno con información (detalles de la escena que no son los elementos clave).
# A propósito no nombran ningún elemento clave: así, cuántos elementos se
# nombran depende de la persona y no de cuánto relleno le tocó.
ELABORATIONS: tuple[str, ...] = (
    "tiene puesta una remera y pantalones cortos",
    "lleva zapatillas y medias blancas",
    "tiene un vestido largo y un delantal",
    "afuera se ve un camino, pasto y unos arbustos",
    "a lo lejos hay árboles y otra casa",
    "parece una escena de una casa de hace muchos años",
    "las puertas de abajo del mueble están cerradas",
    "el piso tiene baldosas grandes",
    "tiene el pelo corto y una pollera",
    "el muchachito está en puntas de pie",
    "es una situación bastante graciosa",
    "seguro que se va a enojar cuando vea el desastre",
    "los chicos aprovechan que nadie los mira",
    "entra mucha luz porque es de día",
    "el dibujo está hecho en blanco y negro",
    "la casa parece ordenada y limpia",
    "se nota que están en verano",
    "la escena pasa toda al mismo tiempo",
    "da la impresión de que nadie está prestando atención",
    "hay un mueble grande con cajones",
)

# Relleno sin información: señala sin nombrar (Nicholas et al., 1985).
EMPTY_UTTERANCES: tuple[str, ...] = (
    "y bueno, eso es lo que hay",
    "ahí está eso",
    "y él está ahí con eso",
    "ella está haciendo algo ahí",
    "hay una cosa ahí arriba",
    "y eso, no sé",
    "no sé qué más hay",
    "y ahí está la cosa esa",
    "están haciendo cosas",
    "y eso es todo lo que veo",
    "y la otra también está ahí",
    "eso, eso está ahí",
    "y él agarra algo de ahí",
    "ella está con eso",
    "es lo que se ve",
    "mi abuela tenía una casa parecida",
    "es un dibujo viejo",
    "no veo bien",
)

WORD_FINDING_PHRASES = (
    "¿cómo se llama?",
    "no me sale la palabra",
    "no me acuerdo cómo se dice",
    "¿cómo se dice?",
    "eso que se usa para, no me sale",
)
FILLERS = ("eh", "eh", "mmm", "ehh", "em")

# Nombre -> pronombre. Solo se cambia después de haber nombrado a la persona.
PRONOUN_REPLACEMENTS: dict[str, str] = {
    "el niño": "él",
    "el chico": "él",
    "el nene": "él",
    "el muchachito": "él",
    "la niña": "ella",
    "la nena": "ella",
    "la chica": "ella",
    "la hermanita": "ella",
    "la mujer": "ella",
    "la madre": "ella",
    "la señora": "ella",
    "la mamá": "ella",
}

# Nombre preciso -> forma vaga.
VAGUE_REPLACEMENTS: dict[str, tuple[str, ...]] = {
    "galletas": ("cosas", "eso"),
    "galletitas": ("cosas",),
    "el frasco": ("la cosa esa", "eso"),
    "un tarro": ("una cosa",),
    "un banquito": ("una cosa",),
    "un taburete": ("algo",),
    "un banco": ("algo",),
    "el banquito": ("eso",),
    "el fregadero": ("ahí",),
    "la pileta": ("eso",),
    "los platos": ("las cosas",),
    "un plato": ("algo",),
    "la ventana": ("ahí",),
    "el armario": ("arriba",),
    "la alacena": ("ahí arriba",),
}

CONNECTORS = ("", "", "", "y", "y", "también", "y después", "además", "y acá")


# ---------------------------------------------------------------------------
# Personas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpeakerStyle:
    """Rasgos de una persona que no dependen de su grupo (todos centrados en 0)."""

    length_factor: float  # multiplica el largo típico de su grupo
    detail: float  # nombra más (+) o menos (-) cosas de la escena
    emptiness: float  # rellena más (+) o menos (-) con frases vacías
    pronouns: float
    hesitancy: float  # 0 a 1
    repetition: float  # 0 a 1


@dataclass(frozen=True)
class Participant:
    participant_id: str
    group: str  # "control" o "deterioro"
    severity: float  # 0 = sin deterioro ... 1 = deterioro marcado
    age: int
    sex: str
    style: SpeakerStyle


def lognormal_parameters(mean: float, sd: float) -> tuple[float, float]:
    """mu y sigma de una lognormal con ese promedio y desvío (el largo real es asimétrico)."""
    sigma_squared = math.log(1 + (sd / mean) ** 2)
    return math.log(mean) - sigma_squared / 2, math.sqrt(sigma_squared)


def create_participant(index: int, group: str, rng: random.Random, p: GeneratorParameters) -> Participant:
    """Crea una persona sintética.

    Edad y sexo como en DementiaBank (Fraser et al., 2016, Tabla 1):
    AD 71,8 ± 8,5 años, 82 de 240 varones; control 65,2 ± 7,8 años, 82 de 233 varones.
    """
    if group == "control":
        severity = 0.0
        age = rng.gauss(65.2, 7.8)
        male_share = 82 / 233
        mean_words, sd_words = p.control_mean_words, p.control_sd_words
    else:
        severity = rng.betavariate(2, 2)  # desde muy leve hasta marcado
        age = rng.gauss(71.8, 8.5)
        male_share = 82 / 240
        mean_words, sd_words = p.decline_mean_words, p.decline_sd_words

    mu, sigma = lognormal_parameters(mean_words, sd_words)
    # La variación del largo se reparte entre personas y entre sesiones.
    person_sigma = math.sqrt(max(sigma**2 - p.session_length_noise**2, 0.01))
    length_factor = math.exp(rng.gauss(mu, person_sigma)) / mean_words

    return Participant(
        participant_id=f"S{index:04d}",
        group=group,
        severity=severity,
        age=int(min(95, max(40, round(age)))),
        sex="male" if rng.random() < male_share else "female",
        style=SpeakerStyle(
            length_factor=length_factor,
            detail=rng.gauss(0, 1),
            emptiness=rng.gauss(0, 1),
            pronouns=rng.gauss(0, 1),
            hesitancy=rng.betavariate(2, 4),
            repetition=rng.betavariate(1.5, 5),
        ),
    )


# ---------------------------------------------------------------------------
# Escribir una descripción
# ---------------------------------------------------------------------------


def logistic(value: float) -> float:
    return 1 / (1 + math.exp(-value))


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return min(high, max(low, value))


def count_words(text: str) -> int:
    return len(re.findall(r"[a-záéíóúüñ]+", text.lower()))


def replace_once(sentence: str, precise: str, replacement: str) -> str:
    pattern = re.compile(rf"\b{re.escape(precise)}\b", flags=re.IGNORECASE)
    return pattern.sub(replacement, sentence, count=1)


def apply_pronouns(sentence: str, already_named: set[str], chance: float, rng: random.Random) -> str:
    """Cambia "la señora" por "ella" si ya se la nombró antes (y con cierta probabilidad)."""
    for precise, pronoun in PRONOUN_REPLACEMENTS.items():
        if re.search(rf"\b{re.escape(precise)}\b", sentence, flags=re.IGNORECASE):
            if pronoun in already_named and rng.random() < chance:
                sentence = replace_once(sentence, precise, pronoun)
            already_named.add(pronoun)
    return sentence


def apply_vagueness(sentence: str, chance: float, rng: random.Random) -> str:
    for precise, options in VAGUE_REPLACEMENTS.items():
        if re.search(rf"\b{re.escape(precise)}\b", sentence, flags=re.IGNORECASE) and rng.random() < chance:
            sentence = replace_once(sentence, precise, rng.choice(options))
    return sentence


def add_disfluencies(
    words: list[str], filler_rate: float, repetition_rate: float, filler_keep: float, rng: random.Random
) -> list[str]:
    """Agrega muletillas (solo las que Whisper conservaría) y repeticiones entre las palabras."""
    result: list[str] = []
    for word in words:
        if rng.random() < filler_rate and rng.random() < filler_keep:
            result.append(rng.choice(FILLERS) + ",")
        result.append(word)
        if rng.random() < repetition_rate and word[-1].isalpha():
            result.append(word)
    return result


def describe_picture(participant: Participant, rng: random.Random, p: GeneratorParameters = PARAMETERS) -> str:
    """Escribe una descripción de la lámina como la diría esta persona."""
    style = participant.style
    severity = clamp(participant.severity + rng.gauss(0, 0.05)) if participant.severity > 0 else 0.0
    target_words = max(
        p.minimum_words,
        round(
            (p.control_mean_words if participant.group == "control" else p.decline_mean_words)
            * style.length_factor
            * math.exp(rng.gauss(0, p.session_length_noise))
        ),
    )

    # 1. Qué hechos de la escena cuenta (más si habla más, menos con deterioro).
    mention_logit = (
        p.mention_base
        + p.mention_per_log_length * math.log(target_words / 110)
        + p.mention_style * style.detail * 0.5
        - p.mention_severity * severity
    )
    told_facts = [fact for fact in SCENE_FACTS if rng.random() < logistic(mention_logit + rng.gauss(0, 0.6))]
    if not told_facts:
        told_facts = [rng.choice(list(SCENE_FACTS))]
    rng.shuffle(told_facts)

    # 2. Cómo lo cuenta.
    empty_share = clamp(p.empty_base + p.empty_style * style.emptiness + p.empty_severity * severity, 0.0, 0.95)
    pronoun_chance = clamp(p.pronoun_base + p.pronoun_style * style.pronouns + p.pronoun_severity * severity)
    vague_chance = clamp(p.vague_base + p.vague_severity * severity)
    filler_rate = clamp(p.filler_base + p.filler_style * style.hesitancy + p.filler_severity * severity)
    repetition_rate = clamp(
        p.repetition_base + p.repetition_style * style.repetition + p.repetition_severity * severity
    )
    word_finding_chance = clamp(
        p.word_finding_base + p.word_finding_style * style.hesitancy + p.word_finding_severity * severity
    )
    retell_chance = clamp(p.retell_base + p.retell_severity * severity)

    units: list[str] = []

    def add_unit(text: str) -> None:
        """Agrega un pedazo con su conector ("y", "también"...), que también cuenta como palabra."""
        units.append(f"{rng.choice(CONNECTORS)} {text}".strip())

    for fact in told_facts:
        add_unit(rng.choice(SCENE_FACTS[fact]))
        if rng.random() < word_finding_chance:
            units.append(rng.choice(WORD_FINDING_PHRASES))

    # 3. Rellena hasta su largo: con detalles, con frases vacías o volviendo a contar.
    unused_elaborations = list(ELABORATIONS)
    rng.shuffle(unused_elaborations)
    # El último pedazo se pasa un poco del objetivo: se compensa con `length_overshoot`.
    while count_words(" ".join(units)) < target_words - p.length_overshoot:
        draw = rng.random()
        if draw < retell_chance:
            add_unit(rng.choice(SCENE_FACTS[rng.choice(told_facts)]))
        elif draw < retell_chance + (1 - retell_chance) * empty_share or not unused_elaborations:
            add_unit(rng.choice(EMPTY_UTTERANCES))
        else:
            add_unit(unused_elaborations.pop())

    # 4. Pronombres, palabras vagas y disfluencias.
    already_named: set[str] = set()
    finished_units = []
    for unit in units:
        unit = apply_pronouns(unit, already_named, pronoun_chance, rng)
        unit = apply_vagueness(unit, vague_chance, rng)
        words = add_disfluencies(unit.split(), filler_rate, repetition_rate, p.asr_filler_keep, rng)
        finished_units.append(" ".join(words))

    return render_like_whisper(finished_units, rng)


def render_like_whisper(units: list[str], rng: random.Random) -> str:
    """Une los pedazos como lo haría Whisper: frases largas, comas y mayúscula inicial."""
    sentences, current = [], []
    for unit in units:
        current.append(unit.rstrip(","))
        if rng.random() < 0.4 or unit.endswith("?"):
            sentences.append(", ".join(current))
            current = []
    if current:
        sentences.append(", ".join(current))

    finished = []
    for sentence in sentences:
        sentence = sentence.strip()
        sentence = sentence[0].upper() + sentence[1:]
        if sentence[-1] not in ".?!":
            sentence += "."
        finished.append(sentence)
    return " ".join(finished)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def generate_rows(
    participant_count: int, decline_share: float, seed: int, p: GeneratorParameters = PARAMETERS
) -> list[dict[str, object]]:
    """Crea todas las filas del dataset (una por descripción), con las columnas del contrato."""
    rng = random.Random(seed)
    rows: list[dict[str, object]] = []

    for index in range(1, participant_count + 1):
        group = "deterioro" if rng.random() < decline_share else "control"
        participant = create_participant(index, group, rng, p)

        # Como en DementiaBank, algunas personas tienen más de una sesión
        # (Sirts et al., 2017, Tabla 4: 1,5 sesiones por persona con AD y 2,5 por control).
        session_count = rng.choice((1, 1, 2, 2)) if group == "deterioro" else rng.choice((1, 2, 2, 3, 4))
        for session in range(1, session_count + 1):
            rows.append(
                {
                    "sample_id": f"{participant.participant_id}-S{session}",
                    "participant_id": participant.participant_id,
                    "session": session,
                    "age": min(95, participant.age + session - 1),
                    "sex": participant.sex,
                    "group": participant.group,
                    "label": 1 if participant.group == "deterioro" else 0,
                    "language": "es",
                    "transcript": describe_picture(participant, rng, p),
                    "source": SOURCE_NAME,
                    "channel": "synthetic",
                }
            )
    return rows


def write_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--participants", type=int, default=800, help="Cantidad de personas sintéticas.")
    parser.add_argument("--decline-share", type=float, default=0.6, help="Proporción de PERSONAS con deterioro (0 a 1). Con 0,6 las descripciones quedan mitad y mitad, porque los controles tienen más sesiones.")
    parser.add_argument("--seed", type=int, default=2026, help="Semilla, para poder repetir exactamente el dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()

    rows = generate_rows(arguments.participants, arguments.decline_share, arguments.seed)
    write_csv(rows, arguments.output)

    decline_rows = sum(1 for row in rows if row["label"] == 1)
    print(f"Listo: {len(rows)} descripciones de {arguments.participants} personas en {arguments.output}")
    print(f"  con deterioro: {decline_rows}  ·  control: {len(rows) - decline_rows}")
    print(f"  parámetros: {asdict(PARAMETERS)}")


if __name__ == "__main__":
    main()

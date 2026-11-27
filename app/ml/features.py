"""Convierte una descripción (texto) en señales numéricas del lenguaje.

Este archivo es el corazón del análisis. Lo usan las dos partes del sistema:

* el entrenamiento (training/train_model.py), para aprender del dataset, y
* la API (app/services/screening_service.py), para analizar a una persona.

Que ambos usen exactamente la misma función es importante: si el modelo
aprende con una forma de medir y después se lo usa con otra, los resultados
dejan de tener sentido. (El modelo anterior tenía ese problema con las
pausas: se contaban con marcas especiales del corpus que nunca aparecen en
una transcripción real).

Regla de oro: ninguna señal depende de la PUNTUACIÓN. Los puntos y comas los
pone quien transcribe: Whisper en la prueba por voz, la persona en la prueba
escrita y un transcriptor humano en DementiaBank. Cada uno puntúa distinto,
así que una señal basada en puntos mediría al transcriptor y no a la persona.
(Eso le pasó a la señal «largo de las frases», que se quitó en la versión 2).
Por eso todo se calcula sobre la lista de palabras, ya sin signos.

Cada señal tiene respaldo en la literatura sobre lenguaje y deterioro
cognitivo. Las referencias están en docs/COMO-FUNCIONA.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ml.lexicon import Lexicon, PictureDetail, get_lexicon

# Una palabra = una secuencia de letras (incluye tildes, ü y ñ).
WORD_PATTERN = re.compile(r"[a-záéíóúüñ']+")

# Ventana de la "variedad de vocabulario" (MATTR, Covington y McFall, 2010).
# Medir la variedad en ventanas fijas evita que los textos largos parezcan
# más pobres solo por ser largos.
VOCABULARY_WINDOW = 25

# Por debajo de esta cantidad de palabras no hay suficiente lenguaje para
# medir nada con sentido: se le pide a la persona que lo intente de nuevo.
MINIMUM_WORDS_FOR_ANALYSIS = 20


@dataclass(frozen=True)
class FeatureInfo:
    """Describe una señal para las personas (no para la computadora)."""

    name: str
    label: str
    explanation: str
    group: str


# El orden de esta lista es el orden de las columnas del modelo.
FEATURES: tuple[FeatureInfo, ...] = (
    FeatureInfo(
        "vocabulary_variety",
        "Variedad de palabras",
        "Cuántas palabras distintas usás, en lugar de repetir las mismas.",
        "vocabulary",
    ),
    FeatureInfo(
        "content_word_ratio",
        "Palabras con contenido",
        "Qué parte de lo que decís son palabras que aportan información (cosas, acciones, cualidades).",
        "content",
    ),
    FeatureInfo(
        "pronoun_ratio",
        "Pronombres",
        "Qué tan seguido usás «él», «ella» o «eso» en lugar de nombrar las cosas.",
        "content",
    ),
    FeatureInfo(
        "vague_word_ratio",
        "Palabras vagas",
        "Qué tan seguido aparecen «cosa», «algo» o «ahí» en lugar del nombre preciso.",
        "content",
    ),
    FeatureInfo(
        "filler_ratio",
        "Muletillas",
        "Qué tan seguido aparecen «eh», «mmm» y otros sonidos de duda.",
        "fluency",
    ),
    FeatureInfo(
        "repetition_ratio",
        "Repeticiones",
        "Qué tan seguido se repite la misma palabra dos veces seguidas.",
        "fluency",
    ),
    FeatureInfo(
        "word_finding_per_100_words",
        "Palabras que no salen",
        "Cuántas veces aparecen frases como «¿cómo se llama?» o «no me sale».",
        "fluency",
    ),
    FeatureInfo(
        "picture_detail_coverage",
        "Detalles de la imagen",
        "Qué parte de los elementos clave de la escena mencionaste.",
        "content",
    ),
    FeatureInfo(
        "picture_details_per_100_words",
        "Eficiencia al describir",
        "Cuántos elementos clave nombrás por cada 100 palabras.",
        "content",
    ),
)

FEATURE_NAMES: tuple[str, ...] = tuple(feature.name for feature in FEATURES)


class TooLittleSpeechError(ValueError):
    """La descripción es demasiado corta para analizarla."""


def split_into_words(text: str) -> list[str]:
    """Pasa el texto a minúsculas y lo separa en palabras (los signos se descartan)."""
    return WORD_PATTERN.findall(text.lower())


def measure_vocabulary_variety(words: list[str], window: int = VOCABULARY_WINDOW) -> float:
    """Proporción de palabras distintas, promediada en ventanas de `window` palabras.

    Ejemplo: en una ventana de 25 palabras con 20 palabras distintas, la
    variedad es 20 / 25 = 0,8. Se calcula para cada ventana posible y se
    promedia. Si el texto es más corto que la ventana, se mide todo junto.
    """
    if not words:
        return 0.0
    if len(words) <= window:
        return len(set(words)) / len(words)

    window_scores = []
    for start in range(len(words) - window + 1):
        window_words = words[start : start + window]
        window_scores.append(len(set(window_words)) / window)
    return sum(window_scores) / len(window_scores)


def word_matches(word: str, pattern: str) -> bool:
    """True si `word` coincide con `pattern` ("galleta*" acepta cualquier final)."""
    if pattern.endswith("*"):
        return word.startswith(pattern[:-1])
    return word == pattern


def detail_is_mentioned(detail: PictureDetail, words: list[str]) -> bool:
    """True si alguna palabra del texto nombra ese elemento de la imagen."""
    return any(word_matches(word, pattern) for word in words for pattern in detail.words)


def count_mentioned_details(words: list[str], lexicon: Lexicon) -> int:
    """Cuántos elementos clave de la imagen aparecen en el texto."""
    return sum(1 for detail in lexicon.picture_details if detail_is_mentioned(detail, words))


def count_immediate_repetitions(words: list[str], lexicon: Lexicon) -> int:
    """Cuántas veces una palabra aparece dos veces seguidas ("el el niño").

    Las muletillas no cuentan ("eh eh" ya se mide como muletilla).
    """
    repetitions = 0
    for previous_word, current_word in zip(words, words[1:]):
        if current_word == previous_word and current_word not in lexicon.fillers:
            repetitions += 1
    return repetitions


def count_word_finding_phrases(words: list[str], lexicon: Lexicon) -> int:
    """Cuántas frases del tipo "¿cómo se llama?" aparecen, buscándolas entre las palabras.

    Se busca sobre las palabras (no sobre el texto) para que no importe cómo
    se haya puntuado: "¿Cómo se llama?", "cómo, se llama" y "como se llama"
    cuentan igual.
    """
    padded_text = f" {' '.join(words)} "
    return sum(
        padded_text.count(f" {' '.join(split_into_words(phrase))} ") for phrase in lexicon.word_finding_phrases
    )


def extract_features(text: str, language: str = "es") -> dict[str, float]:
    """Calcula todas las señales del lenguaje de una descripción.

    Devuelve un diccionario {nombre_de_la_señal: valor}. Lanza
    TooLittleSpeechError si el texto es demasiado corto para medir algo útil.
    Solo usa la lista de palabras: el resultado no cambia si cambia la
    puntuación del texto.
    """
    lexicon = get_lexicon(language)
    words = split_into_words(text)
    total_words = len(words)

    if total_words < MINIMUM_WORDS_FOR_ANALYSIS:
        raise TooLittleSpeechError(
            f"La descripción tiene {total_words} palabras y se necesitan al menos "
            f"{MINIMUM_WORDS_FOR_ANALYSIS}."
        )

    # Las muletillas se miden aparte y no cuentan como palabras "reales"
    # para la variedad de vocabulario ni para el contenido.
    spoken_words = [word for word in words if word not in lexicon.fillers]
    filler_count = total_words - len(spoken_words)
    mentioned_details = count_mentioned_details(spoken_words, lexicon)
    content_words = [word for word in spoken_words if word not in lexicon.function_words]

    return {
        "vocabulary_variety": measure_vocabulary_variety(spoken_words),
        "content_word_ratio": share(len(content_words), len(spoken_words)),
        "pronoun_ratio": share(count_in(spoken_words, lexicon.pronouns), len(spoken_words)),
        "vague_word_ratio": share(count_in(spoken_words, lexicon.vague_words), len(spoken_words)),
        "filler_ratio": share(filler_count, total_words),
        "repetition_ratio": share(count_immediate_repetitions(words, lexicon), total_words),
        "word_finding_per_100_words": 100 * share(count_word_finding_phrases(words, lexicon), total_words),
        "picture_detail_coverage": share(mentioned_details, len(lexicon.picture_details)),
        "picture_details_per_100_words": 100 * share(mentioned_details, total_words),
    }


def count_in(words: list[str], vocabulary: frozenset[str]) -> int:
    """Cuántas de las palabras pertenecen al vocabulario dado."""
    return sum(1 for word in words if word in vocabulary)


def share(part: int, whole: int) -> float:
    """part / whole, devolviendo 0 cuando whole es 0 (en vez de fallar)."""
    return part / whole if whole else 0.0

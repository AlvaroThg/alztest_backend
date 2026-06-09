from __future__ import annotations

import re
from functools import lru_cache

import spacy


@lru_cache(maxsize=1)
def _load_spacy_model() -> spacy.language.Language:
    return spacy.load("en_core_web_sm")


BULLET = re.compile(r"\x15[^\x15]*\x15")
BRACKET = re.compile(r"\[[^\]]*\]")
AMP = re.compile(r"&[-+=]?\w+")
PAUSE_PAREN = re.compile(r"\(\.{1,3}\)")
PAREN_LETTERS = re.compile(r"\(([A-Za-z]+)\)")
PLUS = re.compile(r"\+[<>^,/\".]*")
UNINTEL = re.compile(r"\b(?:xxx|yyy|www)\b")
ANGLE = re.compile(r"[<>]")


def _limpiar_texto(raw: str) -> str:
    t = BULLET.sub(" ", raw)
    t = BRACKET.sub(" ", t)
    t = AMP.sub(" ", t)
    t = PAUSE_PAREN.sub(" ", t)
    t = PAREN_LETTERS.sub(r"\1", t)
    t = PLUS.sub(" ", t)
    t = UNINTEL.sub(" ", t)
    t = ANGLE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def _contar_pausas(raw: str) -> int:
    return (
        len(re.findall(r"&-", raw))
        + len(PAUSE_PAREN.findall(raw))
        + len(re.findall(r"\[/\]", raw))
    )


def extract_ttr(text: str) -> float:
    texto = _limpiar_texto(text)
    nlp = _load_spacy_model()
    doc = nlp(texto)
    tokens = [t for t in doc if t.is_alpha]
    palabras = [t.text.lower() for t in tokens]
    n_pal = max(1, len(palabras))
    return len(set(palabras)) / n_pal


def extract_mlu(text: str) -> float:
    texto = _limpiar_texto(text)
    nlp = _load_spacy_model()
    doc = nlp(texto)
    tokens = [t for t in doc if t.is_alpha]
    palabras = [t.text.lower() for t in tokens]
    n_pal = max(1, len(palabras))
    n_interv = max(1, len(re.findall(r"[.!?]+", texto)))
    return n_pal / n_interv


def extract_pausas(text: str) -> int:
    return _contar_pausas(text)


def extract_densidad_semantica(text: str) -> float:
    texto = _limpiar_texto(text)
    nlp = _load_spacy_model()
    doc = nlp(texto)
    tokens = [t for t in doc if t.is_alpha]
    if not tokens:
        return 0.0
    n_cont = sum(1 for t in tokens if t.pos_ in ("NOUN", "PROPN", "VERB"))
    return n_cont / len(tokens)


def extract_all_features(text: str) -> dict[str, float | int]:
    return {
        "ttr": extract_ttr(text),
        "mlu": extract_mlu(text),
        "pausas": extract_pausas(text),
        "densidad_semantica": extract_densidad_semantica(text),
    }

from __future__ import annotations

import re
import string
from typing import Final

_FUNCTION_WORDS: Final[frozenset[str]] = frozenset({
    "a", "an", "the",
    "in", "on", "at", "to", "for", "with", "by", "from", "of", "about",
    "into", "through", "during", "before", "after", "above", "below",
    "between", "under", "over", "up", "down", "out", "off", "against",
    "without", "within", "along", "across", "behind", "beyond", "among",
    "and", "but", "or", "nor", "yet", "so", "although", "because",
    "since", "unless", "while", "if", "when", "where", "that", "whether",
    "though",
    "i", "me", "my", "mine", "we", "us", "our", "ours", "you", "your",
    "yours", "he", "him", "his", "she", "her", "hers", "it", "its",
    "they", "them", "their", "theirs", "this", "that", "these", "those",
    "who", "whom", "whose", "which", "what",
    "am", "is", "are", "was", "were", "be", "been", "being", "have",
    "has", "had", "do", "does", "did", "will", "would", "shall", "should",
    "may", "might", "must", "can", "could",
    "not", "no", "yes", "there", "here", "then", "than", "as", "just",
    "only", "very", "also", "too", "more", "most", "some", "any", "all",
    "each", "every", "both", "few", "many", "much", "several", "own",
    "same", "other", "another", "such",
})

_SENTENCE_BOUNDARIES: Final[str] = ".!?"
_PUNCTUATION_TO_STRIP: Final[str] = string.punctuation
_PAUSE_MARKERS_RE: Final[re.Pattern[str]] = re.compile(
    r"\.\.\.|—|\[pause\]"
)


def _tokenize(text: str) -> list[str]:
    text = text.lower().strip()
    if not text:
        return []
    text = text.translate(str.maketrans("", "", _PUNCTUATION_TO_STRIP))
    return [w for w in text.split() if w]


def extract_ttr(text: str) -> float:
    tokens = _tokenize(text)
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def extract_mlu(text: str) -> float:
    utterances = re.split(r"[.!?\n]+", text.strip())
    utterances = [u.strip() for u in utterances if u.strip()]
    if not utterances:
        return 0.0
    word_counts = [len(u.split()) for u in utterances]
    return sum(word_counts) / len(utterances)


def extract_pausas(text: str) -> int:
    if not text.strip():
        return 0
    sentence_ends = sum(1 for ch in text if ch in _SENTENCE_BOUNDARIES)
    comma_count = text.count(",")
    semicolon_count = text.count(";")
    colon_count = text.count(":")
    explicit_markers = len(_PAUSE_MARKERS_RE.findall(text))
    return sentence_ends + comma_count + semicolon_count + colon_count + explicit_markers


def extract_densidad_semantica(text: str) -> float:
    tokens = _tokenize(text)
    if not tokens:
        return 0.0
    content_count = sum(1 for w in tokens if w not in _FUNCTION_WORDS)
    return content_count / len(tokens)

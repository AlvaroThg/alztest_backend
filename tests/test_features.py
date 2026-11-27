import pytest

from app.ml.features import (
    FEATURE_NAMES,
    TooLittleSpeechError,
    extract_features,
    measure_vocabulary_variety,
    split_into_words,
)
from tests.conftest import DECLINE_DESCRIPTION, HEALTHY_DESCRIPTION


def test_returns_every_signal_the_model_expects():
    features = extract_features(HEALTHY_DESCRIPTION)
    assert tuple(features) == FEATURE_NAMES


def test_rejects_descriptions_that_are_too_short():
    with pytest.raises(TooLittleSpeechError):
        extract_features("Hay un niño y una señora.")


def test_vocabulary_variety_is_one_when_no_word_repeats():
    assert measure_vocabulary_variety(["uno", "dos", "tres"]) == 1.0


def test_vocabulary_variety_drops_when_words_repeat():
    assert measure_vocabulary_variety(["eso", "eso", "eso", "niño"]) == 0.5


def test_words_keep_accents_and_ñ():
    assert split_into_words("El NIÑO está ahí.") == ["el", "niño", "está", "ahí"]


def test_counts_picture_details_including_plurals():
    features = extract_features(HEALTHY_DESCRIPTION)
    # Nombra los 16 elementos; "plato" (singular) cuenta como "platos".
    assert features["picture_detail_coverage"] == 1.0


def test_decline_description_shows_the_expected_pattern():
    healthy = extract_features(HEALTHY_DESCRIPTION)
    decline = extract_features(DECLINE_DESCRIPTION)

    assert decline["filler_ratio"] > healthy["filler_ratio"]
    assert decline["vague_word_ratio"] > healthy["vague_word_ratio"]
    assert decline["word_finding_per_100_words"] > healthy["word_finding_per_100_words"]
    assert decline["picture_detail_coverage"] < healthy["picture_detail_coverage"]


def test_punctuation_does_not_change_any_signal():
    """La puntuación la pone quien transcribe (Whisper, la persona, un humano), no quien habla."""
    without_punctuation = "".join(character for character in HEALTHY_DESCRIPTION if character not in ".,;:¿?¡!")
    as_one_long_sentence = HEALTHY_DESCRIPTION.replace(".", ",")
    reference = extract_features(HEALTHY_DESCRIPTION)
    assert extract_features(without_punctuation) == reference
    assert extract_features(as_one_long_sentence) == reference


def test_word_finding_phrases_are_found_with_any_punctuation():
    base = "Hay un chico arriba de un banquito y la madre seca los platos en la cocina y "
    with_signs = extract_features(base + "¿Cómo se llama? eso que se cae.")
    with_commas = extract_features(base + "cómo, se llama, eso que se cae.")
    assert with_signs["word_finding_per_100_words"] > 0
    assert with_signs["word_finding_per_100_words"] == with_commas["word_finding_per_100_words"]

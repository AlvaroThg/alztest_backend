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
    assert decline["words_per_sentence"] < healthy["words_per_sentence"]

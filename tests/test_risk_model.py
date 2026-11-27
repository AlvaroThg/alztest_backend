import json
import math
import os
from pathlib import Path

import pytest

from app.domain.risk import RiskLevel, RiskThresholds, classify_risk
from app.ml.features import extract_features
from app.ml.risk_model import load_risk_model, parse_model
from tests.conftest import DECLINE_DESCRIPTION, HEALTHY_DESCRIPTION


@pytest.fixture
def model():
    return load_risk_model(os.environ["MODEL_PATH"])


def test_traffic_light_colors():
    thresholds = RiskThresholds(amber_from=0.3, red_from=0.6)
    assert classify_risk(0.10, thresholds) is RiskLevel.GREEN
    assert classify_risk(0.30, thresholds) is RiskLevel.AMBER
    assert classify_risk(0.59, thresholds) is RiskLevel.AMBER
    assert classify_risk(0.60, thresholds) is RiskLevel.RED


def test_thresholds_must_be_in_order():
    with pytest.raises(ValueError):
        RiskThresholds(amber_from=0.7, red_from=0.2)


def test_probability_matches_the_formula_written_in_the_docs(model):
    features = extract_features(HEALTHY_DESCRIPTION)

    score = model.intercept
    for feature in model.feature_weights:
        kept_in_range = min(feature.high, max(feature.low, features[feature.name]))
        score += feature.weight * (kept_in_range - feature.mean) / feature.standard_deviation
    expected = 1 / (1 + math.exp(-score))

    assert model.estimate(features).probability == pytest.approx(expected)


def test_decline_description_scores_higher_than_healthy_one(model):
    healthy = model.estimate(extract_features(HEALTHY_DESCRIPTION)).probability
    decline = model.estimate(extract_features(DECLINE_DESCRIPTION)).probability
    assert decline > healthy
    assert classify_risk(healthy, model.thresholds) is RiskLevel.GREEN
    assert classify_risk(decline, model.thresholds) is RiskLevel.RED


def test_a_value_never_seen_cannot_decide_the_result_alone(model):
    """El error de la versión 1: una señal muy fuera de rango llevaba la probabilidad a ~0."""
    features = extract_features(HEALTHY_DESCRIPTION)
    strongest = max(model.feature_weights, key=lambda item: abs(item.weight))

    at_the_edge = dict(features, **{strongest.name: strongest.high})
    far_beyond = dict(features, **{strongest.name: strongest.high * 50})

    assert model.estimate(far_beyond).probability == pytest.approx(model.estimate(at_the_edge).probability)
    assert strongest.name in model.estimate(far_beyond).out_of_range
    assert strongest.name not in model.estimate(at_the_edge).out_of_range


def test_every_signal_has_a_known_range(model):
    for feature in model.feature_weights:
        assert feature.low <= feature.mean <= feature.high


def test_old_model_files_are_rejected_with_a_clear_message():
    document = json.loads(Path(os.environ["MODEL_PATH"]).read_text(encoding="utf-8"))
    document["format_version"] = 1
    with pytest.raises(ValueError, match="format_version"):
        parse_model(document)

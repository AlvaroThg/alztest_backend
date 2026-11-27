import math
import os

import pytest

from app.domain.risk import RiskLevel, RiskThresholds, classify_risk
from app.ml.features import extract_features
from app.ml.risk_model import load_risk_model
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
        score += feature.weight * (features[feature.name] - feature.mean) / feature.standard_deviation
    expected = 1 / (1 + math.exp(-score))

    assert model.estimate(features).probability == pytest.approx(expected)


def test_decline_description_scores_higher_than_healthy_one(model):
    healthy = model.estimate(extract_features(HEALTHY_DESCRIPTION)).probability
    decline = model.estimate(extract_features(DECLINE_DESCRIPTION)).probability
    assert decline > healthy
    assert classify_risk(healthy, model.thresholds) is RiskLevel.GREEN
    assert classify_risk(decline, model.thresholds) is RiskLevel.RED

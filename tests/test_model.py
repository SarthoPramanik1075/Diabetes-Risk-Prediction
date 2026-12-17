"""Sanity checks on the saved model in models/. Run scripts/train.py to rebuild it."""

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODELS_DIR / "model.joblib")


@pytest.fixture(scope="module")
def metadata():
    return json.loads((MODELS_DIR / "metadata.json").read_text())


def profile(**changes) -> dict:
    """A healthy 45-49-year-old woman; pass keyword arguments to change answers."""
    answers = dict(HighBP=0, HighChol=0, BMI=24, Stroke=0, HeartDiseaseorAttack=0,
                   PhysActivity=1, GenHlth=2, DiffWalk=0, Sex=0, Age=6)
    answers.update(changes)
    return answers


def risk(model, metadata, rows: list[dict]) -> list[float]:
    frame = pd.DataFrame(rows)[metadata["features"]]
    return model.predict_proba(frame)[:, 1].tolist()


def test_metadata_lists_the_form_answers(metadata):
    assert set(metadata["features"]) == {
        "HighBP", "HighChol", "BMI", "Stroke", "HeartDiseaseorAttack",
        "PhysActivity", "GenHlth", "DiffWalk", "Sex", "Age",
    }


def test_test_scores_are_recorded_and_reasonable(metadata):
    assert metadata["test_scores"]["roc_auc"] > 0.80
    assert abs(metadata["test_scores"]["mean_predicted"] - metadata["survey_average_rate"]) < 0.01


def test_predictions_are_probabilities(model, metadata):
    for p in risk(model, metadata, [profile(), profile(HighBP=1, GenHlth=5, Age=13, BMI=70)]):
        assert 0.0 < p < 1.0


def test_risk_never_falls_as_bmi_rises_above_healthy_range(model, metadata):
    bmis = range(19, 99)
    p = risk(model, metadata, [profile(BMI=b) for b in bmis])
    assert all(later >= earlier - 1e-12 for earlier, later in zip(p, p[1:]))


def test_bmi_above_50_counts_as_50(model, metadata):
    p50, p98 = risk(model, metadata, [profile(BMI=50), profile(BMI=98)])
    assert p98 == pytest.approx(p50)


@pytest.mark.parametrize("answer", ["HighBP", "HighChol", "Stroke", "HeartDiseaseorAttack", "DiffWalk"])
def test_health_problems_raise_risk(model, metadata, answer):
    without, with_problem = risk(model, metadata, [profile(), profile(**{answer: 1})])
    assert with_problem > without


def test_poorer_general_health_raises_risk(model, metadata):
    p = risk(model, metadata, [profile(GenHlth=g) for g in range(1, 6)])
    assert p == sorted(p)


def test_physical_activity_lowers_risk(model, metadata):
    inactive, active = risk(model, metadata, [profile(PhysActivity=0), profile(PhysActivity=1)])
    assert active < inactive

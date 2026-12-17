import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from diabetes_risk.features import FormAnswers, InvalidAnswer
from diabetes_risk.predict import load_model, predict, risk_band

HEALTHY = FormAnswers(
    age=30, sex="female", height_cm=165, weight_kg=60,
    high_blood_pressure="no", high_cholesterol="no", had_stroke=False, heart_disease=False,
    physically_active=True, general_health=1, difficulty_walking=False,
)
HIGH_RISK = FormAnswers(
    age=68, sex="male", height_cm=175, weight_kg=110,
    high_blood_pressure="yes", high_cholesterol="yes", had_stroke=False, heart_disease=True,
    physically_active=False, general_health=4, difficulty_walking=True,
)


def log_odds(p: float) -> float:
    return math.log(p / (1 - p))


def test_healthy_profile_is_low():
    result = predict(HEALTHY)
    assert result.band == "Low"
    assert result.probability < 0.02


def test_high_risk_profile_is_high():
    result = predict(HIGH_RISK)
    assert result.band == "High"
    assert result.probability > 0.5


def test_result_basics():
    result = predict(HEALTHY)
    assert 0 < result.probability < 1
    assert result.survey_average == pytest.approx(0.139, abs=0.001)
    assert result.bmi == pytest.approx(22.04, abs=0.01)
    assert result.notes == []


def test_reasons_point_the_right_way():
    raised = [f.description for f in predict(HIGH_RISK).raised_by]
    assert "High blood pressure" in raised
    assert "General health: fair" in raised
    lowered = [f.description for f in predict(HEALTHY).lowered_by]
    assert "General health: excellent" in lowered
    assert "Age group 30-34" in lowered


def test_reasons_are_sorted_largest_first():
    result = predict(HIGH_RISK)
    effects = [f.effect for f in result.raised_by]
    assert effects == sorted(effects, reverse=True)


def test_effects_add_up_to_the_difference_from_the_average_person():
    """Every answer's effect, including small hidden ones, explains the full estimate."""
    from diabetes_risk.features import to_model_row
    from diabetes_risk.predict import _effects

    model = load_model()
    for answers in (HEALTHY, HIGH_RISK):
        row = to_model_row(answers)
        total = sum(_effects(model, row).values())
        intercept = model.pipeline.named_steps["model"].intercept_[0]
        average_person = intercept + float(model.coefficients @ model.baseline)
        assert average_person + total == pytest.approx(log_odds(predict(answers).probability))


def test_not_sure_adds_a_note_and_matches_no():
    unsure = predict(replace(HEALTHY, high_blood_pressure="not_sure"))
    assert unsure.probability == pytest.approx(predict(HEALTHY).probability)
    assert "blood pressure" in unsure.notes[0]
    reasons = [f.description for f in unsure.lowered_by + unsure.raised_by]
    assert "No high blood pressure" not in reasons
    assert "Blood pressure unknown (counted as normal)" in reasons


def test_very_high_bmi_adds_a_note():
    result = predict(replace(HIGH_RISK, weight_kg=180))  # BMI 58.8
    assert any("BMI above 50" in note for note in result.notes)


def test_invalid_answers_raise():
    with pytest.raises(InvalidAnswer):
        predict(replace(HEALTHY, age=15))


@pytest.mark.parametrize("p, band", [(0.0999, "Low"), (0.10, "Medium"), (0.2499, "Medium"), (0.25, "High")])
def test_risk_band_edges(p, band):
    assert risk_band(p, low_below=0.10, high_from=0.25) == band


def test_metadata_and_model_columns_agree():
    metadata = json.loads((Path(__file__).resolve().parent.parent / "models/metadata.json").read_text())
    assert load_model().features == metadata["features"]
    assert list(metadata["explanation_baseline"]) == load_model().column_names

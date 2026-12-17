from dataclasses import replace

import pytest

from diabetes_risk.features import (
    FormAnswers,
    InvalidAnswer,
    age_group,
    calculate_bmi,
    feet_inches_to_cm,
    pounds_to_kg,
    to_model_row,
)

ANSWERS = FormAnswers(
    age=47, sex="female", height_cm=165, weight_kg=68,
    high_blood_pressure="no", high_cholesterol="no", had_stroke=False, heart_disease=False,
    physically_active=True, general_health=2, difficulty_walking=False,
)


@pytest.mark.parametrize("age, group", [
    (18, 1), (24, 1), (25, 2), (29, 2), (30, 3), (47, 6), (60, 9), (64, 9),
    (75, 12), (79, 12), (80, 13), (99, 13), (120, 13),
])
def test_age_group(age, group):
    assert age_group(age) == group


def test_age_group_rejects_under_18():
    with pytest.raises(InvalidAnswer, match="18 or older"):
        age_group(17)


def test_bmi():
    assert calculate_bmi(180, 81) == pytest.approx(25.0)
    assert calculate_bmi(165, 68) == pytest.approx(24.98, abs=0.01)


def test_unit_conversions():
    assert feet_inches_to_cm(5, 10) == pytest.approx(177.8)
    assert pounds_to_kg(150) == pytest.approx(68.04, abs=0.01)


def test_model_row_has_model_columns_and_codes():
    row = to_model_row(replace(ANSWERS, sex="male", high_blood_pressure="yes"))
    assert row == {
        "HighBP": 1.0, "HighChol": 0.0, "BMI": pytest.approx(24.98, abs=0.01), "Stroke": 0.0,
        "HeartDiseaseorAttack": 0.0, "PhysActivity": 1.0, "GenHlth": 2.0, "DiffWalk": 0.0,
        "Sex": 1.0, "Age": 6.0,
    }


def test_not_sure_counts_as_no():
    row = to_model_row(replace(ANSWERS, high_blood_pressure="not_sure", high_cholesterol="not_sure"))
    assert row["HighBP"] == 0.0 and row["HighChol"] == 0.0


@pytest.mark.parametrize("change, message", [
    ({"age": 17}, "18 or older"),
    ({"age": 121}, "Age must be between"),
    ({"age": 40.5}, "whole number"),
    ({"height_cm": 90}, "Height"),
    ({"weight_kg": 400}, "Weight"),
    ({"height_cm": 250, "weight_kg": 30}, "BMI of 4.8"),
    ({"height_cm": 150, "weight_kg": 250}, "BMI of 111.1"),
    ({"sex": "other"}, "Sex"),
    ({"high_blood_pressure": "maybe"}, "high_blood_pressure"),
    ({"had_stroke": "no"}, "had_stroke"),
    ({"general_health": 6}, "General health"),
])
def test_invalid_answers_are_rejected(change, message):
    with pytest.raises(InvalidAnswer, match=message):
        to_model_row(replace(ANSWERS, **change))

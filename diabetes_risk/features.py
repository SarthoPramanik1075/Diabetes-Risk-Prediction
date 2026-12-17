"""Turn a visitor's form answers into the columns the model was trained on.

Nothing here knows about Streamlit, so a FastAPI endpoint can reuse it unchanged.
"""

from dataclasses import dataclass
from typing import Literal

YesNoUnsure = Literal["yes", "no", "not_sure"]
Sex = Literal["female", "male"]

MIN_AGE, MAX_AGE = 18, 120
MIN_HEIGHT_CM, MAX_HEIGHT_CM = 100.0, 250.0
MIN_WEIGHT_KG, MAX_WEIGHT_KG = 25.0, 300.0
MIN_BMI, MAX_BMI = 12.0, 98.0  # the range seen in the survey data
BMI_FLAT_ABOVE = 50.0  # the model treats any BMI above this as 50 (see scripts/train.py)

AGE_GROUP_LABELS = [
    "18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
    "55-59", "60-64", "65-69", "70-74", "75-79", "80 or older",
]
GENERAL_HEALTH_LABELS = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}


class InvalidAnswer(ValueError):
    """An answer is missing, impossible, or outside what the model can handle."""


@dataclass(frozen=True)
class FormAnswers:
    """Everything the visitor enters, in everyday units."""

    age: int
    sex: Sex
    height_cm: float
    weight_kg: float
    high_blood_pressure: YesNoUnsure
    high_cholesterol: YesNoUnsure
    had_stroke: bool
    heart_disease: bool
    physically_active: bool  # any exercise in the past 30 days, not counting work
    general_health: int  # 1 = excellent ... 5 = poor
    difficulty_walking: bool


def pounds_to_kg(pounds: float) -> float:
    return pounds * 0.45359237


def feet_inches_to_cm(feet: float, inches: float) -> float:
    return (feet * 12 + inches) * 2.54


def calculate_bmi(height_cm: float, weight_kg: float) -> float:
    height_m = height_cm / 100
    return weight_kg / (height_m * height_m)


def age_group(age: int) -> int:
    """Convert age in years to the survey's 13 groups: 1 = 18-24, 2 = 25-29, ... 13 = 80+."""
    if age < MIN_AGE:
        raise InvalidAnswer(f"This estimate is for adults aged {MIN_AGE} or older.")
    if age < 25:
        return 1
    return min(13, (age - 25) // 5 + 2)


def _check_range(name: str, value: float, low: float, high: float) -> None:
    if not low <= value <= high:
        raise InvalidAnswer(f"{name} must be between {low:g} and {high:g}.")


def validate(answers: FormAnswers) -> None:
    """Raise InvalidAnswer with a message a visitor can act on."""
    if not isinstance(answers.age, int) or isinstance(answers.age, bool):
        raise InvalidAnswer("Age must be a whole number of years.")
    if answers.age < MIN_AGE:
        raise InvalidAnswer(f"This estimate is for adults aged {MIN_AGE} or older.")
    _check_range("Age", answers.age, MIN_AGE, MAX_AGE)
    if answers.sex not in ("female", "male"):
        raise InvalidAnswer("Sex must be 'female' or 'male'.")
    _check_range("Height (cm)", answers.height_cm, MIN_HEIGHT_CM, MAX_HEIGHT_CM)
    _check_range("Weight (kg)", answers.weight_kg, MIN_WEIGHT_KG, MAX_WEIGHT_KG)
    bmi = calculate_bmi(answers.height_cm, answers.weight_kg)
    if not MIN_BMI <= bmi <= MAX_BMI:
        raise InvalidAnswer(
            f"Height and weight give a BMI of {bmi:.1f}, outside the range this estimate "
            f"supports ({MIN_BMI:g}-{MAX_BMI:g}). Please check both values."
        )
    for name in ("high_blood_pressure", "high_cholesterol"):
        if getattr(answers, name) not in ("yes", "no", "not_sure"):
            raise InvalidAnswer(f"{name} must be 'yes', 'no' or 'not_sure'.")
    for name in ("had_stroke", "heart_disease", "physically_active", "difficulty_walking"):
        if not isinstance(getattr(answers, name), bool):
            raise InvalidAnswer(f"{name} must be true or false.")
    if answers.general_health not in GENERAL_HEALTH_LABELS:
        raise InvalidAnswer("General health must be a number from 1 (excellent) to 5 (poor).")


def to_model_row(answers: FormAnswers) -> dict[str, float]:
    """Validate the answers and return one row in the model's column names.

    "Not sure" about blood pressure or cholesterol counts as "no", because the survey only
    recorded people who had been told they have it. predict.py adds a note when this happens.
    """
    validate(answers)
    return {
        "HighBP": float(answers.high_blood_pressure == "yes"),
        "HighChol": float(answers.high_cholesterol == "yes"),
        "BMI": calculate_bmi(answers.height_cm, answers.weight_kg),
        "Stroke": float(answers.had_stroke),
        "HeartDiseaseorAttack": float(answers.heart_disease),
        "PhysActivity": float(answers.physically_active),
        "GenHlth": float(answers.general_health),
        "DiffWalk": float(answers.difficulty_walking),
        "Sex": float(answers.sex == "male"),
        "Age": float(age_group(answers.age)),
    }

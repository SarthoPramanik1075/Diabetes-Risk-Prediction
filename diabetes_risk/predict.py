"""Load the saved model and turn form answers into an explained risk estimate."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from diabetes_risk.features import (
    AGE_GROUP_LABELS,
    BMI_FLAT_ABOVE,
    GENERAL_HEALTH_LABELS,
    FormAnswers,
    to_model_row,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Answers whose effect on the log-odds is smaller than this are not listed as reasons.
# 0.1 log-odds is roughly a 10% relative change in the odds.
MIN_EFFECT_TO_SHOW = 0.1


@dataclass(frozen=True)
class Factor:
    """One answer and how much it moved the estimate compared with the average person."""

    description: str
    effect: float  # change in log-odds; positive raises the risk


@dataclass(frozen=True)
class RiskResult:
    probability: float
    band: str  # "Low", "Medium" or "High"
    survey_average: float
    bmi: float
    raised_by: list[Factor]  # largest effect first
    lowered_by: list[Factor]  # largest effect first
    notes: list[str]


@dataclass(frozen=True)
class _LoadedModel:
    pipeline: object
    features: list[str]
    low_below: float
    high_from: float
    survey_average: float
    column_names: list[str]
    coefficients: np.ndarray
    baseline: np.ndarray


@lru_cache(maxsize=1)
def load_model(models_dir: Path = MODELS_DIR) -> _LoadedModel:
    """Read the model and its metadata once; later calls reuse them."""
    metadata = json.loads((models_dir / "metadata.json").read_text())
    pipeline = joblib.load(models_dir / "model.joblib")
    if metadata.get("explanation_baseline") is None:
        raise RuntimeError("The saved model has no explanation baseline; rerun scripts/train.py.")
    column_names = list(pipeline.named_steps["prep"].get_feature_names_out())
    baseline = metadata["explanation_baseline"]
    if list(baseline) != column_names:
        raise RuntimeError("models/metadata.json does not match models/model.joblib; rerun scripts/train.py.")
    return _LoadedModel(
        pipeline=pipeline,
        features=metadata["features"],
        low_below=metadata["risk_bands"]["low_below"],
        high_from=metadata["risk_bands"]["high_from"],
        survey_average=metadata["survey_average_rate"],
        column_names=column_names,
        coefficients=pipeline.named_steps["model"].coef_[0],
        baseline=np.array([baseline[name] for name in column_names]),
    )


def risk_band(probability: float, low_below: float, high_from: float) -> str:
    if probability < low_below:
        return "Low"
    if probability >= high_from:
        return "High"
    return "Medium"


def _describe(feature: str, row: dict[str, float]) -> str:
    """Plain-language description of one answer, e.g. 'High blood pressure'."""
    value = row[feature]
    yes = value == 1
    match feature:
        case "HighBP":
            return "High blood pressure" if yes else "No high blood pressure"
        case "HighChol":
            return "High cholesterol" if yes else "No high cholesterol"
        case "Stroke":
            return "Past stroke" if yes else "No past stroke"
        case "HeartDiseaseorAttack":
            return "Heart disease or heart attack" if yes else "No heart disease"
        case "PhysActivity":
            return "Physically active" if yes else "No physical activity in the past 30 days"
        case "DiffWalk":
            return "Difficulty walking or climbing stairs" if yes else "No difficulty walking"
        case "Sex":
            return "Being male" if yes else "Being female"
        case "Age":
            return f"Age group {AGE_GROUP_LABELS[int(value) - 1]}"
        case "GenHlth":
            return f"General health: {GENERAL_HEALTH_LABELS[int(value)].lower()}"
        case "BMI":
            return f"BMI of {value:.1f}"
    raise KeyError(feature)


def _effects(model: _LoadedModel, row: dict[str, float]) -> dict[str, float]:
    """Each answer's effect in log-odds, relative to the average person in the training data."""
    transformed = model.pipeline.named_steps["prep"].transform(pd.DataFrame([row])[model.features])
    if hasattr(transformed, "toarray"):  # some encoders return a sparse matrix
        transformed = transformed.toarray()
    per_column = model.coefficients * (np.asarray(transformed).ravel() - model.baseline)
    effects = {}
    for feature in model.features:
        # One answer can become several model columns (e.g. Age -> Age_2 ... Age_13).
        mask = [name == feature or name.startswith(feature + "_") for name in model.column_names]
        effects[feature] = float(per_column[mask].sum())
    return effects


def predict(answers: FormAnswers) -> RiskResult:
    """Validate answers and return the estimate with its main reasons.

    Raises features.InvalidAnswer if an answer is impossible or out of range.
    """
    model = load_model()
    row = to_model_row(answers)
    probability = float(model.pipeline.predict_proba(pd.DataFrame([row])[model.features])[0, 1])

    effects = _effects(model, row)
    descriptions = {feature: _describe(feature, row) for feature in effects}
    if answers.high_blood_pressure == "not_sure":
        descriptions["HighBP"] = "Blood pressure unknown (counted as normal)"
    if answers.high_cholesterol == "not_sure":
        descriptions["HighChol"] = "Cholesterol unknown (counted as normal)"
    factors = [Factor(descriptions[f], e) for f, e in effects.items() if abs(e) >= MIN_EFFECT_TO_SHOW]
    raised_by = sorted((f for f in factors if f.effect > 0), key=lambda f: -f.effect)
    lowered_by = sorted((f for f in factors if f.effect < 0), key=lambda f: f.effect)

    notes = []
    unsure = [name for name, answer in (("blood pressure", answers.high_blood_pressure),
                                        ("cholesterol", answers.high_cholesterol))
              if answer == "not_sure"]
    if unsure:
        notes.append(
            f"You weren't sure about your {' or '.join(unsure)}, so it was counted as normal. "
            "If it is high, your real risk is higher. A simple check-up can tell you."
        )
    if row["BMI"] > BMI_FLAT_ABOVE:
        notes.append(
            f"BMI above {BMI_FLAT_ABOVE:g} is treated as {BMI_FLAT_ABOVE:g}, because few people "
            "in the survey data had a higher BMI."
        )

    return RiskResult(
        probability=probability,
        band=risk_band(probability, model.low_below, model.high_from),
        survey_average=model.survey_average,
        bmi=row["BMI"],
        raised_by=raised_by,
        lowered_by=lowered_by,
        notes=notes,
    )

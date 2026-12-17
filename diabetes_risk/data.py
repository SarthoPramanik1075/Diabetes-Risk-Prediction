"""Load the CDC Diabetes Health Indicators dataset and check it is what we expect."""

from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "diabetes_health_indicators.csv"

TARGET = "Diabetes_binary"  # 0 = no diabetes, 1 = prediabetes or diabetes
EXPECTED_ROWS = 253_680

# Allowed (min, max) for every column, from the UCI variable descriptions.
# The UCI page says MentHlth and PhysHlth run 1-30, but 0 (no bad days) is also used.
COLUMN_RANGES = {
    "ID": (0, EXPECTED_ROWS - 1),
    TARGET: (0, 1),
    "HighBP": (0, 1),
    "HighChol": (0, 1),
    "CholCheck": (0, 1),
    "BMI": (12, 98),
    "Smoker": (0, 1),
    "Stroke": (0, 1),
    "HeartDiseaseorAttack": (0, 1),
    "PhysActivity": (0, 1),
    "Fruits": (0, 1),
    "Veggies": (0, 1),
    "HvyAlcoholConsump": (0, 1),
    "AnyHealthcare": (0, 1),
    "NoDocbcCost": (0, 1),
    "GenHlth": (1, 5),
    "MentHlth": (0, 30),
    "PhysHlth": (0, 30),
    "DiffWalk": (0, 1),
    "Sex": (0, 1),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8),
}


class DataCheckError(ValueError):
    """The dataset does not match what the project was built for."""


def validate(df: pd.DataFrame, expected_rows: int | None = EXPECTED_ROWS) -> None:
    """Raise DataCheckError listing every problem found; return None if the data is fine."""
    problems = []

    missing = set(COLUMN_RANGES) - set(df.columns)
    extra = set(df.columns) - set(COLUMN_RANGES)
    if missing:
        problems.append(f"missing columns: {sorted(missing)}")
    if extra:
        problems.append(f"unexpected columns: {sorted(extra)}")

    if expected_rows is not None and len(df) != expected_rows:
        problems.append(f"expected {expected_rows} rows, found {len(df)}")

    for column, (low, high) in COLUMN_RANGES.items():
        if column not in df.columns:
            continue
        values = df[column]
        if values.isna().any():
            problems.append(f"{column}: {int(values.isna().sum())} missing values")
            continue
        if not pd.api.types.is_integer_dtype(values):
            problems.append(f"{column}: expected whole numbers, found {values.dtype}")
            continue
        out_of_range = int(((values < low) | (values > high)).sum())
        if out_of_range:
            problems.append(f"{column}: {out_of_range} values outside {low}-{high}")

    if "ID" in df.columns and not df["ID"].is_unique:
        problems.append("ID: duplicate IDs")

    if problems:
        raise DataCheckError("Data check failed:\n- " + "\n- ".join(problems))


def load_dataset(path: Path = DATA_FILE) -> pd.DataFrame:
    """Read the CSV and validate it. Run scripts/download_data.py first."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    df = pd.read_csv(path)
    validate(df)
    return df

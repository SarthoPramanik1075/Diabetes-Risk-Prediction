import pandas as pd
import pytest

from diabetes_risk.data import COLUMN_RANGES, DataCheckError, validate


def valid_frame() -> pd.DataFrame:
    """Two rows using the smallest and largest allowed value of every column."""
    frame = pd.DataFrame({col: [low, high] for col, (low, high) in COLUMN_RANGES.items()})
    frame["ID"] = [0, 1]
    return frame


def test_valid_data_passes():
    validate(valid_frame(), expected_rows=2)


def test_value_out_of_range_fails():
    frame = valid_frame()
    frame.loc[0, "Age"] = 14
    with pytest.raises(DataCheckError, match="Age"):
        validate(frame, expected_rows=2)


def test_missing_column_fails():
    with pytest.raises(DataCheckError, match="missing columns"):
        validate(valid_frame().drop(columns="BMI"), expected_rows=2)


def test_missing_value_fails():
    frame = valid_frame().astype({"BMI": "float"})
    frame.loc[0, "BMI"] = None
    with pytest.raises(DataCheckError, match="BMI: 1 missing"):
        validate(frame, expected_rows=2)


def test_wrong_row_count_fails():
    with pytest.raises(DataCheckError, match="expected 5 rows"):
        validate(valid_frame(), expected_rows=5)
